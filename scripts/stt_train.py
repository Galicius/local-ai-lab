#!/usr/bin/env python3
"""Fine-tune Whisper on the ARTUR train split, keeping the checkpoint with the best dev WER.

Usage: stt_train.py <run-name> [--mode full|lora] [--model ID] [--steps N] [--batch N] [--lr X]
                    [--eval-every N] [--dev-clips N] [--pilot]
Saves to models/<run-name>/{best,last}. Reruns resume from last, so an interrupted job can restart.
The test split is never read here.
"""
import argparse, json, random, re, time, unicodedata
from pathlib import Path

import jiwer
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--mode", default="full", choices=["full", "lora"])
ap.add_argument("--model", default="openai/whisper-large-v3-turbo")
ap.add_argument("--steps", type=int, default=6000)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--eval-every", type=int, default=1000)
ap.add_argument("--dev-clips", type=int, default=600)
ap.add_argument("--pilot", action="store_true", help="30 steps, no saving, report speed and memory")
a = ap.parse_args()
out = ROOT / "models" / a.run
out.mkdir(parents=True, exist_ok=True)
log_path = ROOT / f"results/train_{a.run}.jsonl"


def norm(s):
    s = unicodedata.normalize("NFC", s).lower()
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()


def load(c):
    x, _ = sf.read(str(ROOT / "data/artur/wav16" / f"{c['rec']}.wav"), start=int(c["start"] * 16000), stop=int(c["end"] * 16000), dtype="float32")
    return x


def read(split):
    return [json.loads(l) for l in open(ROOT / f"data/artur/{split}.jsonl", encoding="utf8")]


train = read("train")
rnd = random.Random(42)
dev = rnd.sample(read("dev"), min(a.dev_clips, len(read("dev"))))
dev.sort(key=lambda c: c["end"] - c["start"])
proc = WhisperProcessor.from_pretrained(a.model, language="slovenian", task="transcribe")
state_file = out / "last/trainer.pt"
resume = state_file.exists() and not a.pilot
src = out / "last" if resume and a.mode == "full" else a.model
# float32 is required: Transformers now loads this checkpoint as float16, where Adam's eps rounds to 0 and weights go NaN.
model = WhisperForConditionalGeneration.from_pretrained(src, dtype=torch.float32).to("cuda")
model.config.apply_spec_augment = True
model.config.mask_time_prob = 0.05
model.config.mask_feature_prob = 0.0
model.config.use_cache = False
model.generation_config.language = "slovenian"
model.generation_config.task = "transcribe"
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
if a.mode == "lora":
    from peft import LoraConfig, PeftModel, get_peft_model
    if resume:
        model = PeftModel.from_pretrained(model, out / "last", is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules=["q_proj", "v_proj"]))
params = [p for p in model.parameters() if p.requires_grad]
print(f"trainable params {sum(p.numel() for p in params) / 1e6:.1f}M, train clips {len(train)}, dev clips {len(dev)}", flush=True)
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
warm = max(1, min(300, a.steps // 20))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * max(0.02, 1 - s / a.steps))
sot = proc.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
step, best = 0, None
if resume:
    st = torch.load(state_file, map_location="cuda", weights_only=False)
    opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
    step, best = st["step"], st["best"]
    rnd.setstate(st["rnd"])
    print(f"resumed at step {step}, best dev WER {best}", flush=True)


def batch(chunk):
    x = proc([load(c) for c in chunk], sampling_rate=16000, return_tensors="pt").input_features.to("cuda")
    y = proc.tokenizer([c["text"] for c in chunk], return_tensors="pt", padding=True, truncation=True, max_length=444)
    labels = y.input_ids.masked_fill(y.attention_mask == 0, -100)
    if (labels[:, 0] == sot).all():
        labels = labels[:, 1:]
    return x, labels.to("cuda")


def dev_wer():
    model.eval()
    model.config.use_cache = True
    hyps = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(dev), 16):
            x = proc([load(c) for c in dev[i:i + 16]], sampling_rate=16000, return_tensors="pt").input_features.to("cuda")
            ids = model.generate(input_features=x, language="slovenian", task="transcribe", max_new_tokens=200)
            hyps += proc.batch_decode(ids, skip_special_tokens=True)
    model.train()
    model.config.use_cache = False
    return round(jiwer.wer([norm(c["text"]) for c in dev], [norm(h) or "x" for h in hyps]), 4)


def save(where):
    d = out / where
    model.save_pretrained(d)
    proc.save_pretrained(d)


def record(**k):
    with open(log_path, "a") as f:
        f.write(json.dumps(k) + "\n")
    print(json.dumps(k), flush=True)


if step == 0 and not a.pilot:
    w = dev_wer()
    best = w
    record(step=0, dev_wer=w)
model.train()
order, pos, window = [], 0, []
torch.cuda.reset_peak_memory_stats()
t0, total = time.time(), 30 if a.pilot else a.steps
start_step = step
while step < total:
    if pos + a.batch > len(order):
        order, pos = rnd.sample(train, len(train)), 0
    x, labels = batch(order[pos:pos + a.batch])
    pos += a.batch
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(input_features=x, labels=labels).loss
    if not torch.isfinite(loss):
        raise SystemExit(f"non-finite loss at step {step}")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); sched.step()
    step += 1
    window.append(loss.item())
    if step % 100 == 0 or a.pilot and step == total:
        rate = (time.time() - t0) / (step - start_step)
        print(f"step {step}/{total} loss {sum(window) / len(window):.3f} {rate:.2f}s/step peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB eta {(total - step) * rate / 60:.0f}min", flush=True)
        window = []
    if not a.pilot and (step % a.eval_every == 0 or step == total):
        w = dev_wer()
        improved = best is None or w < best
        record(step=step, dev_wer=w, best=improved, peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1), elapsed_min=round((time.time() - t0) / 60))
        if improved:
            best = w
            save("best")
        save("last")
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "best": best, "rnd": rnd.getstate()}, state_file)
print("finished; best dev WER", best, flush=True)
