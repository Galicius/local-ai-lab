#!/usr/bin/env python3
"""LoRA fine-tune of Whisper on FLEURS Slovenian train split. The test split stays untouched.

Usage: stt_finetune.py [--model ID] [--steps N] [--batch N] [--lr X] [--out DIR]
Writes the adapter to DIR and a summary line to results/stt_finetune.jsonl.
Evaluate afterwards: stt_eval.py hf <model> 100000 <DIR>
"""
import argparse, csv, json, random, time
from pathlib import Path

import soundfile as sf
import torch
from peft import LoraConfig, get_peft_model
from transformers import WhisperForConditionalGeneration, WhisperProcessor

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="openai/whisper-large-v3-turbo")
ap.add_argument("--steps", type=int, default=600)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--out", default="models/whisper-sl-lora")
a = ap.parse_args()

random.seed(42)
torch.manual_seed(42)
rows = csv.reader(open(ROOT / "data/fleurs/data/sl_si/train.tsv", encoding="utf8"), delimiter="\t", quoting=csv.QUOTE_NONE)
seen, items = set(), []
for r in rows:
    wav = ROOT / "data/fleurs/sl_train/train" / r[1]
    if r[1] not in seen and wav.exists():
        seen.add(r[1])
        items.append((wav, r[2]))
print("train clips:", len(items), flush=True)

proc = WhisperProcessor.from_pretrained(a.model, language="slovenian", task="transcribe")
base = WhisperForConditionalGeneration.from_pretrained(a.model).to("cuda")
base.generation_config.language = "slovenian"
base.generation_config.task = "transcribe"
model = get_peft_model(base, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules=["q_proj", "v_proj"]))
model.print_trainable_parameters()
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 50) * max(0.02, 1 - s / a.steps))
sot = proc.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")


def batch(chunk):
    audio = [sf.read(str(w), dtype="float32")[0] for w, _ in chunk]
    x = proc(audio, sampling_rate=16000, return_tensors="pt").input_features.to("cuda")
    y = proc.tokenizer([t for _, t in chunk], return_tensors="pt", padding=True, truncation=True, max_length=444)
    labels = y.input_ids.masked_fill(y.attention_mask == 0, -100)
    if (labels[:, 0] == sot).all():
        labels = labels[:, 1:]
    return x, labels.to("cuda")


model.train()
order, pos, log = [], 0, []
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
for step in range(a.steps):
    if pos + a.batch > len(order):
        order, pos = random.sample(items, len(items)), 0
    x, labels = batch(order[pos:pos + a.batch])
    pos += a.batch
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(input_features=x, labels=labels).loss
    if not torch.isfinite(loss):
        raise SystemExit(f"non-finite loss at step {step}")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()
    log.append(loss.item())
    if (step + 1) % 50 == 0:
        recent = sum(log[-50:]) / 50
        print(f"step {step + 1}/{a.steps} loss {recent:.3f} {(time.time() - t0) / (step + 1):.2f}s/step", flush=True)

out = ROOT / a.out
model.save_pretrained(out)
rec = {"model": a.model, "steps": a.steps, "batch": a.batch, "lr": a.lr, "clips": len(items), "secs": round(time.time() - t0),
       "loss_first50": round(sum(log[:50]) / 50, 3), "loss_last50": round(sum(log[-50:]) / 50, 3),
       "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1), "adapter": a.out}
with open(ROOT / "results/stt_finetune.jsonl", "a") as f:
    f.write(json.dumps(rec) + "\n")
print(json.dumps(rec))
