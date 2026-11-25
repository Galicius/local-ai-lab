#!/usr/bin/env python3
"""WER/CER and speed for Whisper on FLEURS Slovenian test clips.

Usage:
  stt_eval.py cpp <vulkan|hip> <ggml-model-path> [N]
  stt_eval.py hf <hf-model-id-or-path> [N] [peft-adapter-dir]
Appends one JSON line per run to results/stt.jsonl. Clips are the first N sorted by id,
so every engine sees the same audio.
"""
import csv, json, re, subprocess, sys, tempfile, time, unicodedata
from pathlib import Path

import jiwer
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
SPLIT = ROOT / "data/fleurs"


def norm(s):
    s = unicodedata.normalize("NFC", s).lower()
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()


def clips(n):
    rows = list(csv.reader(open(SPLIT / "data/sl_si/test.tsv", encoding="utf8"), delimiter="\t", quoting=csv.QUOTE_NONE))
    seen, out = set(), []
    for r in sorted(rows, key=lambda r: r[1]):
        wav = SPLIT / "sl_test/test" / r[1]
        if wav.exists() and r[1] not in seen:
            seen.add(r[1])
            out.append((wav, r[2]))
    return out[:n]


def run_cpp(backend, model, items):
    binary = ROOT / f"third_party/whisper.cpp/build-{backend}/bin/whisper-cli"
    hyps = []
    with tempfile.TemporaryDirectory() as d:
        files = []
        for i, (wav, _) in enumerate(items):
            link = Path(d) / f"{i:05}.wav"
            link.symlink_to(wav)
            files.append(str(link))
        t = time.time()
        p = subprocess.run([str(binary), "-m", str(ROOT / model), "-l", "sl", "-otxt", "-np", "-f", *files],
                           capture_output=True, text=True)
        wall = time.time() - t
        if p.returncode:
            raise SystemExit(p.stderr[-800:])
        gpu = [l for l in p.stderr.splitlines() if "gpu" in l.lower() or "vulkan" in l.lower() or "hip" in l.lower()][:4]
        print("\n".join(gpu))
        for f in files:
            txt = Path(f + ".txt")
            hyps.append(txt.read_text(encoding="utf8") if txt.exists() else "")
    return hyps, wall


def run_hf(model_id, items, adapter=None):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    proc = WhisperProcessor.from_pretrained(model_id, language="slovenian", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.bfloat16).to("cuda").eval()
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).eval()
    hyps, t = [], time.time()
    with torch.inference_mode():
        for i in range(0, len(items), 16):
            audio = [sf.read(str(w), dtype="float32")[0] for w, _ in items[i:i + 16]]
            x = proc(audio, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.bfloat16)
            ids = model.generate(input_features=x, language="slovenian", task="transcribe", max_new_tokens=200)
            hyps += proc.batch_decode(ids, skip_special_tokens=True)
    return hyps, time.time() - t


mode = sys.argv[1]
if mode == "cpp":
    backend, model = sys.argv[2], sys.argv[3]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    items = clips(n)
    hyps, wall = run_cpp(backend, model, items)
    name = f"whisper.cpp/{backend}/{Path(model).name}"
else:
    model = sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    adapter = sys.argv[4] if len(sys.argv) > 4 else None
    items = clips(n)
    hyps, wall = run_hf(model, items, adapter)
    name = f"transformers/rocm/{model}" + (f"+{adapter}" if adapter else "")

secs = sum(sf.info(str(w)).duration for w, _ in items)
refs = [norm(r) for _, r in items]
hyp = [norm(h) for h in hyps]
keep = [(r, h) for r, h in zip(refs, hyp) if r]
rec = {
    "engine": name, "clips": len(items), "audio_s": round(secs, 1), "wall_s": round(wall, 1),
    "x_realtime": round(secs / wall, 1), "empty_hyps": sum(not h for h in hyp),
    "wer": round(jiwer.wer([r for r, _ in keep], [h for _, h in keep]), 4),
    "cer": round(jiwer.cer([r for r, _ in keep], [h for _, h in keep]), 4),
    "sample": {"ref": refs[0], "hyp": hyp[0]},
}
(ROOT / "results").mkdir(exist_ok=True)
with open(ROOT / "results/stt.jsonl", "a", encoding="utf8") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
print(json.dumps(rec, ensure_ascii=False))
