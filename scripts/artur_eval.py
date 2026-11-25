#!/usr/bin/env python3
"""Score Whisper on an ARTUR split, by section, with hypotheses saved for paired comparison.

Usage: artur_eval.py <name> <model-id> [--adapter DIR] [--split test] [--baseline NAME]
Writes results/artur_hyps_<split>_<name>.jsonl and appends a summary to results/artur_eval.jsonl.
wer_no_digits skips clips where the output has digits: ARTUR writes numbers as words, so
"2008" against "dva tisoč osem" counts as errors even when it is right.
--baseline adds a speaker-level bootstrap 95% interval for the WER change against that run.
"""
import argparse, collections, json, random, re, time, unicodedata
from pathlib import Path

import jiwer
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("model")
ap.add_argument("--adapter")
ap.add_argument("--split", default="test")
ap.add_argument("--baseline")
ap.add_argument("--batch", type=int, default=16)
a = ap.parse_args()


def norm(s):
    s = unicodedata.normalize("NFC", s).lower()
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()


def load(c):
    sr = 16000
    x, _ = sf.read(str(ROOT / "data/artur/wav16" / f"{c['rec']}.wav"), start=int(c["start"] * sr), stop=int(c["end"] * sr), dtype="float32")
    return x


clips = [json.loads(l) for l in open(ROOT / f"data/artur/{a.split}.jsonl", encoding="utf8")]
clips.sort(key=lambda c: c["end"] - c["start"])
proc = WhisperProcessor.from_pretrained(a.model, language="slovenian", task="transcribe")
model = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16).to("cuda").eval()
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, str(ROOT / a.adapter)).eval()
t, hyps = time.time(), []
with torch.inference_mode():
    for i in range(0, len(clips), a.batch):
        x = proc([load(c) for c in clips[i:i + a.batch]], sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.bfloat16)
        ids = model.generate(input_features=x, language="slovenian", task="transcribe", max_new_tokens=200)
        hyps += proc.batch_decode(ids, skip_special_tokens=True)
wall = time.time() - t

rows = []
for c, h in zip(clips, hyps):
    r, n = norm(c["text"]), norm(h)
    if not r:
        continue
    m = jiwer.process_words(r, n if n else " ") if n else None
    errs = m.substitutions + m.deletions + m.insertions if m else len(r.split())
    rows.append({**c, "hyp": h, "errs": errs, "ref_words": len(r.split()), "digits": bool(re.search(r"\d", h))})
with open(ROOT / f"results/artur_hyps_{a.split}_{a.name}.jsonl", "w", encoding="utf8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")


def wer(rs):
    return round(sum(r["errs"] for r in rs) / max(1, sum(r["ref_words"] for r in rs)), 4)


audio = sum(r["end"] - r["start"] for r in rows)
secs = collections.defaultdict(list)
for r in rows:
    secs[r["section"]].append(r)
rec = {"name": a.name, "model": a.model, "adapter": a.adapter, "split": a.split, "clips": len(rows), "speakers": len({r["speaker"] for r in rows}),
       "audio_h": round(audio / 3600, 2), "x_realtime": round(audio / wall, 1), "wer": wer(rows),
       "wer_no_digits": wer([r for r in rows if not r["digits"]]), "digit_clips": sum(r["digits"] for r in rows),
       "empty": sum(not norm(r["hyp"]) for r in rows), "by_section": {k: wer(v) for k, v in sorted(secs.items())}}

if a.baseline:
    base = {(r["rec"], r["start"]): r for r in map(json.loads, open(ROOT / f"results/artur_hyps_{a.split}_{a.baseline}.jsonl", encoding="utf8"))}
    by = collections.defaultdict(lambda: [0, 0, 0])
    for r in rows:
        b = base[(r["rec"], r["start"])]
        s = by[r["speaker"]]
        s[0] += r["errs"]; s[1] += b["errs"]; s[2] += r["ref_words"]
    keys, random_ = list(by), random.Random(42)
    diffs = []
    for _ in range(2000):
        pick = [by[random_.choice(keys)] for _ in keys]
        n = sum(p[2] for p in pick)
        diffs.append((sum(p[0] for p in pick) - sum(p[1] for p in pick)) / n)
    diffs.sort()
    rec["vs_baseline"] = {"baseline": a.baseline, "wer_change_ci95": [round(diffs[50], 4), round(diffs[1949], 4)],
                          "speakers_better": sum(s[0] < s[1] for s in by.values()), "speakers_worse": sum(s[0] > s[1] for s in by.values())}
with open(ROOT / "results/artur_eval.jsonl", "a", encoding="utf8") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
print(json.dumps(rec, ensure_ascii=False))
