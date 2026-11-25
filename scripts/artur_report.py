#!/usr/bin/env python3
"""Compare saved ARTUR test hypotheses on all clips and on leak-free clips only.

Usage: artur_report.py <baseline-name> <name> [<name> ...]
Leak-free drops test clips whose conversation session has a track in train (P-number shared) and
clips whose exact text appears in train. Intervals are a speaker-level bootstrap on the WER change
against the baseline, on the same clips.
"""
import collections, json, random, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


session = lambda rec: re.search(r"-(P\d+)", rec).group(1)
train = [json.loads(l) for l in open(ROOT / "data/artur/train.jsonl", encoding="utf8")]
train_sessions = {session(c["rec"]) for c in train}
train_texts = {norm(c["text"]) for c in train}
leaky = lambda r: session(r["rec"]) in train_sessions or norm(r["text"]) in train_texts


def load(name):
    return {(r["rec"], r["start"]): r for r in map(json.loads, open(ROOT / f"results/artur_hyps_test_{name}.jsonl", encoding="utf8"))}


def wer(rows):
    return sum(r["errs"] for r in rows) / max(1, sum(r["ref_words"] for r in rows))


def ci(rows, base):
    by = collections.defaultdict(lambda: [0, 0, 0])
    for k, r in rows.items():
        s = by[r["speaker"]]
        s[0] += r["errs"]; s[1] += base[k]["errs"]; s[2] += r["ref_words"]
    keys, rnd, diffs = list(by), random.Random(42), []
    for _ in range(2000):
        pick = [by[rnd.choice(keys)] for _ in keys]
        diffs.append((sum(p[0] for p in pick) - sum(p[1] for p in pick)) / sum(p[2] for p in pick))
    diffs.sort()
    return diffs[50], diffs[1949], sum(s[0] < s[1] for s in by.values()), sum(s[0] > s[1] for s in by.values())


names = sys.argv[1:]
data = {n: load(n) for n in names}
base = data[names[0]]
clean = {k for k, r in base.items() if not leaky(r)}
print(f"test clips {len(base)}, leak-free {len(clean)}, speakers {len({base[k]['speaker'] for k in clean})}")
secs = sorted({r["section"] for r in base.values()})
hours = {s: sum(base[k]["end"] - base[k]["start"] for k in clean if base[k]["section"] == s) / 3600 for s in secs}
print("leak-free hours:", {s: round(h, 2) for s, h in hours.items()})
for n in names:
    d = data[n]
    print(f"\n{n}\n  all clips  WER {wer(d.values()):.2%}\n  leak-free  WER {wer([d[k] for k in clean]):.2%}")
    for s in secs:
        print(f"    {s:10} {wer([d[k] for k in clean if d[k]['section'] == s]):.2%}")
    if n != names[0]:
        a = ci({k: d[k] for k in clean}, base)
        print(f"  vs {names[0]} (leak-free): 95% CI {a[0]:+.2%} to {a[1]:+.2%}, speakers better {a[2]}, worse {a[3]}")
