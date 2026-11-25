#!/usr/bin/env python3
"""Build clip manifests from ARTUR standardised transcripts, with speaker-disjoint splits.

Usage: artur_prepare.py
Reads data/artur/trs and data/artur/audio; writes data/artur/wav16/*.wav (16 kHz mono) and
data/artur/{train,dev,test}.jsonl. Recordings that share a speaker always land in the same split.

Dropped clips: overlapped speech, background speech, unintelligible or indeterminate voice, and
anonymised names. Dropped from the text: fillers (#eee) and cut-off words (oziris()).
"""
import collections, glob, json, random, re, subprocess, xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
A = ROOT / "data/artur"
SECTIONS = {"N-Prosti": "Artur-N/Artur-N-Prosti-RT", "N-PDom": "Artur-N/Artur-N-PDom-RT",
            "N-Obrazi": "Artur-N/Artur-N-Obrazi-RT", "J-Splosni": "Artur-J/Artur-J-Splosni-RT"}
MAX_CLIP, MIN_CLIP = 25.0, 1.0
BAD_EVENTS = {"unintelligible", "indeterminate voice"}
stats = collections.Counter()


def clean(text):
    """Return training text, or None if the segment must be discarded."""
    if "[" in text or "]" in text:
        return None
    out = []
    for w in text.replace('"', " ").replace("+", " ").split():
        if w.startswith("#") or "()" in w:
            continue
        out.append(w)
    return " ".join(out)


def segments(path):
    """Yield (start, end, text, speaker) per Sync interval. Bad intervals have text None."""
    root = ET.fromstring(open(path, "rb").read().decode("utf8", "replace").encode())
    names = {s.get("id"): s.get("name") for s in root.iter("Speaker")}
    bg = False
    for turn in root.iter("Turn"):
        ids = (turn.get("speaker") or "").split()
        end_turn = float(turn.get("endTime"))
        start, text, bad = float(turn.get("startTime")), [turn.text or ""], False
        for el in turn:
            if el.tag == "Sync":
                t = float(el.get("time"))
                yield start, t, None if bad or bg else "".join(text), ids, names
                start, text, bad = t, [], bg
            elif el.tag == "Event":
                bad = bad or el.get("desc") in BAD_EVENTS
            elif el.tag == "Background":
                bg = el.get("type") == "speech" and el.get("level") != "off"
                bad = bad or bg
            elif el.tag == "Who":
                pass
            text.append(el.tail or "")
        yield start, end_turn, None if bad or bg else "".join(text), ids, names


def clips(path, section):
    rec = Path(path).name.replace("-std.trs", "")
    cur = None
    def flush():
        nonlocal cur
        if cur and cur["text"] and cur["end"] - cur["start"] >= MIN_CLIP:
            stats["clips"] += 1
            yield {"rec": rec, "section": section, "speaker": cur["speaker"], "start": round(cur["start"], 3),
                   "end": round(cur["end"], 3), "text": cur["text"]}
        cur = None
    for s, e, raw, ids, names in segments(path):
        if e <= s or (raw is not None and not raw.strip()):
            yield from flush()
            continue
        if len(ids) != 1 or raw is None:
            if len(ids) > 1:
                stats["drop_overlap_s"] += e - s
            elif raw is not None or ids:
                stats["drop_bad_s"] += e - s
            yield from flush()
            continue
        text = clean(raw)
        if text is None:
            stats["drop_anon_s"] += e - s
            yield from flush()
            continue
        spk = names.get(ids[0], ids[0])
        if not text:
            yield from flush()
            continue
        if e - s > MAX_CLIP:
            stats["drop_long_s"] += e - s
            yield from flush()
            continue
        if cur and cur["speaker"] == spk and e - cur["start"] <= MAX_CLIP and s - cur["end"] < 0.5:
            cur["end"], cur["text"] = e, cur["text"] + " " + text
        else:
            yield from flush()
            cur = {"start": s, "end": e, "text": text, "speaker": spk}
    yield from flush()


all_clips = []
for section, sub in SECTIONS.items():
    for f in sorted(glob.glob(str(A / "trs/Artur1.0/Artur-TRS" / sub / "**/*-std.trs"), recursive=True)):
        all_clips += clips(f, section)

wavs = {Path(p).name.replace("-avd.wav", ""): p for p in glob.glob(str(A / "audio/**/*.wav"), recursive=True)}
missing = {c["rec"] for c in all_clips} - set(wavs)
print("recordings without audio:", len(missing))
all_clips = [c for c in all_clips if c["rec"] in wavs]

# Union recordings and speakers so no speaker crosses splits.
parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x
for c in all_clips:
    parent[find("r:" + c["rec"])] = find("s:" + c["speaker"])
    # Dialogue tracks of one conversation share a P-number and must stay in one split.
    parent[find("p:" + re.search(r"-(P\d+)", c["rec"]).group(1))] = find("r:" + c["rec"])
groups = collections.defaultdict(list)
for c in all_clips:
    groups[find("r:" + c["rec"])].append(c)

random.seed(42)
split = {}
for section in SECTIONS:
    ids = sorted(g for g, cs in groups.items() if g not in split and cs[0]["section"] == section)
    random.shuffle(ids)
    for i, g in enumerate(ids):
        split[g] = "test" if i % 10 == 0 else "dev" if i % 20 == 1 else "train"

out = collections.defaultdict(list)
for g, cs in groups.items():
    out[split[g]] += cs
summary = {}
for name, cs in out.items():
    random.shuffle(cs)
    with open(A / f"{name}.jsonl", "w", encoding="utf8") as f:
        for c in cs:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    by = collections.Counter()
    for c in cs:
        by[c["section"]] += c["end"] - c["start"]
    summary[name] = {"clips": len(cs), "hours": round(sum(by.values()) / 3600, 1), "speakers": len({c["speaker"] for c in cs}),
                     "recordings": len({c["rec"] for c in cs}), "hours_by_section": {k: round(v / 3600, 1) for k, v in by.items()}}
spk = {k: {c["speaker"] for c in v} for k, v in out.items()}
rec = {k: {c["rec"] for c in v} for k, v in out.items()}
assert not (spk["test"] & spk["train"] or spk["dev"] & spk["train"] or spk["test"] & spk["dev"]), "speaker leak"
assert not (rec["test"] & rec["train"] or rec["dev"] & rec["train"] or rec["test"] & rec["dev"]), "recording leak"
print(json.dumps(summary, indent=1))
print({k: round(v / 3600, 1) if k.endswith("_s") else v for k, v in stats.items()}, "(hours for *_s)")

dst = A / "wav16"
dst.mkdir(exist_ok=True)
def convert(rec_id):
    o = dst / f"{rec_id}.wav"
    if o.exists() and o.stat().st_size > 0:
        return 0
    tmp = dst / f".{rec_id}.tmp.wav"
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-threads", "1", "-i", wavs[rec_id], "-ac", "1", "-ar", "16000", str(tmp)], capture_output=True, text=True)
    if r.returncode:
        tmp.unlink(missing_ok=True)
        return rec_id + ": " + r.stderr[:200]
    tmp.rename(o)
    return 0
needed = sorted({c["rec"] for cs in out.values() for c in cs})
with ThreadPoolExecutor(14) as ex:
    errors = [e for e in ex.map(convert, needed) if e]
print("converted recordings:", len(needed), "errors:", errors[:5])
