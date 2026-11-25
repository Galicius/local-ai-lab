#!/usr/bin/env python3
"""Run llama-bench over a config matrix, recording speed plus peak VRAM/GTT use.

Usage: bench_llm.py <phase-name> <configs.json>
Each config: {"model": path, "backend": "vulkan"|"hip", "args": [...], "label": str}
Appends one JSON line per config to results/llm_<phase>.jsonl.
"""
import glob, json, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TIMEOUT = 600


def mem(name):
    return int(open(glob.glob(f"/sys/class/drm/card*/device/mem_info_{name}_used")[0]).read()) // 2**20


def wait_idle(limit, timeout=120):
    """Block until the previous run's memory is released; returns False if it never drains."""
    t = time.time()
    while time.time() - t < timeout:
        if mem("vram") <= limit:
            time.sleep(3)
            if mem("vram") <= limit:
                return True
        time.sleep(1)
    return False


def run(cfg, out):
    binary = ROOT / f"third_party/llama.cpp/build-{cfg['backend']}/bin/llama-bench"
    cmd = [str(binary), "-m", str(ROOT / cfg["model"]), "-ngl", "99", "-o", "jsonl", *cfg["args"]]
    settled = wait_idle(IDLE_LIMIT)
    base = {"vram": mem("vram"), "gtt": mem("gtt")}
    peak = dict(base)
    done = threading.Event()

    def sample():
        while not done.wait(0.5):
            peak["vram"] = max(peak["vram"], mem("vram"))
            peak["gtt"] = max(peak["gtt"], mem("gtt"))

    threading.Thread(target=sample, daemon=True).start()
    rec = {**cfg, "base_mib": base, "settled": settled}
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT)
        rec["exit"] = p.returncode
        rows = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]
        for r in rows:
            key = "pp" if r["n_prompt"] else "tg"
            rec[f"{key}_ts"] = round(r["avg_ts"], 1)
            rec[f"{key}_sd"] = round(r["stddev_ts"], 2)
        if not rows:
            rec["stderr_tail"] = p.stderr[-600:]
    except subprocess.TimeoutExpired:
        rec["exit"] = "timeout"
    done.set()
    rec["peak_mib"] = peak
    rec["secs"] = round(time.time() - t0)
    out.write(json.dumps(rec) + "\n")
    out.flush()
    print(cfg["label"], cfg["backend"], rec.get("pp_ts"), rec.get("tg_ts"), peak, rec["exit"], flush=True)


phase, configs = sys.argv[1], json.load(open(sys.argv[2]))
IDLE_LIMIT = mem("vram") + 300  # desktop baseline, measured with nothing loaded
print("idle limit MiB:", IDLE_LIMIT, flush=True)
with open(ROOT / f"results/llm_{phase}.jsonl", "a") as out:
    for cfg in configs:
        run(cfg, out)
