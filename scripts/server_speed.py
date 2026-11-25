#!/usr/bin/env python3
"""Time llama-server decode on real prompts, where speculative (MTP) drafting can be judged.

Usage: server_speed.py <label> <llama-server binary> <model.gguf> [extra server args...]
llama-bench uses synthetic tokens, so drafting gains only show here. Each prompt runs with
reasoning effort medium, temperature 0.6, seed 1, 768 new tokens. Appends to results/llm_server_speed.jsonl.
"""
import json, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = 8092
PROMPTS = {
    "code": "Write a Python CLI that tails a log file, counts HTTP status codes per minute and prints a table every 10 seconds.",
    "prose": "Explain how a heat pump works to someone who has never heard of one, in about 300 words.",
    "reasoning": "A shop sells pens at 3 for 2 euros and notebooks at 5 euros each. Maja buys 14 pens and some notebooks and pays 39.33 euros rounded. Is that possible? Work it out step by step.",
    "json": "Produce a JSON array of 12 invented employees with fields id, name, department, salary, start_date. Output only JSON.",
    "sl": "Napiši kratek opis Ljubljane za turistični vodnik, približno 200 besed.",
}


def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))


label, binary, model, *extra = sys.argv[1:]
log = open(ROOT / "logs/server_speed.log", "a")
srv = subprocess.Popen([binary, "-m", model, "--port", str(PORT), "--host", "127.0.0.1", "-ngl", "99", "-fa", "on",
                        "-c", "16384", "-np", "1", "--min-p", "0", "--reasoning-effort", "medium", *extra], stdout=log, stderr=log)
try:
    for _ in range(150):
        if srv.poll() is not None:
            sys.exit(f"server exited {srv.returncode}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            break
        except OSError:
            time.sleep(2)
    post({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})  # warm-up
    rows = []
    with open(ROOT / "results/llm_server_speed.jsonl", "a") as out:
        for pid, prompt in PROMPTS.items():
            d = post({"messages": [{"role": "user", "content": prompt}], "temperature": 0.6, "top_p": 0.95, "top_k": 20,
                      "seed": 1, "max_tokens": 768})
            t = d["timings"]
            rec = {"label": label, "prompt": pid, "tokens": t["predicted_n"], "tg_ts": round(t["predicted_per_second"], 1),
                   "pp_ts": round(t["prompt_per_second"], 1), "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted"),
                   "extra": extra}
            rows.append(rec)
            out.write(json.dumps(rec) + "\n")
            print(label, pid, rec["tokens"], rec["tg_ts"], rec["draft_n"], rec["draft_accepted"], flush=True)
    tot_tok = sum(r["tokens"] for r in rows)
    tot_s = sum(r["tokens"] / r["tg_ts"] for r in rows)
    print(f"== {label}: {tot_tok / tot_s:.1f} tok/s overall", flush=True)
finally:
    srv.terminate()
    srv.wait(timeout=30)
    time.sleep(5)
