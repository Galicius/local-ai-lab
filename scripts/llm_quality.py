#!/usr/bin/env python3
"""Ask each model the same small task set through llama-server and record answers and speed.

Usage: llm_quality.py [name filter]   (runs only models whose name contains the filter)
Saves results/llm_quality.jsonl. Auto-checks cover only tasks with one verifiable answer; the rest
(code, translation, writing) are saved for a human read. A dozen prompts at one seed is a smoke
test, not a ranking.
"""
import json, re, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = 8091
Q36 = "models/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-"
Q38 = "models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-"
BON = "models/Ternary-Bonsai-2.5-27B-GGUF/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf"
MTP2 = ["-fa", "on", "--min-p", "0", "--spec-type", "draft-mtp", "--spec-draft-n-min", "0", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0"]
BUILDS = {"hip": "llama.cpp/build-hip", "vulkan": "llama.cpp/build-vulkan", "prism-hip": "prism-llama.cpp/build-hip",
          "master-hip": "llama.cpp-master/build-hip"}
Q4 = "models/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
Q4ARGS = ["-fa", "on", "--min-p", "0", "--load-mode", "none", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
          "-ncmoe", "6", "--moe-cache-mib", "1500", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
MODELS = [
    ("Qwen3.6-35B IQ4_XS", "hip", Q36 + "IQ4_XS.gguf", []),
    ("Qwen3.6-35B Q4_K_XL ncmoe8", "hip", Q36 + "Q4_K_XL.gguf", ["-ncmoe", "8"]),
    ("Qwen3.8-27B IQ4_XS", "hip", Q38 + "IQ4_XS.gguf", []),
    ("Qwen3.8-27B Q4_K_XL", "hip", Q38 + "Q4_K_XL.gguf", []),
    ("Bonsai-2.5-27B Q2_0 MTP2 fork", "prism-hip", BON, MTP2),
    ("Bonsai-2.5-27B Q2_0 MTP2 fork medium", "prism-hip", BON, MTP2 + ["--reasoning-effort", "medium"]),
    ("Qwen4-35B IQ3_XXS MTP2", "master-hip", Q4, Q4ARGS),
    ("Qwen4-35B IQ3_XXS MTP2 low", "master-hip", Q4, Q4ARGS + ["--reasoning-effort", "low"]),
    ("gemma-4-26B Q4_K_XL", "vulkan", "models/gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", []),
]
# (id, prompt, regex the final answer must match, or None for manual review)
TASKS = [
    ("arith", "What is 3847 * 29 - 1456? Finish with 'ANSWER: <number>'.", r"ANSWER:\s*\**\s*110,?107"),
    ("seq", "A train leaves at 09:40 and arrives at 13:05, with a 25 minute stop included. How many minutes was it moving? Finish with 'ANSWER: <number>'.", r"ANSWER:\s*\**\s*180\b"),
    ("logic", "Ana is older than Bor. Cene is younger than Bor. Dana is older than Ana. Who is second youngest? Finish with 'ANSWER: <name>'.", r"ANSWER:\s*\**\s*Bor\b"),
    ("trick", "I have 3 apples today. Yesterday I ate 2 apples. How many apples do I have today? Finish with 'ANSWER: <number>'.", r"ANSWER:\s*\**\s*3\b"),
    ("count", "How many times does the letter r appear in 'strawberry raspberry'? Finish with 'ANSWER: <number>'.", r"ANSWER:\s*\**\s*6\b"),
    ("json", 'Return only JSON, no markdown, for: Maja, 31, lives in Maribor. Keys: name, age, city.', r'^\s*\{\s*"name"\s*:\s*"Maja"\s*,\s*"age"\s*:\s*31\s*,\s*"city"\s*:\s*"Maribor"\s*\}\s*$'),
    ("sl_fact", "Odgovori v slovenščini z enim stavkom: kako se imenuje najvišja gora v Sloveniji?", r"Triglav"),
    ("sl_translate", "Prevedi v naravno slovenščino: 'The meeting was postponed because half the team was sick, so we will meet next Tuesday instead.'", None),
    ("sl_write", "Napiši kratko, vljudno e-pošto (3-4 stavki) sodelavcu, da boš jutri zamudil zaradi obiska pri zdravniku.", None),
    ("code", "Write a Python function merge_intervals(intervals) that merges overlapping [start, end] intervals and returns them sorted. Include only the code.", None),
    ("debug", "Why does this Python print [1, 2] on the second call, and how do you fix it?\n\ndef add(x, items=[]):\n    items.append(x)\n    return items\nadd(1)\nprint(add(2))", r"(?i)mutable|default"),
    ("summary", "Summarize in one sentence: 'The city council voted 7-2 on Monday to approve the new tram line, despite objections from shop owners worried about two years of construction. Work begins in spring and is expected to cost 120 million euros.'", r"(?i)tram"),
]


def post(body, timeout):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


out = open(ROOT / "results/llm_quality.jsonl", "a", encoding="utf8")
ONLY = sys.argv[1] if len(sys.argv) > 1 else ""
for name, backend, path, extra in MODELS:
    if ONLY not in name:
        continue
    binary = ROOT / f"third_party/{BUILDS[backend]}/bin/llama-server"
    log = open(ROOT / "logs/llm_quality_server.log", "a")
    srv = subprocess.Popen([str(binary), "-m", str(ROOT / path), "--port", str(PORT), "--host", "127.0.0.1", "-ngl", "99",
                            "-c", "16384", "--parallel", "1", *extra], stdout=log, stderr=log)
    try:
        for _ in range(120):
            if srv.poll() is not None:
                raise RuntimeError(f"server exited {srv.returncode}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
                break
            except OSError:
                time.sleep(2)
        else:
            raise RuntimeError("server never became healthy")
        score = auto = 0
        for tid, prompt, check in TASKS:
            t = time.time()
            rec = {"model": name, "task": tid}
            try:
                d = post({"messages": [{"role": "user", "content": prompt}], "temperature": 0, "seed": 42, "max_tokens": 4096}, 600)
                msg = d["choices"][0]["message"]
                answer = msg.get("content") or ""
                rec.update(answer=answer, finish=d["choices"][0]["finish_reason"], tokens=d["usage"]["completion_tokens"],
                           tps=round(d["timings"]["predicted_per_second"], 1), reasoning_chars=len(msg.get("reasoning_content") or ""))
                if check:
                    auto += 1
                    rec["pass"] = bool(re.search(check, answer))
                    score += rec["pass"]
            except Exception as e:  # keep testing the other tasks and models
                rec["error"] = repr(e)
                auto += bool(check)
            rec["secs"] = round(time.time() - t, 1)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(name, tid, rec.get("pass"), rec.get("tokens"), rec.get("tps"), rec.get("error", ""), flush=True)
        print(f"== {name}: {score}/{auto} auto-checks", flush=True)
    except RuntimeError as e:
        out.write(json.dumps({"model": name, "error": str(e)}) + "\n")
        print(name, "FAILED", e, flush=True)
    finally:
        srv.terminate()
        srv.wait(timeout=30)
        time.sleep(8)
