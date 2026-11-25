#!/usr/bin/env python3
"""Tool-calling smoke test against a running OpenAI-compatible server (default http://127.0.0.1:8080).

Usage: tool_calls.py <label> [base-url]
Six requests, each checked for the right tool (or none) and the right arguments. Appends to results/tool_calls.jsonl.
"""
import json, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
label = sys.argv[1]
URL = (sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8080") + "/v1/chat/completions"


def fn(name, desc, **props):
    req = [k for k in props]
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": {k: {"type": t} for k, t in props.items()}, "required": req}}}


TOOLS = [
    fn("get_weather", "Current weather for a city", city="string"),
    fn("convert_currency", "Convert an amount between currencies (ISO codes)", amount="number", source="string", target="string"),
    fn("create_event", "Add a calendar event", title="string", date="string", time="string"),
    fn("search_files", "Search local files by text", query="string"),
]
CASES = [
    ("weather", "What's the weather like in Maribor right now?", "get_weather", lambda a: "maribor" in a.get("city", "").lower()),
    ("currency", "How many US dollars is 250 euros?", "convert_currency", lambda a: float(a.get("amount", 0)) == 250 and a.get("source", "").upper() == "EUR" and a.get("target", "").upper() == "USD"),
    ("event_sl", "Dodaj v koledar sestanek z Ano 3. decembra 2026 ob 14:30.", "create_event", lambda a: "2026-12-03" in a.get("date", "") or "3" in a.get("date", "")),
    ("files", "Find my notes that mention the ARTUR corpus.", "search_files", lambda a: "artur" in a.get("query", "").lower()),
    ("no_tool", "What is 17 times 3?", None, None),
    ("two_tools", "What's the weather in Ljubljana and in Koper?", "get_weather", lambda a: a.get("city", "").lower() in ("ljubljana", "koper")),
]
score = 0
with open(ROOT / "results/tool_calls.jsonl", "a") as out:
    for cid, prompt, want, check in CASES:
        body = {"messages": [{"role": "user", "content": prompt}], "tools": TOOLS, "temperature": 0, "max_tokens": 4096}
        t = time.time()
        d = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))
        msg = d["choices"][0]["message"]
        calls = [(c["function"]["name"], json.loads(c["function"]["arguments"] or "{}")) for c in msg.get("tool_calls") or []]
        if want is None:
            ok = not calls and "51" in (msg.get("content") or "")
        else:
            ok = bool(calls) and all(n == want and check(a) for n, a in calls)
            if cid == "two_tools":
                ok = ok and len(calls) == 2
        score += ok
        rec = {"label": label, "case": cid, "pass": ok, "calls": calls, "content": (msg.get("content") or "")[:300], "secs": round(time.time() - t, 1)}
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(cid, ok, calls, rec["secs"], flush=True)
print(f"== {label}: {score}/{len(CASES)}")
