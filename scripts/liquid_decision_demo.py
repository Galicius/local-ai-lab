#!/usr/bin/env python3
"""Run Liquid AI decision demos against this checkout's local llama.cpp.

The Omni demo uses the public speech sample in data/liquid-decision/jfk.wav:
https://github.com/ggml-org/whisper.cpp/blob/b0a11594aec50892a02cd8d129eee2dfe93a8bb8/samples/jfk.wav
"""

import argparse
import base64
import json
from pathlib import Path
import socket
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


ROOT = Path(__file__).resolve().parents[1]
MODELS = {"omni": "d1-Omni-2B", "vision": "d1-2B"}
BACKENDS = {"hip": "ROCm0", "vulkan": "Vulkan0"}


def choice(instructions, **criteria):
    return {"type": "choice", "instructions": instructions, "criteria": criteria}


def yes_no(instructions):
    return {"type": "noul", "instructions": instructions}


def data_url(mime, data):
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def demo_cases(model):
    tickets = {
        "Double charge": "My card was charged twice for order 391. Please refund the duplicate.",
        "Slovenian delivery": "Paket še ni prispel, čeprav sledenje kaže, da je bil dostavljen.",
        "Overlapping issues": "The app freezes at checkout, but my card shows a pending charge.",
    }
    for name, ticket in tickets.items():
        yield name, {
            "state": ticket,
            "questions": {
                "team": choice(
                    "Which team should handle the primary issue?",
                    billing="Card charges, invoices and refunds",
                    delivery="Missing or late packages and delivery tracking",
                    technical="App or website problems",
                ),
                "refund": yes_no("Does the message explicitly ask for a refund?"),
            },
        }

    for status in ("OK", "E42"):
        panel = subprocess.check_output([
            "magick", "-size", "640x360", "xc:#16202a", "-font", "DejaVu-Sans",
            "-gravity", "center", "-pointsize", "100", "-fill", "#ffffff",
            "-annotate", "0", status, "png:-",
        ])
        yield f"Status panel showing {status}", {
            "state": "Screenshot of a device status panel.",
            "files": [data_url("image/png", panel)],
            "questions": {
                "status": choice("What status is visible?", ok="OK", error="E42"),
                "escalate": yes_no("Does the display show an error code?"),
            },
        }

    if model == "omni":
        audio = (ROOT / "data/liquid-decision/jfk.wav").read_bytes()
        yield "Public speech recording", {
            "state": "Public audio recording.",
            "files": [data_url("audio/wav", audio)],
            "questions": {
                "kind": choice(
                    "What best describes the recording?",
                    speech="Speech addressed to an audience",
                    conversation="A conversation between people",
                    music="Music without speech",
                ),
                "language": choice(
                    "What language is the speaker using?",
                    english="English", spanish="Spanish", french="French",
                ),
                "clarity": {
                    "type": "score",
                    "instructions": "How easy are the spoken words to understand?",
                    "criteria": ["Unintelligible", "Partly intelligible", "Clearly intelligible"],
                },
            },
        }


def run(model, backend, port, cases=demo_cases):
    name = MODELS[model]
    weights = ROOT / "models" / f"{name}-GGUF"
    log = ROOT / "logs" / f"liquid-{model}-{backend}.log"
    log.parent.mkdir(exist_ok=True)

    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", port))
        port = probe.getsockname()[1]

    command = [
        ROOT / "third_party/llama.cpp" / f"build-{backend}" / "bin/llama-server",
        "--host", "127.0.0.1", "--port", str(port), "--offline", "--no-ui",
        "--cors-origins", "http://127.0.0.1", "--verbosity", "4",
        "--device", BACKENDS[backend], "-ngl", "all", "-b", "8192", "-ub", "8192",
        "-c", "8192", "-np", "1", "--alias", name,
        "-m", weights / f"{name}-Q8_0.gguf",
        "--mmproj", weights / f"mmproj-{name}-Q8_0.gguf",
    ]
    base = f"http://127.0.0.1:{port}"
    local_http = build_opener(ProxyHandler({}))
    with log.open("w") as log_file, subprocess.Popen(
        command, stdout=log_file, stderr=subprocess.STDOUT
    ) as server:
        try:
            for _ in range(120):
                if server.poll() is not None:
                    raise RuntimeError(f"llama-server exited. See {log}")
                try:
                    with local_http.open(f"{base}/v1/models", timeout=1) as response:
                        if json.load(response)["data"][0]["id"] == name:
                            break
                except (URLError, TimeoutError):
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError(f"llama-server did not become ready. See {log}")

            print(f"\n{name} Q8_0 on {BACKENDS[backend]}", flush=True)
            for title, payload in cases(model):
                request = Request(
                    f"{base}/v1/systemone",
                    json.dumps(payload).encode(),
                    {"Content-Type": "application/json"},
                )
                try:
                    with local_http.open(request, timeout=60) as response:
                        body = json.load(response)
                except HTTPError as error:
                    raise RuntimeError(f"{title}: {error.read().decode()}") from error
                print(f"\n{title}\n{payload['state']}", flush=True)
                print(json.dumps(body, indent=2), flush=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("all", *MODELS), default="omni")
    parser.add_argument("--backend", choices=BACKENDS, default="hip")
    parser.add_argument("--port", type=int, default=0, help="Loopback port (default: auto)")
    args = parser.parse_args()
    for selected in MODELS if args.model == "all" else (args.model,):
        run(selected, args.backend, args.port)
