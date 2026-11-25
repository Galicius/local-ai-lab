#!/usr/bin/env bash
# Fast local chat: Ternary Bonsai 2.5 27B (Q2_0 + MTP draft head) on the PrismML llama.cpp fork, ROCm.
# About 90 tokens/s on an RX 7900 XT. Web UI/API at http://127.0.0.1:8080
# 64K context by default (about 12.7 GB VRAM). For 128K: LONG=1 scripts/chat_bonsai.sh (8-bit KV, about 11% slower).
# Slovenian is weaker than Qwen3.8-27B (scripts/chat.sh); use that one for Slovenian text.
cd "$(dirname "$0")/.."
CTX=(-c 65536)
[ "${LONG:-0}" = 1 ] && CTX=(-c 131072 -ctk q8_0 -ctv q8_0)
exec third_party/prism-llama.cpp/build-hip/bin/llama-server \
  -m models/Ternary-Bonsai-2.5-27B-GGUF/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf \
  --host 127.0.0.1 --port 8080 -ngl 99 -fa on -np 1 "${CTX[@]}" \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 \
  --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 2 --spec-draft-p-min 0 "$@"
