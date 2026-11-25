#!/usr/bin/env bash
# Recommended local chat: Qwen3.8-27B IQ4_XS on ROCm, web UI at http://127.0.0.1:8080
cd "$(dirname "$0")/.."
exec third_party/llama.cpp/build-hip/bin/llama-server \
  -m models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-IQ4_XS.gguf \
  --host 127.0.0.1 --port 8080 -ngl 99 -c 16384 --parallel 1 "$@"
