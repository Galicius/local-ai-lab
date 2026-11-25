#!/usr/bin/env bash
# Download candidate LLM GGUFs into models/ (sequential, priority order)
set -u
cd "$(dirname "$0")/.."
export HF_HUB_ENABLE_HF_TRANSFER=1
HF=.venv/bin/hf
dl() { $HF download "unsloth/$1" "$2" --local-dir "models/$1" >/dev/null 2>&1 && echo "OK $2" || echo "FAIL $2"; }
dl Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q4_K_XL.gguf
dl Qwen3.6-35B-A3B-GGUF Qwen3.6-35B-A3B-UD-IQ4_XS.gguf
dl gemma-4-26B-A4B-it-GGUF gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf
dl Qwen3.6-35B-A3B-GGUF Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
dl Qwen3.8-27B-GGUF Qwen3.8-27B-UD-IQ4_XS.gguf
