#!/usr/bin/env bash
# Evaluate all Whisper engines on the same FLEURS Slovenian clips.
cd "$(dirname "$0")/.."
T=models/whisper/ggml-large-v3-turbo.bin
Q=models/whisper/ggml-large-v3-turbo-q8_0.bin
N=${1:-100}
go() {
  echo "=== $*"
  timeout 900 .venv/bin/python -I scripts/stt_eval.py "$@" 2>&1 | grep -vE '^\(null\)|Fetching|it/s' | cut -c1-500 | tail -n 5
  echo "exit ${PIPESTATUS[0]}"
}
go cpp vulkan "$T" "$N"
go cpp hip "$T" "$N"
go cpp vulkan "$Q" "$N"
go cpp hip "$Q" "$N"
go hf openai/whisper-large-v3-turbo "$N"
go hf openai/whisper-large-v3 "$N"
