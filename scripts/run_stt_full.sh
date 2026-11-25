#!/usr/bin/env bash
# Full-test-set STT comparison; order reversed from run_stt.sh to expose warm-up effects.
cd "$(dirname "$0")/.."
N=100000
go() {
  echo "=== $*"
  timeout 1500 .venv/bin/python -I scripts/stt_eval.py "$@" 2>&1 | grep -E '^\{|Error|error' | cut -c1-260
  echo "exit ${PIPESTATUS[0]}"
}
go hf openai/whisper-large-v3 "$N"
go hf openai/whisper-large-v3-turbo "$N"
go hf openai/whisper-large-v3 "$N"
go cpp hip models/whisper/ggml-large-v3-turbo.bin "$N"
go cpp hip models/whisper/ggml-large-v3-turbo-q8_0.bin "$N"
go cpp vulkan models/whisper/ggml-large-v3-turbo.bin "$N"
