#!/usr/bin/env bash
# Baseline: current models on ARTUR held-out speakers.
cd "$(dirname "$0")/.."
go() { .venv/bin/python -I scripts/artur_eval.py "$@" 2>&1 | grep -E '^\{|Error|error' | cut -c1-700; echo "exit ${PIPESTATUS[0]}"; }
go turbo openai/whisper-large-v3-turbo
go turbo_fleurs openai/whisper-large-v3-turbo --adapter models/whisper-sl-lora --baseline turbo
go largev3 openai/whisper-large-v3 --baseline turbo
