#!/usr/bin/env bash
# ComfyUI at http://127.0.0.1:8188. --reserve-vram 6 is required: without it VAE decode runs out of memory.
# Stop any chat model first. At 1280x704 use the "VAE Decode (Tiled)" node, not plain "VAE Decode".
cd "$(dirname "$0")/../third_party/ComfyUI"
exec .venv/bin/python main.py --listen 127.0.0.1 --port 8188 --reserve-vram 6 "$@"
