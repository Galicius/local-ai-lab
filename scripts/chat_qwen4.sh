#!/usr/bin/env bash
# Qwen4-35B-A3B (UD-IQ3_XXS) on upstream llama.cpp ROCm, with MTP drafting and a GPU cache for RAM-resident experts.
# Web UI/API at http://127.0.0.1:8080. About 90 tok/s on an RX 7900 XT at 64K context.
#   CTX=131072 scripts/chat_qwen4.sh       longer context (more experts move to RAM, a little slower)
#   CACHE=2000 scripts/chat_qwen4.sh       expert cache in MiB (default 1500)
#   scripts/chat_qwen4.sh --reasoning-effort low   (Qwen4 accepts xhigh, high, low, off; not medium)
# The number of layers whose experts stay in RAM (-ncmoe) is picked from the VRAM free at start,
# because a model that overflows VRAM drops to ~20 tok/s and can stall the desktop.
set -eu
cd "$(dirname "$0")/.."
CTX=${CTX:-65536}
CACHE=${CACHE:-1500}
MARGIN=${MARGIN:-512}   # MiB left free for the desktop to grow
M=models/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf

dev=$(dirname "$(grep -l 0x1002 /sys/class/drm/card*/device/vendor | head -1)")
free=$(( ($(cat "$dev/mem_info_vram_total") - $(cat "$dev/mem_info_vram_used")) / 1048576 ))
# Measured for this file: 16134 MiB of weights with every expert on the GPU, 306 MiB per RAM-resident
# expert layer (layers 0-23), KV about 25 MiB per 1K context, compute and runtime 1500 MiB + 5 per 1K context.
k=$(( CTX / 1024 ))
need0=$(( 16134 + 30 * k + CACHE + 1500 ))
ncmoe=0
while (( need0 - 306 * ncmoe > free - MARGIN )); do ncmoe=$((ncmoe + 1)); done
if (( ncmoe > 24 )); then
  echo "Only $free MiB VRAM free; close GPU apps or lower CTX/CACHE." >&2; exit 1
fi
echo "VRAM free $free MiB -> experts of $ncmoe layers in RAM, cache $CACHE MiB, context $CTX" >&2

# --load-mode none: mmap loading stalled for minutes under RAM pressure. -ot keeps the 10.7 GiB engram table on disk;
# its rows are read through the page cache, so the first minutes after big file copies run slower (54 vs 92 tok/s seen).
exec third_party/llama.cpp-master/build-hip/bin/llama-server -m "$M" \
  --host 127.0.0.1 --port 8080 -ngl 99 -fa on -np 1 -c "$CTX" \
  --load-mode none --lazy-mode on -ot per_layer_token_embd=CPU \
  -ncmoe "$ncmoe" --moe-cache-mib "$CACHE" \
  --spec-type draft-mtp --spec-draft-n-max 2 -ctkd q8_0 -ctvd q8_0 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 "$@"
