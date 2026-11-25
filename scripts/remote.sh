#!/usr/bin/env bash
# Remote access: chat and ComfyUI behind a password gate, each on a Cloudflare quick tunnel.
# Usage: remote.sh up | down | status
# Services run as transient systemd user units, so they outlive this shell but not a reboot.
# Tunnel URLs change every time "up" runs.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PW="$HOME/.config/localai/tunnel_password"
CF="$HOME/.local/bin/cloudflared"
UNITS=(localai-chat localai-comfy localai-gate-chat localai-gate-comfy localai-tunnel-chat localai-tunnel-comfy)
urls() {
  for u in chat comfy; do
    printf '%-6s %s\n' "$u" "$(journalctl --user -u "localai-tunnel-$u" --since "-15min" -o cat 2>/dev/null | grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' | tail -n1)"
  done
}
run() { local name=$1; shift; systemd-run --user --quiet --unit="$name" --collect --property=Restart=on-failure --property=RestartSec=5 --working-directory="$ROOT" "$@"; }
case "${1:-}" in
  up)
    [ -s "$PW" ] || (umask 077; python3 -c "import secrets;print(secrets.token_urlsafe(18))" > "$PW")
    run localai-chat "$ROOT/third_party/llama.cpp/build-hip/bin/llama-server" -m "$ROOT/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-IQ4_XS.gguf" --host 127.0.0.1 --port 8080 -ngl 99 -c 16384 --parallel 1 --sleep-idle-seconds 300
    run localai-comfy "$ROOT/third_party/ComfyUI/.venv/bin/python" "$ROOT/third_party/ComfyUI/main.py" --listen 127.0.0.1 --port 8188 --reserve-vram 6
    run localai-gate-chat "$ROOT/.venv/bin/python" -I "$ROOT/scripts/auth_proxy.py" 18080 http://127.0.0.1:8080 "$PW"
    run localai-gate-comfy "$ROOT/.venv/bin/python" -I "$ROOT/scripts/auth_proxy.py" 18188 http://127.0.0.1:8188 "$PW"
    run localai-tunnel-chat "$CF" tunnel --no-autoupdate --url http://127.0.0.1:18080
    run localai-tunnel-comfy "$CF" tunnel --no-autoupdate --url http://127.0.0.1:18188
    ;;
  down) for u in "${UNITS[@]}"; do systemctl --user stop "$u" 2>/dev/null; done ;;
  status) for u in "${UNITS[@]}"; do printf '%-22s %s\n' "$u" "$(systemctl --user is-active "$u")"; done; urls ;;
  *) echo "usage: $0 up|down|status"; exit 2 ;;
esac
