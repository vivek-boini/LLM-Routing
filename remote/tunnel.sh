#!/usr/bin/env bash
# Expose a local port of the remote machine (Kaggle/Colab) through a Cloudflare quick tunnel,
# so the gateway on the laptop can reach the vLLM server. No account needed.
# Usage: bash remote/tunnel.sh PORT      -> prints https://<random>.trycloudflare.com
# Put "<url>/v1" into EDGE_SMALL_URL / EDGE_MEDIUM_URL in the laptop's .env.
# NOTE: anyone with the URL can use the server while the tunnel is up. Stop it when done:
#   kill $(cat logs/tunnel_PORT.pid)
# Latency measured through a tunnel includes the internet round trip; do profiling ON the
# remote machine (localhost), not through the tunnel.
set -euo pipefail
PORT=$1
mkdir -p logs bin
ARCH=$(uname -m); case "$ARCH" in x86_64) A=amd64;; aarch64|arm64) A=arm64;; *) echo "unsupported $ARCH"; exit 1;; esac
if [ ! -x bin/cloudflared ]; then
  curl -sSL -o bin/cloudflared "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-${A}"
  chmod +x bin/cloudflared
fi
nohup bin/cloudflared tunnel --no-autoupdate --url "http://localhost:${PORT}" > "logs/tunnel_${PORT}.log" 2>&1 &
echo $! > "logs/tunnel_${PORT}.pid"
for i in $(seq 1 30); do
  URL=$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "logs/tunnel_${PORT}.log" | head -1 || true)
  if [ -n "$URL" ]; then echo "$URL"; exit 0; fi
  sleep 2
done
echo "no tunnel URL yet; see logs/tunnel_${PORT}.log"; exit 1
