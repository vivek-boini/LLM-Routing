#!/usr/bin/env bash
# Start one vLLM OpenAI-compatible server in the background and wait until it is ready.
# Works on Kaggle, Colab and any Linux box with an NVIDIA GPU and `pip install vllm`.
# (On the DGX Spark use remote/dgx/serve_containers.sh instead: ARM64 needs NVIDIA's container.)
#
# Usage: bash remote/serve_vllm.sh NAME MODEL PORT [GPU] [MEM_UTIL] [MAX_LEN] [DTYPE] [EXTRA...]
#   bash remote/serve_vllm.sh edge-small  Qwen/Qwen2.5-1.5B-Instruct 8001 0 0.85 4096 half
#   bash remote/serve_vllm.sh edge-medium Qwen/Qwen2.5-3B-Instruct   8002 1 0.85 4096 half
# Colab (one T4, both models on GPU 0): use MEM_UTIL 0.42 for each.
# T4 has no bfloat16: use DTYPE=half. Logs: logs/vllm_NAME.log
set -euo pipefail
NAME=$1; MODEL=$2; PORT=$3; GPU=${4:-0}; UTIL=${5:-0.85}; MAXLEN=${6:-4096}; DTYPE=${7:-auto}
shift $(( $# < 7 ? $# : 7 ))
mkdir -p logs
CUDA_VISIBLE_DEVICES=$GPU nohup vllm serve "$MODEL" \
  --port "$PORT" --host 0.0.0.0 \
  --gpu-memory-utilization "$UTIL" --max-model-len "$MAXLEN" --dtype "$DTYPE" \
  --served-model-name "$MODEL" "$@" > "logs/vllm_${NAME}.log" 2>&1 &
echo $! > "logs/vllm_${NAME}.pid"
echo "starting $NAME ($MODEL) on GPU $GPU port $PORT, pid $(cat logs/vllm_${NAME}.pid)"
for i in $(seq 1 180); do
  if curl -sf "http://localhost:${PORT}/health" > /dev/null; then
    echo "$NAME ready: http://localhost:${PORT}/v1"; exit 0
  fi
  if ! kill -0 "$(cat logs/vllm_${NAME}.pid)" 2>/dev/null; then
    echo "$NAME exited; last log lines:"; tail -30 "logs/vllm_${NAME}.log"; exit 1
  fi
  sleep 5
done
echo "$NAME not ready after 15 min; see logs/vllm_${NAME}.log"; exit 1
