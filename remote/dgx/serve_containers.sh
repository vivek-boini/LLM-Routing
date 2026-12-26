#!/usr/bin/env bash
# Start the DGX Spark model servers as containers (ARM64: use NVIDIA's container, not pip).
#
# 1. Pick the vLLM image from NVIDIA's DGX Spark vLLM playbook / NGC catalog and export it:
#      export VLLM_IMAGE=<image from the playbook>
# 2. bash remote/dgx/serve_containers.sh
#
# All servers share the one GB10 GPU, so memory shares must sum to < 0.9.
# Defaults: edge-small (1.5B, BF16) 0.12, edge-medium (7B, FP8) 0.25, optional cloud stand-in.
set -euo pipefail
: "${VLLM_IMAGE:?set VLLM_IMAGE to the vLLM container image from the NVIDIA DGX Spark playbook}"
HF_CACHE=${HF_CACHE:-$HOME/.cache/huggingface}
mkdir -p logs "$HF_CACHE"

start() {  # name model port mem_util extra...
  local name=$1 model=$2 port=$3 util=$4; shift 4
  docker rm -f "llm-$name" >/dev/null 2>&1 || true
  docker run -d --name "llm-$name" --gpus all --ipc=host --network host \
    -v "$HF_CACHE:/root/.cache/huggingface" -e HF_TOKEN="${HF_TOKEN:-}" \
    "$VLLM_IMAGE" vllm serve "$model" --port "$port" --host 0.0.0.0 \
    --gpu-memory-utilization "$util" --max-model-len "${MAX_LEN:-8192}" --served-model-name "$model" "$@"
  echo "started $name ($model) on port $port"
}

start edge-small  "${EDGE_SMALL_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}" 8001 "${EDGE_SMALL_UTIL:-0.12}"
start edge-medium "${EDGE_MEDIUM_MODEL:-Qwen/Qwen2.5-7B-Instruct}"  8002 "${EDGE_MEDIUM_UTIL:-0.25}" --quantization fp8
if [ "${CLOUD_STANDIN:-0}" = "1" ]; then
  # Large local model used as a "cloud" for load tests (see configs/profiles/dgx.yaml comment).
  start cloud-standin "${CLOUD_STANDIN_MODEL:-Qwen/Qwen2.5-32B-Instruct-AWQ}" 8003 "${CLOUD_STANDIN_UTIL:-0.4}"
fi

for port in 8001 8002 $([ "${CLOUD_STANDIN:-0}" = "1" ] && echo 8003); do
  for i in $(seq 1 180); do
    curl -sf "http://localhost:$port/health" >/dev/null && { echo "port $port ready"; break; }
    sleep 5
  done
done
echo "logs: docker logs -f llm-edge-small"
