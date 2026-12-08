#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
MODEL_DIR=${MODEL_DIR:-$ROOT/.models/JEV-27B-VL}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export VLLM_PLUGINS=mdot_jev_compat
ADAPTER_ARGS=()
if [[ ${ENABLE_LORA:-1} == 1 ]]; then
  ADAPTER_ARGS=(--enable-lora --max-lora-rank 32 --lora-modules "jev-decision=$MODEL_DIR/adapter_vllm")
fi
exec "$ROOT/.venv-jev/bin/python" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_DIR" --served-model-name autotrust/JEV-27B-VL \
  --host 127.0.0.1 --port "${PORT:-8027}" \
  --tensor-parallel-size "${TP:-2}" --dtype bfloat16 \
  --cpu-offload-gb "${CPU_OFFLOAD_GB:-0}" \
  "${ADAPTER_ARGS[@]}" \
  --logprobs-mode processed_logprobs --max-model-len "${MAX_MODEL_LEN:-8192}" \
  --enable-prefix-caching --mamba-cache-mode align \
  --limit-mm-per-prompt '{"image":4,"video":0}' --max-num-seqs "${MAX_NUM_SEQS:-4}" \
  --max-num-batched-tokens "${MAX_BATCHED_TOKENS:-2048}" \
  --mm-processor-kwargs '{"max_pixels":307200}' \
  --trust-request-chat-template --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.90}" --enforce-eager "$@"
