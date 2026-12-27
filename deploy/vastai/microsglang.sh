#!/bin/bash
# micro-sglang OpenAI-compatible server + RadixAttention chat UI (managed by supervisor)
# Open access: no API key. Do not expose sensitive data through this port.
utils=/opt/supervisor-scripts/utils
. "${utils}/logging.sh"
. "${utils}/environment.sh"

source /venv/main/bin/activate
export HF_HOME=/workspace/.hf_home
# guard against prefill-logit spikes: 2048 tok x 151936 vocab x 2 B = 622 MB
# (more than the free VRAM next to llama.cpp + micro-vllm, which OOM-killed the engine)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

M="${MICRO_SGLANG_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
P="${MICRO_SGLANG_PORT:-10201}"

cd /workspace/micro-sglang || exit 1

# float16 is required: this GPU (sm_61) has no native bf16, which --dtype auto picks
exec python -m micro_sglang serve \
  --model "$M" \
  --dtype float16 \
  --host 0.0.0.0 \
  --port "$P" \
  --served-model-name qwen2.5-0.5b-instruct \
  --max-model-len 8192 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 512 \
  --max-total-tokens "${MICRO_SGLANG_KV_TOKENS:-24576}"
