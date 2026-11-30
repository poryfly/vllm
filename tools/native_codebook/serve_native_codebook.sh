#!/usr/bin/env bash
# Serve a converted native_codebook checkpoint with the patched vLLM (TP=1 only).
# usage: serve_native_codebook.sh <converted_dir> [gpu] [port]
set -euo pipefail
MODEL=${1:?usage: serve_native_codebook.sh <converted_dir> [gpu] [port]}
GPU=${2:-2}
PORT=${3:-8000}
ENV=/opt/miniconda3/envs/vllm_dev
SITE=$ENV/lib/python3.12/site-packages/vllm/model_executor/layers/quantization
SRC=/data2/workscpace/xiongchenhui/vllm_dev/vllm/vllm/model_executor/layers/quantization

# The source tree cannot be imported (no compiled extensions), so keep the installed package in sync.
# __init__.py is NOT copied: the installed one differs from the tree and was patched by hand.
cp "$SRC/native_codebook.py" "$SRC/native_codebook_triton.py" "$SITE/"

CUDA_VISIBLE_DEVICES=$GPU VLLM_ENABLE_V1_MULTIPROCESSING=0 \
"$ENV/bin/vllm" serve "$MODEL" \
  --quantization native_codebook \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --enforce-eager \
  --no-enable-prefix-caching \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.85 \
  --port "$PORT"
