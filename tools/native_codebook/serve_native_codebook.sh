#!/usr/bin/env bash
# Serve a converted native_codebook checkpoint (TP=1 only).
# usage: serve_native_codebook.sh <converted_dir> [gpu] [port]
#
# Delegates to serve_native_codebook_local.py, which loads the repo's
# native_codebook modules in-process instead of copying them into
# site-packages. In a tree installed with `pip install -e .` the modules are
# already the active ones and `vllm serve` works directly; this wrapper exists
# for envs whose installed vllm is a separate copy.
#
# CUDA graphs are left on (the default). --enforce-eager costs 1.7-3x on
# decode: the lookup kernel is launched per projection group with no replay.
set -euo pipefail
MODEL=${1:?usage: serve_native_codebook.sh <converted_dir> [gpu] [port]}
GPU=${2:-2}
PORT=${3:-8000}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYTHON=${PYTHON:-python}

CUDA_VISIBLE_DEVICES=$GPU exec "$PYTHON" "$HERE/serve_native_codebook_local.py" "$MODEL" \
  --quantization native_codebook \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.85 \
  --port "$PORT"
