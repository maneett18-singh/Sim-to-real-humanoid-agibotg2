#!/bin/bash
DP3_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export UV_CACHE_DIR="$DP3_ROOT/.cache/uv"
export HF_HOME="$DP3_ROOT/.cache/huggingface"
export TORCH_HOME="$DP3_ROOT/.cache/torch"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export PYTHONUNBUFFERED=1
export PYTHONPATH="$DP3_ROOT${PYTHONPATH:+:$PYTHONPATH}"
