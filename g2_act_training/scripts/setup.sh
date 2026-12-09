#!/bin/bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
if [[ ! -x "$ACT_ROOT/.venv/bin/python" ]]; then
    uv venv --python 3.12 "$ACT_ROOT/.venv"
fi
requirements="$ACT_ROOT/requirements.lock.txt"
if [[ ! -f "$requirements" ]]; then requirements="$ACT_ROOT/requirements.txt"; fi
uv pip install --python "$ACT_ROOT/.venv/bin/python" -r "$requirements" \
    --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
"$ACT_ROOT/.venv/bin/python" -c 'import torch,lerobot; print("PyTorch",torch.__version__,"CUDA available:",torch.cuda.is_available()); print("GPU:",torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")'
