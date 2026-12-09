#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

uv venv --allow-existing --python 3.12 .venv
# Use the CUDA index for the PyTorch wheels. Resolve LeRobot's other
# dependencies from PyPI, which carries newer versions of packages like requests.
uv pip install --python .venv/bin/python \
    --index https://download.pytorch.org/whl/cu128 \
    'torch==2.9.0+cu128' 'torchvision==0.24.0+cu128' 'torchcodec==0.8.0+cu128'
uv pip install --python .venv/bin/python \
    'lerobot[training,pi,peft]==0.7.0' 'tensorboard==2.21.0'
.venv/bin/python -c 'import torch; from lerobot.policies.pi05.modeling_pi05 import PI05Policy; print(torch.__version__, "CUDA available:", torch.cuda.is_available())'
