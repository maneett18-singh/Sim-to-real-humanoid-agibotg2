#!/bin/bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
upstream="$DP3_ROOT/vendor/3D-Diffusion-Policy"
revision=47385d9d6f5bde3f2ebdf2400ecb8261cc9e6b97
if [[ ! -d "$upstream/.git" ]]; then
    mkdir -p "$DP3_ROOT/vendor"
    git clone https://github.com/YanjieZe/3D-Diffusion-Policy.git "$upstream"
    git -C "$upstream" checkout "$revision"
    git -C "$upstream" apply "$DP3_ROOT/upstream_compatibility.patch"
fi
if [[ "$(git -C "$upstream" rev-parse HEAD)" != "$revision" ]]; then
    echo "Unexpected DP3 revision; use the pinned revision documented in upstream.json" >&2
    exit 1
fi
if [[ ! -x "$DP3_ROOT/.venv/bin/python" ]]; then
    uv venv --python 3.12 "$DP3_ROOT/.venv"
fi
requirements="$DP3_ROOT/requirements.txt"
if [[ -f "$DP3_ROOT/requirements.lock.txt" ]]; then requirements="$DP3_ROOT/requirements.lock.txt"; fi
uv pip install --python "$DP3_ROOT/.venv/bin/python" -r "$requirements" \
    --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
"$DP3_ROOT/.venv/bin/python" -c 'import torch; print(torch.__version__,torch.cuda.get_device_name(0))'
