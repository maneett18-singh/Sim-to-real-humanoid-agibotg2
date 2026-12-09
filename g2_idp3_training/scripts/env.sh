#!/bin/bash
IDP3_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
# Reuse the tested CUDA 12.8 environment without changing any installed packages.
IDP3_PYTHON="$IDP3_ROOT/../g2_dp3_training/.venv/bin/python"
export PYTHONPATH="$IDP3_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
