#!/bin/bash
GROOT_G2_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$GROOT_G2_ROOT:$GROOT_G2_ROOT/../groot_g2_eval/external/Isaac-GR00T${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
GROOT_G2_PYTHON="$GROOT_G2_ROOT/../groot_g2_eval/external/Isaac-GR00T/.venv/bin/python"
# Existing private FFmpeg libraries used by the G2 dataset tools.
GROOT_G2_FFMPEG="$GROOT_G2_ROOT/../genie_sim/.runtime/g2_lerobot_ffmpeg/usr/lib/x86_64-linux-gnu"
export LD_LIBRARY_PATH="$GROOT_G2_FFMPEG${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NO_ALBUMENTATIONS_UPDATE=1
