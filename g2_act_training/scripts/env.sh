#!/bin/bash
# Source this file from project scripts. All caches remain in this project.
ACT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export HF_HOME="$ACT_ROOT/.cache/huggingface"
export TORCH_HOME="$ACT_ROOT/.cache/torch"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
# Existing private Ubuntu FFmpeg runtime; no system package modifications.
ACT_FFMPEG_LIB=${FFMPEG_LIB_DIR:-"$ACT_ROOT/../genie_sim/.runtime/g2_lerobot_ffmpeg/usr/lib/x86_64-linux-gnu"}
if [[ -d "$ACT_FFMPEG_LIB" ]]; then
    export LD_LIBRARY_PATH="$ACT_FFMPEG_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export PYTHONPATH="$ACT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
