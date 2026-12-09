#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

run_name=g2_pi05_lora_v1
config=train_pi05.json
resume=false
while (( $# )); do
    case "$1" in
        --run-name) run_name="$2"; shift ;;
        --config) config="$2"; shift ;;
        --resume) resume=true ;;
        --) shift; break ;;
        *) printf 'Unknown argument %s\n' "$1" >&2; exit 2 ;;
    esac
    shift
done
[[ "$run_name" =~ ^[[:alnum:]_][[:alnum:]_.-]*$ ]] || exit 2
python="${PI05_PYTHON:-$PWD/.venv/bin/python}"
if [[ ! -x "$python" ]]; then
    printf 'Run bash setup_pi05.sh first.\n' >&2
    exit 1
fi

output="$PWD/outputs/train/$run_name"
if "$resume"; then
    config="$output/checkpoints/last/pretrained_model/train_config.json"
    extra=(--resume=true)
else
    extra=()
    if [[ -e "$output" ]]; then
        printf 'Run exists. Use --resume or choose a new --run-name.\n' >&2
        exit 1
    fi
fi

# Generation publishes the dataset and its validation marker together.
"$python" - "$config" <<'PY'
import json
import sys
from pathlib import Path

config = json.loads(Path(sys.argv[1]).read_text())
dataset = Path(config["dataset"]["root"])
audit = dataset / "sample_validation.json"
if not audit.is_file():
    raise SystemExit(f"Dataset export is pending or unverified: {audit}")
if json.loads(audit.read_text())["episodes"] < 1:
    raise SystemExit("The validated LeRobot dataset is empty.")

import torch

if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot see the NVIDIA GPU in the pi05 environment.")
PY

export G2_PI05_TENSORBOARD="$PWD/outputs/tensorboard/$run_name"
mkdir -p outputs/logs
PYTHONUNBUFFERED=1 "$python" train_pi05.py \
    --config_path="$config" --output_dir="$output" --job_name="$run_name" \
    "${extra[@]}" "$@" 2>&1 | tee -a "outputs/logs/$run_name.log"
