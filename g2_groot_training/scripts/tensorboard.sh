#!/bin/bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
exec "$GROOT_G2_ROOT/../g2_dp3_training/.venv/bin/tensorboard" --logdir "$GROOT_G2_ROOT/outputs" --host 127.0.0.1 --port 6008
