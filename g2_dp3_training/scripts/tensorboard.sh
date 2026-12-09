#!/bin/bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
exec "$DP3_ROOT/.venv/bin/tensorboard" --logdir "$DP3_ROOT/outputs" --host 127.0.0.1 --port 6007 "$@"
