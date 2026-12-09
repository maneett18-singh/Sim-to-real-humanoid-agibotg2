#!/bin/bash
set -euo pipefail
GENERATOR_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$GENERATOR_ROOT${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
exec "$GENERATOR_ROOT/../g2_dp3_training/.venv/bin/python" "$GENERATOR_ROOT/batch.py" "$@"
