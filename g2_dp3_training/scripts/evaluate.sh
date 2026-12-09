#!/bin/bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
exec "$DP3_ROOT/.venv/bin/python" "$DP3_ROOT/evaluate.py" "$@"
