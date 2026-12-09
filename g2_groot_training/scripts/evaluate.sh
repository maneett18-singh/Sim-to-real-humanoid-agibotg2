#!/bin/bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
exec "$GROOT_G2_PYTHON" "$GROOT_G2_ROOT/evaluate.py" "$@"
