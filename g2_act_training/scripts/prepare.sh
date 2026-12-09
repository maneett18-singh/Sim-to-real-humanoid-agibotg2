#!/bin/bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
exec "$ACT_ROOT/.venv/bin/python" -u "$ACT_ROOT/prepare_dataset.py" "$@"
