#!/bin/bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
"$GROOT_G2_PYTHON" "$GROOT_G2_ROOT/prepare.py"
exec "$GROOT_G2_PYTHON" "$GROOT_G2_ROOT/validate_data.py"
