#!/bin/bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
# Reuse the cached pinned N1.7 environment and checkpoint; no dependency upgrades.
"$GROOT_G2_PYTHON" "$GROOT_G2_ROOT/prepare.py"
"$GROOT_G2_PYTHON" "$GROOT_G2_ROOT/validate_data.py"
exec "$GROOT_G2_PYTHON" "$GROOT_G2_ROOT/finetune.py" --dry-run
