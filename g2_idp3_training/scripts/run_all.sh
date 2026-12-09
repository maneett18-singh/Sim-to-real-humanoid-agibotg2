#!/bin/bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
exec "$IDP3_PYTHON" "$IDP3_ROOT/pipeline.py" "$@"
