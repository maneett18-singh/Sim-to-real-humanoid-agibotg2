#!/bin/bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
exec "$IDP3_PYTHON" -m tensorboard.main --logdir "$IDP3_ROOT/outputs" --host 127.0.0.1 --port 6009
