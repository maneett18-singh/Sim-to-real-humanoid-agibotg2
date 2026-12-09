#!/usr/bin/env bash
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$project"
exec ../g2_dp3_training/.venv/bin/python -u launch.py "$@"
