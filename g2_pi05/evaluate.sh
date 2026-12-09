#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python="${PI05_PYTHON:-$PWD/.venv/bin/python}"
if [[ ! -x "$python" ]]; then
    printf 'Run bash setup_pi05.sh first.\n' >&2
    exit 1
fi
exec "$python" evaluate_pi05.py "$@"
