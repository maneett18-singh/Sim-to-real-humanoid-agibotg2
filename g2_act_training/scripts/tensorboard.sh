#!/bin/bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
readarray -t tb_settings < <("$ACT_ROOT/.venv/bin/python" -c \
  'from common import load_config,project_path; c=load_config(); print(project_path(c["training"]["output"])); print(c["tensorboard"]["host"]); print(c["tensorboard"]["port"])')
exec "$ACT_ROOT/.venv/bin/tensorboard" --logdir "${tb_settings[0]}" \
  --host "${tb_settings[1]}" --port "${tb_settings[2]}" "$@"
