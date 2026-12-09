#!/bin/bash
# Detached training that survives closing SSH. Foreground alternative: train.sh.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
run_name=${1:-act_g2_54}
if [[ ! "$run_name" =~ ^[a-zA-Z0-9_.-]+$ ]]; then
    echo "Run name must contain only letters, digits, dots, underscores, or hyphens." >&2
    exit 1
fi
mkdir -p "$ACT_ROOT/logs"
log_file="$ACT_ROOT/logs/$run_name.log"
if [[ -e "$log_file" ]]; then
    echo "Log already exists; choose a new run name: $log_file" >&2
    exit 1
fi
nohup setsid bash "$ACT_ROOT/scripts/train.sh" --run-name "$run_name" > "$log_file" 2>&1 < /dev/null &
train_pid=$!
echo "$train_pid" > "$ACT_ROOT/logs/$run_name.pid"
echo "Training PID: $train_pid"
echo "Log: $log_file"
