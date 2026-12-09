#!/usr/bin/env bash
set -euo pipefail

project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
scene="$(realpath -- "${1:-"$project/warehouse_scene.usda"}")"
output="$(realpath -m -- "${2:-"$project/cumotion_samples/$(date +%Y%m%d_%H%M%S)"}")"
image="${ISAAC_IMAGE:-geniesim-autocollect-isaac6:accessible}"
lerobot_python="${LEROBOT_PYTHON:-"$project/../g2_act_training/.venv/bin/python"}"

mkdir -p -- "$(dirname -- "$output")"
mkdir -- "$output"

run_isaac() {
    local workspace="$(dirname -- "$project")"
    local options=(
        --rm --gpus all --network none --shm-size 2g
        --user "$(id -u):$(id -g)" -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e HOME=/tmp
        -v "$workspace:$workspace:ro" -v "$output:$output:rw"
        --entrypoint /isaac-sim/python.sh
    )
    docker run "${options[@]}" "$image" "$@"
}

printf 'Collecting the cuMotion lift. Log %s\n' "$output/collection.log"
run_isaac "$project/record_lift.py" --scene "$scene" --output "$output" > "$output/collection.log" 2>&1
test -s "$output/motion.npz"
printf 'Rendering the recorded states. Log %s\n' "$output/render.log"
run_isaac "$project/render_lift.py" --scene "$scene" --episode "$output" > "$output/render.log" 2>&1
test -s "$output/render_complete"
"$lerobot_python" "$project/export_lerobot.py" --episode "$output" --output "$output/lerobot"
