#!/usr/bin/env bash
set -euo pipefail

project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
count=200
seed=2000
output="$project/datasets/g2_pi05_200"
config="$project/domain_randomization/config.toml"
scene="$project/warehouse_scene.usda"
frames_dir=""
export_options=()
while (( $# )); do
    case "$1" in
        --num-demos) count="$2" ;;
        --seed) seed="$2" ;;
        --output) output="$2" ;;
        --config) config="$2" ;;
        --scene) scene="$2" ;;
        --frames-dir) frames_dir="$(realpath -m -- "$2")" ;;
        --offline-encode) export_options+=(--offline-encode); shift; continue ;;
        *) printf 'Unknown argument %s\n' "$1" >&2; exit 2 ;;
    esac
    shift 2
done
[[ "$count" =~ ^[1-9][0-9]*$ && "$seed" =~ ^(0|[1-9][0-9]*)$ ]] || exit 2
output="$(realpath -m -- "$output")"
scene="$(realpath -e -- "$scene")"
mkdir -p -- "$output/attempts"
exec 9>"$output/.run.lock"
flock -n 9 || { printf 'Generation is already running in %s\n' "$output" >&2; exit 1; }
request="$count episodes starting at seed $seed"
if [[ -f "$output/request.txt" ]]; then
    [[ "$(<"$output/request.txt")" == "$request" ]] || {
        printf 'Use a new output directory to change the episode count or seed.\n' >&2
        exit 1
    }
else
    cp -- "$config" "$output/config.toml"
    printf '%s\n' "$request" > "$output/request.txt"
fi
for setting in scene frames_dir; do
    settings_path="$output/$setting.txt"
    if [[ -f "$settings_path" && "$(<"$settings_path")" != "${!setting}" ]]; then
        printf 'Use the original %s to resume this dataset. See %s.\n' "$setting" "$settings_path" >&2
        exit 1
    fi
    printf '%s\n' "${!setting}" > "$settings_path"
done

if [[ -f "$output/lerobot/sample_validation.json" ]]; then
    printf 'Dataset already verified at %s/lerobot\n' "$output"
    exit 0
fi

image="${ISAAC_IMAGE:-geniesim-autocollect-isaac6:accessible}"
lerobot_python="${LEROBOT_PYTHON:-"$project/../g2_act_training/.venv/bin/python"}"
workspace="$(dirname -- "$project")"
rendered_root="$output/attempts"
scratch_mount=()
if [[ -n "$frames_dir" ]]; then
    mkdir -p -- "$frames_dir"
    rendered_root="$frames_dir"
    scratch_mount=(-v "$frames_dir:$frames_dir:rw")
    export_options+=(--frames-dir "$frames_dir")
fi
run_isaac() {
    local stage="$1" group="$2"
    printf '%s %s (log %s/%s.log)\n' "$(date -Is)" "$stage" "$output" "$stage"
    docker run --rm --gpus all --network none --shm-size 2g \
        --user "$(id -u):$(id -g)" -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e HOME=/tmp \
        -v "$workspace:$workspace:ro" -v "$output:$output:rw" "${scratch_mount[@]}" \
        --entrypoint /isaac-sim/python.sh "$image" "$project/generate_dataset.py" "$stage" \
        --output "$output" --count "$count" --seed "$seed" --group-size "$group" \
        --scene "$scene" --frames-dir "$rendered_root" \
        >> "$output/$stage.log" 2>&1
}

shopt -s nullglob
while true; do
    results=("$output"/attempts/seed_*/result.json)
    rendered=("$rendered_root"/seed_*/render_complete)
    if (( ${#rendered[@]} < ${#results[@]} )); then
        run_isaac render 0
        rendered=("$rendered_root"/seed_*/render_complete)
    fi
    printf '%s/%s episodes simulated and rendered\n' "${#rendered[@]}" "$count"
    if (( ${#rendered[@]} == count )); then
        break
    fi
    group=20
    if (( ${#rendered[@]} == 0 )); then
        group=2
    fi
    run_isaac collect "$group"
done

episodes=()
for result in "${results[@]}"; do
    episodes+=(--episode "${result%/*}")
done
staging="$(mktemp -d "$output/.export.XXXXXX")"
printf 'Exporting all %s episodes (log %s/export.log)\n' "$count" "$output"
"$lerobot_python" "$project/export_lerobot.py" "${episodes[@]}" \
    --repo-id local/g2_pi05_warehouse --output "$staging/lerobot" "${export_options[@]}" >> "$output/export.log" 2>&1
mv -T -- "$staging/lerobot" "$output/lerobot"
printf 'Verified dataset saved to %s/lerobot\n' "$output"
