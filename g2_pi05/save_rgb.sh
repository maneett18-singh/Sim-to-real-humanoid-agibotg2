#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
container="${ISAAC_SIM_CONTAINER:-ism-isaac-sim-1}"
capture_args=()
if [[ "${1:-}" == --variant ]]; then
    if [[ $# -ne 2 ]]; then
        printf 'Usage: %s --variant PREVIEW_DIR\n' "$0" >&2
        exit 2
    fi
    variant_dir="$(cd -- "$2" && pwd)"
    test -r "$variant_dir/warehouse_variant.usda"
    test -r "$variant_dir/randomization.json"
    output_dir="$variant_dir/rgb"
    capture_args=(--scene "$variant_dir/warehouse_variant.usda" --randomization "$variant_dir/randomization.json")
else
    output_dir="${1:-"$project_dir/rgb_snapshots/$(date +%Y%m%d_%H%M%S)"}"
fi

# Unpack on Ubuntu, then publish the whole set at once. An empty directory
# from an interrupted capture can be reused. A completed set is preserved.
if [[ -e "$output_dir" ]] && { [[ ! -d "$output_dir" ]] || [[ -n "$(ls -A -- "$output_dir")" ]]; }; then
    printf 'Output already contains files: %s\n' "$output_dir" >&2
    exit 1
fi
mkdir -p -- "$(dirname -- "$output_dir")"
staging="$(mktemp -d -- "$(dirname -- "$output_dir")/.capture.XXXXXXXX")"
trap 'rm -r -- "$staging"' EXIT
mkdir -- "$staging/rgb"
docker exec "$container" bash -c '
    set -e
    scratch=$(mktemp -d)
    trap '\''rm -r -- "$scratch"'\'' EXIT
    project_dir=$1
    shift
    if ! /isaac-sim/python.sh "$project_dir/save_rgb.py" --output "$scratch" "$@" >"$scratch/render.log" 2>&1 ||
        ! test -s "$scratch/kHeadColor.png" ||
        ! test -s "$scratch/kHandLeftColor.png" ||
        ! test -s "$scratch/kHandRightColor.png"; then
        tail -n 40 "$scratch/render.log" >&2
        exit 1
    fi
    tar -C "$scratch" -cf - kHeadColor.png kHandLeftColor.png kHandRightColor.png
' bash "$project_dir" "${capture_args[@]}" > "$staging/rgb.tar"
tar -xf "$staging/rgb.tar" -C "$staging/rgb"
mv -T -- "$staging/rgb" "$output_dir"
printf 'Saved three RGB PNGs in %s\n' "$output_dir"
