#!/usr/bin/env bash
# Train the 15 DTU evaluation scans with the plainoctree2dgs trainer.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
default_scans=(24 37 40 55 63 65 69 83 97 105 106 110 114 118 122)
scans=()
options=()
while (($#)); do
    case "$1" in
        -h|--help)
            cat <<'HELP'
Usage: bash train_DTU.sh [-d scan24 ...] [train_plain.sh options] [-- train.py options]
Default: 15 DTU scans, half resolution (-r 2), 40000 steps per scan.
Repeat -d to select multiple scans. DATASET_ROOT is the directory containing DTU/.
Outputs: outputs/surfel/DTU/scan<ID>/<experiment>/.
Example: bash train_DTU.sh -d scan24 --gpu 2 --plane_distance_interval 2 --plane_normal_interval 5
HELP
            exit 0 ;;
        -d|--data)
            scan="${2:-}"
            scan="${scan#DTU/}"
            scan="${scan#scan}"
            [[ "$scan" =~ ^[1-9][0-9]*$ ]] || { echo "Expected a DTU scan, e.g. -d scan24" >&2; exit 2; }
            scans+=("$scan")
            shift 2 ;;
        --) options+=("$@"); break ;;
        *) options+=("$1"); shift ;;
    esac
done
if ((${#scans[@]} == 0)); then scans=("${default_scans[@]}"); fi
scene_args=()
for scan in "${scans[@]}"; do
    scene_args+=(-d "DTU/scan$scan")
done
exec bash "$project_dir/train_plain.sh" "${scene_args[@]}" "${options[@]}"
