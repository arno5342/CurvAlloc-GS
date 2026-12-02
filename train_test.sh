#!/usr/bin/env bash
# Train with independently configurable center-to-plane and orientation weights.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
center=0.01
normal=0.001
launch_args=()

usage() {
    cat <<'HELP'
Usage: ./train_test.sh [--lambda_plane W] [--lambda_plane_normal W] [options]
  --lambda_plane W          Center-to-plane weight (default 0.01)
  --lambda_plane_normal W   Orientation weight (default 0.001)
  -d, --data SCENE          Repeat to select scenes (default: train_plain.sh scene list)
  --gpu INDEX               Select a GPU
  --iterations N            Training iterations (default 40000)
  -r, --resolution N        Training resolution
  --dry-run                 Print commands and output paths
  -h, --help                Show this help

Each invocation creates a separate run named with both weights and a run ID.
Example: ./train_test.sh -d db/drjohnson --gpu 2 --lambda_plane 0.02 --lambda_plane_normal 0.003
HELP
}

while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --dry-run) launch_args+=("$1"); shift ;;
        --lambda_plane|--lambda_plane_normal|-d|--data|--gpu|--iterations|-r|--resolution)
            if (($# < 2)); then printf 'Missing value for %s\n' "$1" >&2; exit 2; fi
            case "$1" in
                --lambda_plane) center="$2" ;;
                --lambda_plane_normal) normal="$2" ;;
                *) launch_args+=("$1" "$2") ;;
            esac
            shift 2 ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
done

python3 - "$center" "$normal" <<'PY'
import math
import sys

for name, raw in zip(("--lambda_plane", "--lambda_plane_normal"), sys.argv[1:]):
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0:
        sys.exit(f"{name} requires a finite, nonnegative weight; got {raw!r}")
PY

run_id="$(date +%Y%m%d_%H%M%S)_$$"
exec bash "$project_dir/train_plain.sh" --logdir "center_${center}_normal_${normal}/$run_id" \
    --lambda_plane "$center" --lambda_plane_normal "$normal" "${launch_args[@]}"
