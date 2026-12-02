#!/usr/bin/env bash
# Train plainoctree2dgs with plane position and orientation constraints.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$project_dir"

# Edit this array to change the scenes used when no -d/--data is supplied.
default_scenes=("db/drjohnson" "db/bedroom" "db/playroom")
scenes=()
experiment="plane_orientation"
gpu="${GPU:--1}"
iterations=40000
resolution=-1
lambda_plane=0.01
lambda_plane_normal=0.001
plane_loss_interval=1
plane_distance_interval=""
plane_normal_interval=""
source_path=""
output_path=""
dry_run=false
python_bin="${PYTHON_BIN:-/mnt/nvme1n1/zhutianchi/miniconda/envs/octree-gs/bin/python}"
dataset_root="${DATASET_ROOT:-/mnt/nvme1n1/zhutianchi/AD/dataset}"
port="${PORT:-$((10000 + RANDOM % 20000))}"
extra_args=()

usage() {
    cat <<'HELP'
Usage: bash train_plain.sh [options] [-- extra train.py options]
  -d, --data SCENE          Repeat to train multiple scenes sequentially
                           Default: scenes listed in the default_scenes array
  -s, --source PATH         Override dataset directory (single scene only)
  -l, --logdir NAME         Default: plane_orientation
  -m, --output PATH         New output directory (single scene only; must not exist)
      --gpu INDEX          GPU index; -1 = automatic/default environment
      --iterations N       Default: 40000
  -r, --resolution N        Default: -1
      --lambda_plane VALUE Default: 0.01; center-to-plane weight
      --lambda_plane_normal VALUE Default: 0.001; orientation weight
                           Set both weights to 0 to disable plane regularization
      --plane_loss_interval N      Shared loss interval (default 1)
      --plane_distance_interval N  Override the center-distance interval
      --plane_normal_interval N    Override the orientation interval
      --dry-run            Print command without starting training
  -h, --help               Show this help

Examples:
  bash train_plain.sh --dry-run
  bash train_plain.sh --gpu 2
  bash train_plain.sh -d db/drjohnson -d db/playroom --gpu 2
  bash train_plain.sh -d db/playroom --gpu 3 --lambda_plane 0.005
  bash train_plain.sh --gpu 2 --plane_distance_interval 2 --plane_normal_interval 5

Environment: PYTHON_BIN, DATASET_ROOT, GPU, PORT.
This starts a new training run; it does not fine-tune the old baseline PLY.
All scenes use the same options and GPU, with separate outputs and logs.
The batch stops if a training command fails; completed scenes are retained.
HELP
}

while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --dry-run) dry_run=true; shift ;;
        --) shift; extra_args=("$@"); break ;;
        -d|--data|-s|--source|-l|--logdir|-m|--output|--gpu|--iterations|-r|--resolution|--lambda_plane|--lambda_plane_normal|--plane_loss_interval|--plane_distance_interval|--plane_normal_interval)
            if (($# < 2)); then printf 'Missing value for %s\n' "$1" >&2; exit 2; fi
            case "$1" in
                -d|--data) scenes+=("$2") ;;
                -s|--source) source_path="$2" ;;
                -l|--logdir) experiment="$2" ;;
                -m|--output) output_path="$2" ;;
                --gpu) gpu="$2" ;;
                --iterations) iterations="$2" ;;
                -r|--resolution) resolution="$2" ;;
                --plane_loss_interval|--plane_distance_interval|--plane_normal_interval)
                    [[ "$2" =~ ^[1-9][0-9]*$ ]] || { printf '%s requires a positive integer\n' "$1" >&2; exit 2; }
                    case "$1" in
                        --plane_loss_interval) plane_loss_interval="$2" ;;
                        --plane_distance_interval) plane_distance_interval="$2" ;;
                        --plane_normal_interval) plane_normal_interval="$2" ;;
                    esac ;;
                --lambda_plane) lambda_plane="$2" ;;
                --lambda_plane_normal) lambda_plane_normal="$2" ;;
            esac
            shift 2 ;;
        *) printf 'Unknown option: %s (use --help or -- for train.py options)\n' "$1" >&2; exit 2 ;;
    esac
done

[[ "$gpu" =~ ^(-1|[0-9]+)$ ]] || { printf 'Invalid GPU index: %s\n' "$gpu" >&2; exit 2; }
[[ "$iterations" =~ ^[1-9][0-9]*$ ]] || { printf 'iterations must be a positive integer\n' >&2; exit 2; }
if ((${#scenes[@]} == 0)); then scenes=("${default_scenes[@]}"); fi
((${#scenes[@]} > 0)) || { printf 'No scenes configured\n' >&2; exit 2; }
if ((${#scenes[@]} > 1)) && [[ -n "$source_path" || -n "$output_path" ]]; then
    printf '%s\n' '--source and --output support one scene only; use DATASET_ROOT and --logdir for multiple scenes.' >&2
    exit 2
fi
# Keep all runs in this batch identifiable while preserving per-scene folders.
run_id="$(date +%Y-%m-%d_%H-%M-%S)_$$"
source_paths=()
output_paths=()
declare -A seen_scenes=()
for scene in "${scenes[@]}"; do
    case "$scene" in
        ''|/*|..|../*|*/../*|*/..) printf 'Invalid relative scene name: %s\n' "$scene" >&2; exit 2 ;;
    esac
    [[ -z "${seen_scenes[$scene]+present}" ]] || { printf 'Duplicate scene: %s\n' "$scene" >&2; exit 2; }
    seen_scenes[$scene]=1
    source_paths+=("${source_path:-$dataset_root/$scene}")
    output_paths+=("${output_path:-$project_dir/outputs/surfel/$scene/$experiment}")
done
if [[ "$gpu" != -1 ]]; then export CUDA_VISIBLE_DEVICES="$gpu"; fi

if ! "$dry_run"; then
    command -v "$python_bin" >/dev/null || { printf 'Python not found: %s\n' "$python_bin" >&2; exit 1; }
    # Check the entire batch before starting the first expensive training run.
    for index in "${!scenes[@]}"; do
        [[ -d "${source_paths[$index]}" ]] || { printf 'Dataset directory not found: %s\n' "${source_paths[$index]}" >&2; exit 1; }
        [[ ! -e "${output_paths[$index]}" && ! -L "${output_paths[$index]}" ]] || { printf 'Output already exists: %s\n' "${output_paths[$index]}" >&2; exit 1; }
    done
fi

for index in "${!scenes[@]}"; do
scene="${scenes[$index]}"
source_path="${source_paths[$index]}"
output_path="${output_paths[$index]}"
command=("$python_bin" -u train.py --eval -s "$source_path" -m "$output_path"
    --gpu -1 --iterations "$iterations" --port "$port" -r "$resolution"
    --ratio 1 --appearance_dim 0 --fork 2 --base_layer 10
    --visible_threshold -1 --dist2level round --update_ratio 0.2
    --progressive --levels -1 --init_level -1 --dist_ratio 0.999
    --extra_ratio 0.25 --extra_up 0.01
    --lambda_plane "$lambda_plane" --lambda_plane_normal "$lambda_plane_normal" --plane_loss_start 1
    --plane_loss_interval "$plane_loss_interval" --plane_refresh_interval 200
    --plane_loss_window 15 --plane_sample_stride 16
    --plane_max_patches 512 --plane_cache_views 4)
if [[ -n "$plane_distance_interval" ]]; then command+=(--plane_distance_interval "$plane_distance_interval"); fi
if [[ -n "$plane_normal_interval" ]]; then command+=(--plane_normal_interval "$plane_normal_interval"); fi
command+=("${extra_args[@]}")

printf '\nScene [%d/%d]: %s\n' "$((index + 1))" "${#scenes[@]}" "$scene"
printf 'Source: %s\nOutput: %s\nCUDA_VISIBLE_DEVICES: %s\nCommand: ' \
    "$source_path" "$output_path" "${CUDA_VISIBLE_DEVICES:-automatic}"
printf '%q ' "${command[@]}"
printf '\n'
if "$dry_run"; then continue; fi

mkdir -p -- "$(dirname -- "$output_path")"
mkdir -- "$output_path"
printf '%q ' "${command[@]}" > "$output_path/launch_command.txt"
printf '\nCUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES:-automatic}" >> "$output_path/launch_command.txt"
"${command[@]}" 2>&1 | tee "$output_path/train.log"
printf 'Completed scene: %s\n' "$scene"
done
