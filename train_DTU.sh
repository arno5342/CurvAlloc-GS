#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

usage() {
    cat <<'HELP'
Usage: bash train_DTU.sh --gpu N [-d scan24 ...] [options]
       bash train_DTU.sh GPU SCAN RUN [train|eval|both] [options]
  -d, --data SCAN            Repeat to select scans (default: all 15 DTU scans)
  -r, --resolution N         Image resolution (default: -1)
      --iterations N           Training and export iteration (default: 40000)
      --plane_loss_interval N  Shared plane and MLS interval (default: 5)
  -l, --logdir NAME          Experiment under DTU_OUTPUT_ROOT (default: no subfolder)
      --lambda_dist W          2DGS distortion weight (default: 1000)
      --lambda_normal W        2DGS normal consistency weight (default: 0.05)
      --depth_ratio R          0 expected depth, 1 median depth (default: 1)
      --run 1|2              Camera sampling run (default: 1)
      --mode train|eval|both Named options default to train, positional calls to both
      --dry-run              Preview commands without writing output
Environment: PYTHON, DTU_DATA_ROOT, DTU_GT_ROOT, DTU_OUTPUT_ROOT
HELP
}
fail() { echo "$*" >&2; exit 2; }
default_scans=(24 37 40 55 63 65 69 83 97 105 106 110 114 118 122)
scans=()
gpu=""
run=1
mode=train
resolution=-1
interval=5
iterations=40000
geometry_args=()
experiment=""
dry_run=false

if [[ ${1:-} =~ ^[0-9]+$ ]]; then
    (($# >= 3)) || fail "Expected GPU SCAN RUN [mode]"
    gpu=$1
    scans+=("$2")
    run=$3
    mode=both
    shift 3
    if (($#)) && [[ $1 != -* ]]; then mode=$1; shift; fi
fi
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --dry-run) dry_run=true; shift; continue ;;
    esac
    (($# >= 2)) || fail "Missing value for $1"
    case "$1" in
        --gpu) gpu=$2 ;;
        --iterations) iterations=$2 ;;
        -d|--data) scan=${2#DTU/}; scans+=("${scan#scan}") ;;
        -r|--resolution) resolution=$2 ;;
        --plane_loss_interval) interval=$2 ;;
        --lambda_dist|--lambda_normal|--depth_ratio) geometry_args+=("$1" "$2") ;;
        -l|--logdir)
            [[ -n $2 && $2 != /* && /$2/ != */../* ]] || fail "Expected a relative experiment name"
            experiment=$2 ;;
        --run) run=$2 ;;
        --mode) mode=$2 ;;
        *) fail "Unknown option: $1" ;;
    esac
    shift 2
done
[[ $gpu =~ ^(0|[1-9][0-9]*)$ ]] || fail "Specify a nonnegative --gpu index"
[[ $run =~ ^[12]$ ]] || fail "Run must be 1 or 2"
[[ $mode =~ ^(train|eval|both)$ ]] || fail "Mode must be train, eval or both"
[[ $resolution =~ ^(-1|[1-9][0-9]*)$ ]] || fail "Resolution must be -1 or positive"
[[ $iterations =~ ^[1-9][0-9]*$ ]] || fail "Iterations must be positive"
[[ $interval =~ ^[1-9][0-9]*$ ]] || fail "Plane loss interval must be positive"
(("${#scans[@]}")) || scans=("${default_scans[@]}")

DTU_DATA_ROOT=${DTU_DATA_ROOT:-/mnt/nvme1n1/zhutianchi/AD/dataset/DTU}
DTU_GT_ROOT=${DTU_GT_ROOT:-$DTU_DATA_ROOT}
python=${PYTHON:-/mnt/nvme1n1/zhutianchi/.venvs/plainoctree2dgs-mesh/bin/python}
if [[ -z ${PYTHON:-} && ! -x $python ]]; then python=python; fi
root="${DTU_OUTPUT_ROOT:-outputs/patch_rl}"
if [[ -n $experiment ]]; then root="$root/$experiment"; fi
declare -A seen=()
for scan in "${scans[@]}"; do
    [[ " ${default_scans[*]} " == *" $scan "* && $scan =~ ^[0-9]+$ ]] || fail "Invalid DTU scan: $scan"
    [[ -z ${seen[$scan]+yes} ]] || fail "Duplicate scan: $scan"
    seen[$scan]=1
    model="$root/run$run/scan$scan"
    if ! "$dry_run"; then
        [[ -d "$DTU_DATA_ROOT/scan$scan" ]] || fail "Missing dataset: $DTU_DATA_ROOT/scan$scan"
        if [[ $mode == eval ]]; then
            [[ -s "$model/cfg_args" ]] || fail "Missing model: $model"
        else
            [[ ! -e $model && ! -L $model ]] || fail "Refusing to overwrite $model"
        fi
    fi
done
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4

for scan in "${scans[@]}"; do
    model="$root/run$run/scan$scan"
    echo "GPU $gpu | scan$scan | run$run | $mode | $model"
    if [[ $mode != eval ]]; then
        cmd=("$python" -u "$PWD/train.py" --eval -s "$DTU_DATA_ROOT/scan$scan" -m "$model" --gpu -1
            --run "$run" --iterations "$iterations" --test_iterations 99999 --save_iterations "$iterations"
            --port "$((53300+gpu*100+scan))" -r "$resolution" --ratio 1 --appearance_dim 0 --fork 2 --base_layer 10
            --visible_threshold -1 --dist2level round --update_ratio 0.2 --progressive --levels -1
            --init_level -1 --dist_ratio 0.999 --extra_ratio 0.25 --extra_up 0.01
            --plane_loss_interval "$interval" "${geometry_args[@]}")
        printf '%q ' "${cmd[@]}"; printf '\n'
        if ! "$dry_run"; then
            mkdir -p "$(dirname "$model")"
            mkdir "$model"
            printf '%q ' "${cmd[@]}" > "$model/launch_command.txt"
            printf '\nCUDA_VISIBLE_DEVICES=%s\n' "$gpu" >> "$model/launch_command.txt"
            "${cmd[@]}" 2>&1 | tee "$model/train.log"
        fi
    fi
    if [[ $mode != eval ]] && ! "$dry_run" && [[ ! -s "$model/complete_$iterations.pt" ]]; then
        fail "Missing checkpoint: $model/complete_$iterations.pt"
    fi
done

if [[ $mode != train ]]; then
    args=(--run "$run" --iterations "$iterations")
    if [[ -n $experiment ]]; then args+=(-l "$experiment"); fi
    for scan in "${scans[@]}"; do args+=(-d "$scan"); done
    if "$dry_run"; then
        printf 'bash mesh.sh --gpu %q ' "$gpu"; printf '%q ' "${args[@]}"; printf '\n'
        printf 'bash mesh_eval.sh '; printf '%q ' "${args[@]}"; printf '\n'
    else
        export MESH_PYTHON="${MESH_PYTHON:-$python}"
        bash mesh.sh --gpu "$gpu" "${args[@]}"
        bash mesh_eval.sh "${args[@]}" --data-root "$DTU_DATA_ROOT" --gt "$DTU_GT_ROOT"
    fi
fi
