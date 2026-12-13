#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu=${1:?GPU index required}
scan=${2:?DTU scene number required}
run=${3:?Run number required}
mode=${4:-both}
[[ "$gpu" =~ ^[0-9]+$ && "$run" =~ ^[12]$ && "$mode" =~ ^(train|eval|both)$ ]] || exit 2
[[ "$scan" =~ ^(24|37|40|55|63|65|69|83|97|105|106|110|114|118|122)$ ]] || exit 2
: "${DTU_DATA_ROOT:?Set DTU_DATA_ROOT}"
if [[ "$mode" != train ]]; then
  : "${DTU_GT_ROOT:?Set DTU_GT_ROOT}"
fi
python="${PYTHON:-python}"
d="$PWD/speed_pilot/patch_rl"
model="${DTU_OUTPUT_ROOT:-outputs/patch_rl}/run$run/scan$scan"
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$d/rasterizer_log:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export RL_RUN="$run" RL_SCAN="$scan" LATE_ARM=BASE PHOTO_ARM=fixed
export DTU_SYNC_MODE=indices DTU_ALPHA_FORWARD=1 DTU_ALPHA_BACKWARD=1 DTU_PARTIAL_GRAD=4
export DTU_RADIUS_OPACITY_BACKWARD=0 DTU_COLOR_ONLY_BACKWARD=0 DTU_FORWARD_PROFILE_EVERY=0 DTU_SYNC_TRACE=0
export DTU_FINITE_DIAG=1 DTU_USE_WARP_GRAD=1 DTU_RGB_BACKWARD=1
unset DTU_CONVERGENCE_THRESHOLD DTU_ACTIVE_TILE_RECT HISTORY_CHECKPOINT
if [[ "$mode" != eval ]]; then
  mkdir -p "$(dirname "$model")"
  mkdir "$model" || { echo "Refusing to overwrite $model" >&2; exit 1; }
  "$python" -u "$d/train.py" --eval -s "$DTU_DATA_ROOT/scan$scan" -m "$model" --gpu -1 \
    --iterations 40000 --test_iterations 99999 --save_iterations 40000 \
    --port "$((53300+gpu*100+scan))" -r -1 --ratio 1 --appearance_dim 0 --fork 2 --base_layer 10 \
    --visible_threshold -1 --dist2level round --update_ratio 0.2 --progressive --levels -1 \
    --init_level -1 --dist_ratio 0.999 --extra_ratio 0.25 --extra_up 0.01 2>&1 | tee "$model/train.log"
fi
test -s "$model/complete_40000.pt"
if [[ "$mode" != train ]]; then
  dir="$model/mesh_40000"
  mkdir -p "$dir"
  "$python" -u "$d/evaluate_mesh.py" -m "$model" --iteration 40000 -o "$dir/fuse_post.ply" \
    --depth_ratio 1 --voxel_size .004 --sdf_trunc .016 --depth_trunc 3 --num_cluster 1 --overwrite
  CUDA_VISIBLE_DEVICES="" "$python" -m utils.dtu_mesh_eval_extended -d "$scan" \
    --mesh "$dir/fuse.ply" --data-root "$DTU_DATA_ROOT" --gt "$DTU_GT_ROOT" --output "$dir/raw" --seed 0
fi
