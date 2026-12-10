#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
gpu=${1:?GPU index required}; scan=${2:?DTU scan number required}
: "${DTU_DATA_ROOT:?Set DTU_DATA_ROOT to the directory containing scan24, scan37, ...}"
python="${PYTHON:-python}"; seed=${DTU_PLANE_SEED:-0}
out="${DTU_OUTPUT_ROOT:-outputs/plane_coverage}/scan${scan}_coverage_photo_strong_s${seed}"
mkdir -p "$out"
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$root/speed_pilot/dtu_sync_ab:$root${PYTHONPATH:+:$PYTHONPATH}"
export DTU_SYNC_MODE=indices DTU_ALPHA_FORWARD=1 DTU_ALPHA_BACKWARD=1 DTU_PARTIAL_GRAD=4
export DTU_RADIUS_OPACITY_BACKWARD=0 DTU_COLOR_ONLY_BACKWARD=0 DTU_FORWARD_PROFILE_EVERY=0 DTU_SYNC_TRACE=0
export DTU_FINITE_DIAG=1 DTU_USE_WARP_GRAD=1 DTU_PAIRED_MODE=prefix DTU_PAIRED_SEED="$seed"
export DTU_SIX_ENTRY=train_partial_grad_indices.py DTU_RUN_SEED="$seed" DTU_SSIM_SEEDED_ENTRY=1
export DTU_PLANE_METHOD=coverage_photo_strong DTU_FULL_FINISH=40000
unset DTU_FULL_SMOKE DTU_FULL_TAG DTU_CONVERGENCE_THRESHOLD DTU_ACTIVE_TILE_RECT
/usr/bin/time -f 'process_wall_seconds=%e' "$python" -u speed_pilot/dtu_plane_coverage_full15_20261210/train.py \
 --eval -s "$DTU_DATA_ROOT/scan$scan" -m "$out" --gpu -1 \
 --iterations 40000 --test_iterations 99999 --save_iterations 25000 40000 \
 --port "$((40300+scan))" -r -1 --ratio 1 --appearance_dim 0 --fork 2 --base_layer 10 \
 --visible_threshold -1 --dist2level round --update_ratio 0.2 --progressive --levels -1 \
 --init_level -1 --dist_ratio 0.999 --extra_ratio 0.25 --extra_up 0.01 2>&1 | tee "$out/train.log"
"$python" verify_checkpoint.py "$out/point_cloud/iteration_40000"
