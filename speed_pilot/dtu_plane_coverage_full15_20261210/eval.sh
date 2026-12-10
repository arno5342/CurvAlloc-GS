#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
gpu=${1:?GPU index required}; scan=${2:?DTU scan number required}
: "${DTU_DATA_ROOT:?Set DTU_DATA_ROOT}"; : "${DTU_GT_ROOT:?Set DTU_GT_ROOT containing ObsMask and Points/stl}"
python="${PYTHON:-python}"; seed=${DTU_PLANE_SEED:-0}
model="${DTU_OUTPUT_ROOT:-outputs/plane_coverage}/scan${scan}_coverage_photo_strong_s${seed}"
folder="$model/mesh_40000"; mkdir -p "$folder"
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTHONPATH="$root/speed_pilot/dtu_region_budget/rasterizer:$root${PYTHONPATH:+:$PYTHONPATH}"
/usr/bin/time -f 'mesh_wall_seconds=%e' "$python" mesh_dtu.py -m "$model" --iteration 40000 \
 -o "$folder/fuse_post.ply" --depth_ratio 1 --voxel_size .004 --sdf_trunc .016 --depth_trunc 3 --num_cluster 1 --overwrite
# Score the raw mesh, NOT fuse_post.ply (the largest connected component).
/usr/bin/time -f 'score_wall_seconds=%e' "$python" -m utils.dtu_mesh_eval_extended \
 -d "$scan" --mesh "$folder/fuse.ply" --data-root "$DTU_DATA_ROOT" --gt "$DTU_GT_ROOT" \
 --output "$folder/raw" --seed 0
