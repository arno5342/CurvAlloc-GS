#!/usr/bin/env bash
# Evaluate plainoctree2dgs DTU meshes by default; pass --octree-gs for the timestamped 3D baseline.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export OPENBLAS_NUM_THREADS="${MESH_EVAL_THREADS:-4}"
export OMP_NUM_THREADS="${MESH_EVAL_THREADS:-4}"
exec "${MESH_PYTHON:-/mnt/nvme1n1/zhutianchi/.venvs/plainoctree2dgs-mesh/bin/python}" utils/dtu_mesh_eval.py "$@"
