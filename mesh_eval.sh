#!/usr/bin/env bash
# Score postprocessed Patch-RL meshes in millimetres.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export OPENBLAS_NUM_THREADS="${MESH_EVAL_THREADS:-4}"
export OMP_NUM_THREADS="${MESH_EVAL_THREADS:-4}"
mesh_python="${MESH_PYTHON:-${PYTHON:-/mnt/nvme1n1/zhutianchi/.venvs/plainoctree2dgs-mesh/bin/python}}"
if [[ -z ${MESH_PYTHON:-} && -z ${PYTHON:-} && ! -x $mesh_python ]]; then mesh_python=python; fi
exec "$mesh_python" utils/dtu_mesh_eval.py "$@"
