#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${PROJECT_DIR}/../miniconda3/envs/CurvAlloc_GS/bin/python}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export TORCH_CUDA_ARCH_LIST="12.0"
export CC=/usr/bin/gcc-12
export CXX=/usr/bin/g++-12
export CUDAHOSTCXX=/usr/bin/g++-12
export MAX_JOBS=4
export PATH="${CUDA_HOME}/bin:${PATH}"
cap=false
hico=false
for arg in "$@"; do
    case "$arg" in
        --cap) cap=true ;;
        --hico) hico=true; cap=true ;;
        *) printf 'Unknown build option: %s\n' "$arg" >&2; exit 2 ;;
    esac
done
"$PYTHON_BIN" -m pip install tensorboard
"$PYTHON_BIN" -m pip install --no-build-isolation --no-deps \
    "$PROJECT_DIR/submodules/diff-gaussian-rasterization" \
    "$PROJECT_DIR/submodules/simple-knn"
if "$cap"; then
    "$PYTHON_BIN" -m pip install ninja rich jaxtyping
    "$PYTHON_BIN" -m pip install --no-build-isolation --no-deps "$PROJECT_DIR/submodules/gsplat-urbangs"
fi
if "$hico"; then
    "$PYTHON_BIN" -m pip install --no-build-isolation --no-deps "$PROJECT_DIR/submodules/hico-rasterization"
fi
"$PYTHON_BIN" -m pip check
