#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
python="${PYTHON:-python}"
cd "$root"
bash speedup/build.sh
"$python" -m pip install --no-build-isolation ./dependencies/simple-knn
cd speed_pilot/dtu_region_budget/rasterizer
"$python" setup.py build_ext --inplace
