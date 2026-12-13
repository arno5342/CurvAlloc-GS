#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
python="${PYTHON:-python}"
bash speedup/build.sh
"$python" -m pip install --no-build-isolation ./dependencies/simple-knn
cd speed_pilot/patch_rl/rasterizer_log
"$python" setup.py build_ext --inplace
