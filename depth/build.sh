#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python="${PYTHON:-python}"
if [[ -z "${GLM_INCLUDE_DIR:-}" ]]; then
    git -C "$root" submodule update --init --recursive -- submodules/diff-surfel-rasterization
    export GLM_INCLUDE_DIR="$root/submodules/diff-surfel-rasterization/third_party/glm"
fi
[[ -f "$GLM_INCLUDE_DIR/glm/glm.hpp" ]] || { echo "GLM_INCLUDE_DIR must contain glm/glm.hpp" >&2; exit 1; }
cd "$root/depth/rasterizer"
"$python" setup.py build_ext --inplace
