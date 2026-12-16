#!/usr/bin/env bash
# Build only the two renderers and training dependencies used by Patch-RL.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python="${PYTHON:-python}"
python="$(command -v "$python")"
export MAX_JOBS="${MAX_JOBS:-4}"
surfel=submodules/diff-surfel-rasterization
if [[ ! -f "$surfel/third_party/glm/glm/detail/type_vec2.inl" ]]; then
    git submodule update --init --recursive -- "$surfel"
fi
"$python" -c 'import torch, torch_scatter; print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)'
if ! "$python" -c 'import torch, simple_knn._C' 2>/dev/null; then
    "$python" -m pip install --no-build-isolation --no-deps ./submodules/simple-knn
fi
for extension in dependencies/fused-ssim rasterizer_log "$surfel"; do
    (cd "$extension" && "$python" setup.py build_ext --inplace)
done
"$python" -c 'import torch, simple_knn._C, diff_surfel_rasterization._C as c; print("Mesh", c.__file__)'
"$python" -c 'import torch, rasterizer_log.diff_surfel_rasterization._C as c; print("Training", c.__file__)'
(cd dependencies/fused-ssim && "$python" -c 'import torch, fused_ssim_cuda')
