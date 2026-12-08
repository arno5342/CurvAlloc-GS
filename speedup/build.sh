#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
build="$root/speedup/build"
source="$root/submodules/diff-surfel-rasterization"
python="${PYTHON:-python}"
fused_revision=a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38

command -v "$python" >/dev/null
git -C "$root" submodule update --init --recursive -- submodules/diff-surfel-rasterization
mkdir -p "$build"

stage="$(mktemp -d "$build/stage.XXXXXX")"
trap 'rm -rf -- "$stage"' EXIT
surfel_revision="$(git -C "$root" ls-tree HEAD submodules/diff-surfel-rasterization | awk '{print $3}')"
glm_revision="$(git -C "$source" ls-tree "$surfel_revision" third_party/glm | awk '{print $3}')"

for variant in warp full extended; do
    target="$stage/$variant"
    mkdir -p "$target/third_party/glm"
    git -C "$source" archive "$surfel_revision" | tar -xf - -C "$target"
    git -C "$source/third_party/glm" archive "$glm_revision" | tar -xf - -C "$target/third_party/glm"
    (
        cd "$target"
        patch --dry-run --batch --forward -p1 < "$root/speedup/warp-gradient.patch"
        patch --batch --forward -p1 < "$root/speedup/warp-gradient.patch"
        if [[ "$variant" == full || "$variant" == extended ]]; then
            patch --dry-run --batch --forward -p1 < "$root/speedup/rgb-backward.patch"
            patch --batch --forward -p1 < "$root/speedup/rgb-backward.patch"
        fi
        if [[ "$variant" == extended ]]; then
            for patch_name in early-alpha partial-gradient; do
                patch --dry-run --batch --forward -p1 < "$root/speedup/$patch_name.patch"
                patch --batch --forward -p1 < "$root/speedup/$patch_name.patch"
            done
            cp "$root/speedup/early_alpha.cuh" cuda_rasterizer/
        fi
        "$python" setup.py build_ext --inplace
    )
done

git init -q "$stage/fused-ssim"
git -C "$stage/fused-ssim" fetch --depth=1 https://github.com/rahul-goel/fused-ssim.git "$fused_revision"
git -C "$stage/fused-ssim" checkout --detach FETCH_HEAD
(
    cd "$stage/fused-ssim"
    "$python" setup.py build_ext --inplace
)

for variant in warp full extended fused-ssim; do
    if [[ -e "$build/$variant" ]]; then
        mv -- "$build/$variant" "$stage/previous-$variant"
    fi
    mv -- "$stage/$variant" "$build/$variant"
done
