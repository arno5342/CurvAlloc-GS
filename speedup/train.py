"""Run the upstream trainer with the selected acceleration kernels."""
import argparse
import os
from pathlib import Path
import runpy
import sys


root = Path(__file__).resolve().parents[1]
build = root / "speedup" / "build"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("warp", "warp-ssim", "full"), default="full")
    parser.add_argument("train_args", nargs=argparse.REMAINDER, help="Pass train.py options after --")
    args = parser.parse_args()
    train_args = args.train_args
    if not train_args or train_args[0] != "--":
        parser.error("pass upstream training arguments after --")

    rasterizer = build / ("full" if args.mode == "full" else "warp")
    if not any((rasterizer / "diff_surfel_rasterization").glob("_C*.so")):
        parser.error("build the accelerated CUDA extensions with bash speedup/build.sh")
    use_fused_ssim = args.mode != "warp"
    if use_fused_ssim and not any((build / "fused-ssim").glob("fused_ssim_cuda*.so")):
        parser.error("build fused SSIM with bash speedup/build.sh")

    os.environ["DTU_RGB_BACKWARD"] = "1" if args.mode == "full" else "0"
    os.environ["OCTREE2DGS_FUSED_SSIM"] = "1" if use_fused_ssim else "0"
    sys.path[:0] = [str(rasterizer), str(root)]
    if use_fused_ssim:
        sys.path.insert(0, str(build / "fused-ssim"))

    trainer = root / "train.py"
    sys.argv = [str(trainer), *train_args[1:]]
    runpy.run_path(str(trainer), run_name="__main__")


if __name__ == "__main__":
    main()
