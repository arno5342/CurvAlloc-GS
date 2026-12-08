"""Run the upstream trainer with the selected acceleration kernels."""
import argparse
import os
from pathlib import Path
import runpy
import sys


def configure_seed(seed):
    import random

    import numpy as np
    import torch
    import utils.general_utils as general

    original = general.safe_state

    def seeded_state(silent):
        original(silent)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    general.safe_state = seeded_state


root = Path(__file__).resolve().parents[1]
build = root / "speedup" / "build"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("warp", "warp-ssim", "full", "indices", "early-alpha", "partial-grad"),
        default="full",
    )
    parser.add_argument("--compact-decoder", action="store_true", help="Use compact parent gathers; used by scan37 in the later experiments")
    parser.add_argument("--seed", type=int, default=0, help="Training seed; scan63 experiments used 2")
    parser.add_argument("train_args", nargs=argparse.REMAINDER, help="Pass train.py options after --")
    args = parser.parse_args()
    train_args = args.train_args
    if not train_args or train_args[0] != "--":
        parser.error("pass upstream training arguments after --")
    if args.seed < 0 or args.seed >= 2**32:
        parser.error("--seed must lie between 0 and 2**32 - 1")

    indexed = args.mode in {"indices", "early-alpha", "partial-grad"}
    rgb_backward = args.mode not in {"warp", "warp-ssim"}
    if args.compact_decoder and not indexed:
        parser.error("--compact-decoder requires indices, early-alpha, or partial-grad")
    variant = "warp"
    if rgb_backward:
        variant = "extended" if indexed else "full"
    rasterizer = build / variant
    if not any((rasterizer / "diff_surfel_rasterization").glob("_C*.so")):
        parser.error("build the accelerated CUDA extensions with bash speedup/build.sh")
    use_fused_ssim = args.mode != "warp"
    if use_fused_ssim and not any((build / "fused-ssim").glob("fused_ssim_cuda*.so")):
        parser.error("build fused SSIM with bash speedup/build.sh")

    os.environ["DTU_RGB_BACKWARD"] = "1" if rgb_backward else "0"
    os.environ["OCTREE2DGS_FUSED_SSIM"] = "1" if use_fused_ssim else "0"
    sys.path[:0] = [str(rasterizer), str(root)]
    if use_fused_ssim:
        sys.path.insert(0, str(build / "fused-ssim"))

    # Every mode explicitly controls these switches to avoid inherited settings.
    use_early = args.mode in {"early-alpha", "partial-grad"}
    os.environ["DTU_ALPHA_FORWARD"] = "1" if use_early else "0"
    os.environ["DTU_ALPHA_BACKWARD"] = "1" if use_early else "0"
    os.environ["DTU_ALPHA_FORWARD_COUNT"] = "0"
    os.environ["DTU_PARTIAL_GRAD"] = "4" if args.mode == "partial-grad" else "0"
    if indexed:
        import gaussian_renderer
        from speedup.decoder import generate_compact_gaussians, generate_indexed_gaussians

        gaussian_renderer.generate_neural_gaussians = (
            generate_compact_gaussians if args.compact_decoder else generate_indexed_gaussians
        )

    if args.seed:
        configure_seed(args.seed)

    trainer = root / "train.py"
    sys.argv = [str(trainer), *train_args[1:]]
    runpy.run_path(str(trainer), run_name="__main__")


if __name__ == "__main__":
    main()
