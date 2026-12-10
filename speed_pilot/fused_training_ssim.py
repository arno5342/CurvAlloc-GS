"""SSIM specialization for one differentiable NCHW image and a fixed target."""
from pathlib import Path
import sys

_SOURCE = Path(__file__).resolve().parents[1] / "speedup" / "build" / "fused-ssim"

def training_ssim(image, target):
    if not (_SOURCE / "fused_ssim").is_dir():
        raise RuntimeError("Build the fused SSIM extension with speedup/build.sh")
    path = str(_SOURCE)
    if path not in sys.path:
        sys.path.insert(0, path)
    from fused_ssim import fused_ssim
    if image.shape != target.shape or image.ndim not in (3, 4):
        raise ValueError("Expected matching CHW or NCHW training images")
    if target.requires_grad:
        raise ValueError("Fused SSIM assumes a fixed target")
    if image.ndim == 3:
        image, target = image.unsqueeze(0), target.unsqueeze(0)
    return fused_ssim(image.contiguous(), target.contiguous(), padding="same")
