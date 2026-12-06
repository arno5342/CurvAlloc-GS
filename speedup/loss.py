"""Adapter for the fixed-target SSIM used by the training loss."""
from fused_ssim import fused_ssim


def training_ssim(image, target):
    if image.shape != target.shape or image.ndim not in (3, 4):
        raise ValueError("Expected matching CHW or NCHW training images")
    if target.requires_grad:
        raise ValueError("Fused training SSIM requires a fixed target")
    if image.ndim == 3:
        image, target = image.unsqueeze(0), target.unsqueeze(0)
    return fused_ssim(image.contiguous(), target.contiguous(), padding="same")
