"""Tile-aligned 75% crops with full-resolution pixels and an SSIM halo."""
import copy
from dataclasses import dataclass
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "variants/fused_ssim_upstream"))
from fused_ssim import FusedSSIMMap


@dataclass(frozen=True)
class Crop:
    camera: object
    bounds: tuple
    weights: torch.Tensor
    pixel_count: int


def crops_for(camera):
    """Omit one of four edge strips and keep a positive inclusion probability."""
    w, h = camera.image_width, camera.image_height
    xs, ys = (w // 64) * 16, (h // 64) * 16
    cores = ((xs, 0, w, h), (0, 0, w-xs, h),
             (0, ys, w, h), (0, 0, w, h-ys))
    image = camera.original_image.cuda()
    counts = image.new_zeros((h, w))
    for x0, y0, x1, y1 in cores:
        counts[y0:y1, x0:x1] += 1

    crops = []
    for x0, y0, x1, y1 in cores:
        # Include five neighboring pixels and round outward to the original tile grid.
        left, top = max(0, (x0-5)//16*16), max(0, (y0-5)//16*16)
        right = min(w, (x1+20)//16*16)
        bottom = min(h, (y1+20)//16*16)
        cropped = copy.copy(camera)
        cropped.image_width, cropped.image_height = right-left, bottom-top
        cropped.original_image = image[:, top:bottom, left:right].contiguous()
        proj = camera.full_proj_transform
        transform = proj.clone()
        transform[:, 0] = (w * proj[:, 0] + (w-2*left-cropped.image_width)*proj[:, 3]) / cropped.image_width
        transform[:, 1] = (h * proj[:, 1] + (h-2*top-cropped.image_height)*proj[:, 3]) / cropped.image_height
        cropped.full_proj_transform = transform
        weights = image.new_zeros((bottom-top, right-left))
        weights[y0-top:y1-top, x0-left:x1-left] = 4 / counts[y0:y1, x0:x1]
        crops.append(Crop(cropped, (left, top, right, bottom), weights, w*h))
    return crops


def weighted_loss(image, target, weights, pixel_count):
    channel_pixels = image.shape[0] * pixel_count
    score = FusedSSIMMap.apply(0.01**2, 0.03**2, image[None].contiguous(),
                               target[None].contiguous(), "same", True, 2)[0]
    l1 = ((image-target).abs() * weights).sum() / channel_pixels
    dssim = ((1-score) * weights).sum() / channel_pixels
    return l1, dssim
