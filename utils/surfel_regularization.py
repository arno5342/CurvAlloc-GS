"""Differentiable 2DGS distortion and surface-normal consistency for DTU."""

import math

import torch
import torch.nn.functional as F


DIST_START = 3001
NORMAL_START = 7001


def validate_geometry(parser, args):
    for name in ("lambda_dist", "lambda_normal"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{name} must be finite and nonnegative")
    if not 0 <= args.depth_ratio <= 1:
        parser.error("--depth_ratio must be in [0, 1]")


def geometry_active(opt, step):
    return (step >= DIST_START and opt.lambda_dist > 0) or (
        step >= NORMAL_START and opt.lambda_normal > 0
    )


def depth_to_normal(view, depth):
    """Unproject camera Z, then use the same centered differences as 2DGS."""
    _, h, w = depth.shape
    c2w = torch.linalg.inv_ex(view.world_view_transform.T).inverse
    # Map NDC to the pixel grid used by 2DGS depths_to_points.
    ndc_to_pix = depth.new_tensor([[w / 2, 0, 0, w / 2],
                                   [0, h / 2, 0, h / 2],
                                   [0, 0, 0, 1]]).T
    intrinsics = (c2w.T @ view.full_proj_transform @ ndc_to_pix)[:3, :3].T
    y, x = torch.meshgrid(torch.arange(h, device=depth.device, dtype=depth.dtype),
                          torch.arange(w, device=depth.device, dtype=depth.dtype), indexing="ij")
    pixels = torch.stack((x, y, torch.ones_like(x)), dim=-1).reshape(-1, 3)
    rays = pixels @ torch.linalg.inv_ex(intrinsics).inverse.T @ c2w[:3, :3].T
    points = (depth.reshape(-1, 1) * rays + c2w[:3, 3]).reshape(h, w, 3)
    vertical = points[2:, 1:-1] - points[:-2, 1:-1]
    horizontal = points[1:-1, 2:] - points[1:-1, :-2]
    normal = F.normalize(torch.cross(vertical, horizontal, dim=-1), dim=-1)
    return F.pad(normal.permute(2, 0, 1), (1, 1, 1, 1))


def geometry_losses(view, package, opt, step):
    """Return weighted terms. Only the surface normal's opacity factor is detached."""
    dist = normal = package["render"].new_zeros(())
    if step >= DIST_START and opt.lambda_dist > 0:
        dist = opt.lambda_dist * package["rend_dist"].mean()
    if step >= NORMAL_START and opt.lambda_normal > 0:
        alpha = package["alpha"]
        depth = package["median_depth"]
        if opt.depth_ratio < 1:
            # Avoid undefined 0/0 gradients in empty pixels.
            valid = alpha > 0
            expected = package["accumulated_depth"] / torch.where(valid, alpha, 1.0)
            expected = torch.where(valid, expected, 0.0)
            depth = (1 - opt.depth_ratio) * expected + opt.depth_ratio * depth
        surf_normal = depth_to_normal(view, depth) * alpha.detach()
        rotation = view.world_view_transform[:3, :3]
        rend_normal = (package["view_normal"].permute(1, 2, 0) @ rotation.T).permute(2, 0, 1)
        normal = opt.lambda_normal * (1 - (rend_normal * surf_normal).sum(dim=0)).mean()
    return dist, normal


def log_geometry(logger, writer, step, dist, normal):
    if step in (DIST_START, NORMAL_START) or (step >= DIST_START and step % 500 == 0):
        logger.info("2DGS step %d weighted distortion %.8g normal %.8g",
                    step, dist.item(), normal.item())
        if writer:
            writer.add_scalar("2dgs/dist_loss", dist.item(), step)
            writer.add_scalar("2dgs/normal_loss", normal.item(), step)
