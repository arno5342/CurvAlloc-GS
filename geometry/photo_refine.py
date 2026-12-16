"""Detached plane correction using normalized cross-correlation between training views."""
import os
import math
import torch
import torch.nn.functional as F


def sample(camera, points):
    matrix = camera.world_view_transform.to(points)
    c = points @ matrix[:3, :3] + matrix[3, :3]
    h, w = camera.image_height, camera.image_width
    fx = w / (2 * math.tan(camera.FoVx / 2))
    fy = h / (2 * math.tan(camera.FoVy / 2))
    z = c[..., 2]
    u = fx * c[..., 0] / z.clamp_min(1e-8) + (w - 1) / 2
    v = fy * c[..., 1] / z.clamp_min(1e-8) + (h - 1) / 2
    valid = (z > 0) & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    grid = torch.stack((2 * u / (w - 1) - 1, 2 * v / (h - 1) - 1), -1)
    shape = points.shape[:-1]
    grid = grid.reshape(1, -1, shape[-1], 2)
    image = camera.original_image[:3].to(points).mean(0, keepdim=True)[None]
    value = F.grid_sample(image, grid, align_corners=True, padding_mode="zeros")[
        0, 0
    ].reshape(shape)
    return value, valid


def score_views(neighbors, world, src, src_valid):
    scores = []
    valids = []
    for camera in neighbors:
        target, valid = sample(camera, world)
        common = valid & src_valid[:, None]
        count = common.sum(-1).clamp_min(1)
        first = src[:, None].expand_as(target)
        first = (
            first - (first * common).sum(-1, keepdim=True) / count[..., None]
        ) * common
        second = (
            target - (target * common).sum(-1, keepdim=True) / count[..., None]
        ) * common
        energy1 = first.square().sum(-1)
        energy2 = second.square().sum(-1)
        ncc = (first * second).sum(-1) / (energy1 * energy2).sqrt().clamp_min(1e-8)
        good = (count >= 45) & (energy1 / count > 1e-4) & (energy2 / count > 1e-4)
        scores.append((1 - ncc.clamp(-1, 1)).masked_fill(~good, 2.0))
        valids.append(good)
    return torch.stack(scores), torch.stack(valids)


@torch.no_grad()
def refine(patches, reference, neighbors, trusted=True):
    corners = patches["corners"]
    p = len(corners)
    if not p or len(neighbors) < 2:
        return patches, dict(
            patches=p, accepted=0, reason="insufficient patches or neighbors"
        )
    t = torch.linspace(0, 1, 7, device=corners.device, dtype=corners.dtype)
    a, b = torch.meshgrid(t, t, indexing="ij")
    a = a.flatten()[None, :, None]
    b = b.flatten()[None, :, None]
    points = (
        corners[:, 0, None]
        + a * (corners[:, 1, None] - corners[:, 0, None])
        + b * (corners[:, 3, None] - corners[:, 0, None])
    )
    neighbors = neighbors[:3]
    src, src_valid = sample(reference, points)
    centered = src - src.mean(-1, keepdim=True)
    variance = centered.square().mean(-1)
    scales = torch.linspace(0.95, 1.05, 17, device=corners.device, dtype=corners.dtype)
    center = reference.camera_center.to(corners)
    world = center + (points[:, None] - center) * scales[None, :, None, None]
    scores, valids = score_views(neighbors, world, src, src_valid)
    # Require two independently valid target views, aggregate by median.
    costs = scores.median(0).values
    enough = valids.sum(0) >= 2
    costs = costs.masked_fill(~enough, 2.0)
    best, index = costs.min(1)
    baseline = costs[:, 8]
    accepted = (best < 2) & (variance > 1e-4) & (baseline < 2)
    if trusted:
        accepted &= (
            (index > 0) & (index < 16) & (best < 0.4) & ((baseline - best) > 0.03)
        )
    scale = torch.where(accepted, scales[index], torch.ones_like(best))
    arm = os.environ.get("PHOTO_ARM", "fixed")
    assert arm in ("fixed", "veto")
    eligible = accepted.clone()
    if arm != "fixed":
        eligible |= (index == 8) & (variance > 1e-4) & (baseline < 0.4)
    ids = eligible.nonzero(as_tuple=True)[0]
    audit = dict(fine_count=0, center_count=0)
    if arm != "fixed" and len(ids):
        # Nine positions in the coarse winner's Voronoi cell, including the winner.
        m = 4
        grid = scale[ids, None] + torch.arange(
            -m, m + 1, device=scale.device, dtype=scale.dtype
        )[None] * (0.00625 / (2 * m))
        xyz = center + (points[ids, None] - center) * grid[:, :, None, None]
        sc, ok = score_views(neighbors, xyz, src[ids], src_valid[ids])
        # Freeze the set of valid voters. No gains from changing view support.
        same = (ok == ok[:, :, m : m + 1]).all(0) & (ok.sum(0) >= 2)
        gain = sc[:, :, m : m + 1] - sc
        costs2 = sc.median(0).values
        improve = costs2[:, m : m + 1] - costs2
        keep = (
            same
            & ((gain > 0.001).sum(0) >= 2)
            & (improve > torch.where(accepted[ids, None], 0.002, 0.01))
        )
        value, j = costs2.masked_fill(~keep, 2.0).min(1)
        move = value < 0.4
        row = torch.arange(len(ids), device=ids.device)
        candidate = grid[row, j]
        audit["before_filter"] = int(move.sum())
        if arm == "veto":
            # Refuse losses in any previously valid neighbor of >0.005 NCC.
            move &= ~((gain[:, row, j] < -0.005) & ok[:, :, m]).any(0)
        scale[ids] = torch.where(move, candidate, scale[ids])
        audit.update(
            fine_count=int(move.sum()), center_count=int((move & ~accepted[ids]).sum())
        )
    result = dict(patches)
    result["corners"] = center + (corners - center) * scale[:, None, None]
    result["offset"] = scale * patches["offset"] + (scale - 1) * (
        patches["normal"] * center
    ).sum(1)
    return result, dict(
        **audit,
        patches=p,
        coarse_accepted=int(accepted.sum()),
        moved=int((scale != 1).sum()),
        mean_abs_scale_change=float((scale - 1).abs().mean()),
        mean_ncc_improvement=float((baseline - best)[accepted].mean())
        if accepted.any()
        else 0.0,
        boundary_minima=int(((index == 0) | (index == 16)).sum()),
        texture_eligible=int((variance > 1e-4).sum()),
    )
