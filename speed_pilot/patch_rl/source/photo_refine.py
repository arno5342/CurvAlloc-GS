import os

"""Bounded detached plane teacher correction from training-image NCC.

Classical plane-sweep photometric matching; this module makes no novelty claim.
"""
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
    reviewers = neighbors[3:]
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
    assert arm in (
        "fixed",
        "expand",
        "dense",
        "verify",
        "tilt",
        "quad",
        "sector",
        "veto",
        "local",
        "nine",
    )
    eligible = accepted.clone()
    if arm != "fixed":
        eligible |= (index == 8) & (variance > 1e-4) & (baseline < 0.4)
    if arm == "local":
        # No coarse displacement, start at identity even if coarse optimum is far.
        scale = torch.ones_like(scale)
        eligible = (variance > 1e-4) & (baseline < 0.4)
        accepted = torch.zeros_like(accepted)
    ids = eligible.nonzero(as_tuple=True)[0]
    audit = dict(fine_count=0, center_count=0)
    if arm != "fixed" and len(ids):
        # Nine positions in the coarse winner's Voronoi cell, including the winner.
        m = 16 if arm == "dense" else 4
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
        if arm == "verify":
            if reviewers:
                chosen = xyz[torch.arange(len(ids), device=ids.device), j]
                extra, good = score_views(
                    reviewers,
                    torch.stack([xyz[:, m], chosen], 1),
                    src[ids],
                    src_valid[ids],
                )
                comparable = good.all(2)
                diff = extra[:, :, 0] - extra[:, :, 1]
                move &= ((diff > 0.001) & comparable).any(0) & ~(
                    (diff < -0.005) & comparable
                ).any(0)
            else:
                move.zero_()
        row = torch.arange(len(ids), device=ids.device)
        candidate = grid[row, j]
        audit["before_filter"] = int(move.sum())
        if arm == "veto":
            # Refuse losses in any previously valid neighbor of >0.005 NCC.
            move &= ~((gain[:, row, j] < -0.005) & ok[:, :, m]).any(0)
        if arm == "quad":
            k = j.clamp(1, 2 * m - 1)
            left = costs2[row, k - 1]
            right = costs2[row, k + 1]
            curve = left + right - 2 * costs2[row, k]
            delta = (0.5 * (left - right) / curve.clamp_min(1e-6)).clamp(-0.5, 0.5)
            frac = candidate + delta * (0.00625 / (2 * m))
            trial = center + (points[ids, None] - center) * frac[:, None, None, None]
            val, valid = score_views(neighbors, trial, src[ids], src_valid[ids])
            better = (
                move & (k == j) & (curve > 1e-5) & same[row, k - 1] & same[row, k + 1]
            )
            better &= (valid[:, :, 0] == ok[:, :, m]).all(0) & (
                val[:, :, 0].median(0).values < value
            )
            better &= (sc[:, :, m] - val[:, :, 0] > 0.001).sum(0) >= 2
            candidate = torch.where(better, frac, candidate)
            audit["subgrid"] = int(better.sum())
        if arm == "sector":
            # Compare 4 overlapping 4x4 subwindows of the same 7x7 samples.
            pair = torch.stack([xyz[:, m], xyz[row, j]], 1)
            votes = torch.zeros((len(ids), 4), device=xyz.device, dtype=torch.int32)
            win = torch.arange(49, device=xyz.device).reshape(7, 7)
            ix = torch.stack(
                [win[u : u + 4, v : v + 4].flatten() for u in (0, 3) for v in (0, 3)]
            )
            for cam in neighbors:
                y, vis = sample(cam, pair)
                mask = (vis.all(1) & src_valid[ids])[:, ix]
                count = mask.sum(-1).clamp_min(1)

                def normalize(t):
                    z = t[:, :, ix]
                    z = (
                        z
                        - (z * mask[:, None]).sum(-1, keepdim=True)
                        / count[:, None, :, None]
                    ) * mask[:, None]
                    return F.normalize(z, dim=-1), z.square().sum(-1) / count[:, None]

                x, ex = normalize(src[ids, None])
                y, ey = normalize(y)
                corr = (x * y).sum(-1)
                votes += (
                    (count >= 14)
                    & (ex[:, 0] > 1e-4)
                    & (ey.amin(1) > 1e-4)
                    & (corr[:, 1] - corr[:, 0] > 0.001)
                ).int()
            move &= (votes >= 2).sum(1) >= 2
        scale[ids] = torch.where(move, candidate, scale[ids])
        audit.update(
            fine_count=int(move.sum()), center_count=int((move & ~accepted[ids]).sum())
        )
    result = dict(patches)
    result["corners"] = center + (corners - center) * scale[:, None, None]
    result["offset"] = scale * patches["offset"] + (scale - 1) * (
        patches["normal"] * center
    ).sum(1)
    if arm == "tilt" and len(ids):
        # Test plane normals with the reference image rays held fixed.
        q = result["corners"][ids]
        mid = q.mean(1)
        n = result["normal"][ids]
        axes = F.normalize(
            torch.stack([q[:, 1] - q[:, 0], q[:, 3] - q[:, 0]], 1), dim=-1
        )
        axes = torch.cat([axes, -axes], 1)
        theta = math.pi / 90

        def rotate(x):
            return (
                x * math.cos(theta)
                + torch.cross(axes, x.expand_as(axes), dim=-1) * math.sin(theta)
                + axes * (axes * x).sum(-1, keepdim=True) * (1 - math.cos(theta))
            )

        ns = torch.cat([n[:, None], rotate(n[:, None])], 1)
        rays = points[ids] - center
        num = ((mid - center)[:, None] * ns).sum(-1, keepdim=True)
        den = (rays[:, None] * ns[:, :, None]).sum(-1)
        t = num / torch.where(den.abs() > 1e-6, den, torch.ones_like(den))
        safe = (
            (den.abs() > 1e-6) & ((t - scale[ids, None, None]).abs() < 0.003125)
        ).all(-1)
        pos = (
            center
            + rays[:, None]
            * torch.where(safe[:, :, None], t, scale[ids, None, None])[..., None]
        )
        err, ok = score_views(neighbors, pos, src[ids], src_valid[ids])
        med = err.median(0).values
        good = (ok == ok[:, :, :1]).all(0) & safe & safe[:, :1] & (ok.sum(0) >= 2)
        good &= (
            ((err[:, :, :1] - err > 0.002).sum(0) >= 2)
            & (med[:, :1] - med > 0.005)
            & (med < 0.4)
        )
        value, idx = med.masked_fill(~good, 2.0).min(1)
        use = value < 0.4
        row = torch.arange(len(ids), device=ids.device)
        newn = ns[row, idx]
        rotated = (
            torch.stack([rotate((q[:, i] - mid)[:, None]) for i in range(4)], 2)
            + mid[:, None, None]
        )
        out = ids[use]
        result["normal"] = patches["normal"].clone()
        result["normal"][out] = newn[use]
        result["offset"][out] = -(mid[use] * newn[use]).sum(1)
        result["corners"][out] = rotated[row[use], idx[use] - 1]
        audit["tilted"] = int(use.sum())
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
