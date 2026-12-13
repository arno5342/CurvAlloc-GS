"""Independent finite-patch ablations; one assigned plane per anchor is retained."""

import os
import torch
import torch.nn.functional as F
import plane_base as base
import plane_pca

METHOD = os.environ.get("DTU_PLANE_METHOD", "original")
assert METHOD in (
    "none",
    "original",
    "robust",
    "assignment",
    "consensus",
    "footprint",
    "connected",
    "median",
    "weak",
    "footprint_detach",
    "finite_support",
    "support_assignment",
    "support_box",
    "support_finite",
    "support_random",
    "support_opacity",
)
Original = base.PlaneConstraint


def robust_pca(*args, **kwargs):
    kwargs.update(weighted=True, robust_iters=2)
    return plane_pca.estimate_local_planes_gpu(*args, **kwargs)


if METHOD == "robust":
    base.estimate_local_planes_gpu = robust_pca


@torch.no_grad()
def assignment(anchors, sizes, patches, mean, cov, chunk_size=512):
    """Same cell/finite-patch intersections; minimize empirical disk-center risk."""
    chosen = torch.full((len(anchors),), -1, device=anchors.device, dtype=torch.long)
    if len(anchors) == 0 or len(patches["normal"]) == 0:
        return chosen
    q = patches["corners"]
    pmin = q.amin(1)
    pmax = q.amax(1)
    for start in range(0, len(anchors), chunk_size):
        low = anchors[start : start + chunk_size]
        side = (
            sizes[start : start + chunk_size, None]
            if sizes.ndim == 1
            else sizes[start : start + chunk_size]
        )
        half = (side / 2).expand(-1, 3)
        center = low + half
        overlap = (
            (low[:, None, :] <= pmax[None]) & ((low + side)[:, None, :] >= pmin[None])
        ).all(-1)
        ai, pi = overlap.nonzero(as_tuple=True)
        score = torch.full(
            overlap.shape, float("inf"), device=low.device, dtype=low.dtype
        )
        if ai.numel():
            corners = q[pi]
            hit = base.triangle_box_intersection(
                corners[:, [0, 1, 2]], center[ai], half[ai]
            )
            hit |= base.triangle_box_intersection(
                corners[:, [0, 2, 3]], center[ai], half[ai]
            )
            ai, pi = ai[hit], pi[hit]
            n = patches["normal"][pi]
            dist = (mean[start + ai] * n).sum(1) + patches["offset"][pi]
            spread = torch.einsum("bi,bij,bj->b", n, cov[start + ai], n).clamp_min(0)
            score[ai, pi] = dist.square() + spread
        best, index = score.min(1)
        chosen[start : start + len(low)] = torch.where(torch.isfinite(best), index, -1)
    return chosen


@torch.no_grad()
def consensus(patches):
    """Soft support from different cached training cameras, not test geometry."""
    center = patches["corners"].mean(1)
    radius = (patches["corners"] - center[:, None]).norm(dim=2).amax(1).clamp_min(1e-8)
    n = patches["normal"]
    out = []
    for start in range(0, len(center), 512):
        c = center[start : start + 512]
        r = radius[start : start + 512]
        nn = n[start : start + 512]
        displacement = center[None] - c[:, None]
        gap = (displacement * nn[:, None]).sum(-1).abs()
        angular = (nn @ n.T).square()
        local = displacement.norm(dim=2) < (r[:, None] + radius[None])
        distinct = (
            patches["view"][start : start + len(c), None] != patches["view"][None]
        )
        scale = (0.1 * (r[:, None] + radius[None])).clamp_min(1e-8)
        support = (
            torch.exp(-0.5 * (gap / scale).square()) * angular.pow(4) * local * distinct
        )
        # Preserve a 25% floor for single-view support; no hard deletion.
        out.append(0.25 + 0.75 * (1 - torch.exp(-support.sum(1))))
    return torch.cat(out) if out else center.new_empty((0,))


def footprint_variance(rotation, scaling, normal):
    """Plane-distance variance over a uniform tangent ellipse (factor 1/4)."""
    w, x, y, z = F.normalize(rotation, dim=1).unbind(1)
    tangent1 = torch.stack(
        (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), 1
    )
    tangent2 = torch.stack(
        (2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)), 1
    )
    return 0.25 * (
        (scaling[:, 0] * (tangent1 * normal).sum(1)).square()
        + (scaling[:, 1] * (tangent2 * normal).sum(1)).square()
    )


def disk_covariance(rotation, scaling):
    w, x, y, z = F.normalize(rotation, dim=1).unbind(1)
    u = (
        torch.stack(
            (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), 1
        )
        * scaling[:, 0, None]
    )
    v = (
        torch.stack(
            (2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)), 1
        )
        * scaling[:, 1, None]
    )
    return 0.25 * (u[:, :, None] * u[:, None, :] + v[:, :, None] * v[:, None, :])


class Constraint(Original):
    def __init__(self, opt):
        super().__init__(opt)
        self.steps = []

    @torch.no_grad()
    def update(self, package, camera, iteration):
        if METHOD == "median":
            package = dict(package, depth=package["median_depth"])
        super().update(package, camera, iteration)
        key = (camera.uid, camera.image_width, camera.image_height)
        self.cache[key]["view"] = torch.full(
            (len(self.cache[key]["normal"]),),
            camera.uid,
            device=package["depth"].device,
            dtype=torch.long,
        )

    def loss_components(
        self, package, pc, visible_mask, *, distance_due=True, normal_due=True
    ):
        if METHOD in ("original", "robust", "none", "connected", "median", "weak"):
            return super().loss_components(
                package,
                pc,
                visible_mask,
                distance_due=distance_due,
                normal_due=normal_due,
            )
        xyz = package["gaussian_xyz"]
        zero = xyz.sum() * 0
        if not self.cache:
            return (
                zero,
                zero,
                dict(
                    anchors=0,
                    gaussians=0,
                    patches=0,
                    normal_gaussians=0,
                    normal_angle_deg=0.0,
                ),
            )
        patches = {
            k: torch.cat([v[k] for v in self.cache.values()], 0)
            for k in ("corners", "normal", "offset", "view")
        }
        with torch.no_grad():
            ids = visible_mask.nonzero(as_tuple=True)[0]
            size = torch.as_tensor(
                pc.voxel_size, device=xyz.device, dtype=xyz.dtype
            ) / (float(pc.fork) ** pc.get_level[ids].flatten())
            gi = torch.arange(len(ids), device=xyz.device).repeat_interleave(
                pc.n_offsets
            )[package["selection_mask"]]
            original = base.match_anchor_patches(
                pc.get_anchor.detach()[ids], size, patches
            )
            selected = original
            if METHOD in (
                "assignment",
                "support_assignment",
                "support_box",
                "support_finite",
                "support_random",
                "support_opacity",
            ):
                count = (
                    torch.bincount(gi, minlength=len(ids)).clamp_min(1).to(xyz.dtype)
                )
                mean = xyz.detach().new_zeros((len(ids), 3))
                mean.index_add_(0, gi, xyz.detach())
                mean /= count[:, None]
                delta = xyz.detach() - mean[gi]
                outer = delta[:, :, None] * delta[:, None, :]
                cov = xyz.detach().new_zeros((len(ids), 3, 3))
                cov.index_add_(0, gi, outer)
                cov /= count[:, None, None]
                empty = torch.bincount(gi, minlength=len(ids)) == 0
                mean[empty] = pc.get_anchor.detach()[ids][empty] + size[empty, None] / 2
                if METHOD in (
                    "support_assignment",
                    "support_box",
                    "support_finite",
                    "support_random",
                    "support_opacity",
                ):
                    radii = 3 * package["scaling"].detach().amax(1)
                    low = xyz.detach().new_full((len(ids), 3), float("inf"))
                    high = xyz.detach().new_full((len(ids), 3), -float("inf"))
                    if METHOD == "support_opacity":
                        opacity = (
                            package["neural_opacity"][package["selection_mask"]]
                            .detach()
                            .flatten()
                        )
                        cutoff = 1.0 / 255.0
                        tau = (2 * (opacity / cutoff).clamp_min(1.0).log()).sqrt()
                        gaussian_cov = 4 * disk_covariance(
                            package["rotation"].detach(), package["scaling"].detach()
                        )
                        extent = (
                            tau[:, None]
                            * gaussian_cov.diagonal(dim1=1, dim2=2).clamp_min(0).sqrt()
                        )
                        lower = xyz.detach() - extent
                        upper = xyz.detach() + extent
                        eligible = opacity >= cutoff
                        lower = lower.masked_fill(~eligible[:, None], float("inf"))
                        upper = upper.masked_fill(~eligible[:, None], -float("inf"))
                    else:
                        lower = xyz.detach() - radii[:, None]
                        upper = xyz.detach() + radii[:, None]
                    low.scatter_reduce_(
                        0, gi[:, None].expand(-1, 3), lower, reduce="amin"
                    )
                    high.scatter_reduce_(
                        0, gi[:, None].expand(-1, 3), upper, reduce="amax"
                    )
                    empty_support = ~low.isfinite().all(1)
                    low[empty_support] = pc.get_anchor.detach()[ids][empty_support]
                    high[empty_support] = low[empty_support] + size[empty_support, None]
                    low[empty] = pc.get_anchor.detach()[ids][empty]
                    high[empty] = low[empty] + size[empty, None]
                    disk = disk_covariance(
                        package["rotation"].detach(), package["scaling"].detach()
                    )
                    average = torch.zeros_like(cov)
                    average.index_add_(0, gi, disk)
                    cov += average / count[:, None, None]
                    if METHOD in ("support_box", "support_opacity"):
                        reference = pc.get_anchor.detach()[ids] + size[:, None] / 2
                        selected = assignment(
                            low,
                            (high - low).clamp_min(1e-8),
                            patches,
                            reference,
                            torch.zeros_like(cov),
                        )
                    else:
                        selected = assignment(
                            low, (high - low).clamp_min(1e-8), patches, mean, cov
                        )
                else:
                    selected = assignment(
                        pc.get_anchor.detach()[ids], size, patches, mean, cov
                    )
            chosen = selected[gi]
            good = chosen >= 0
            weight = consensus(patches) if METHOD == "consensus" else None
        self.last_assignment = (patches, gi, selected, size)
        if not good.any():
            return (
                zero,
                zero,
                dict(
                    anchors=int((selected >= 0).sum()),
                    gaussians=0,
                    patches=len(patches["normal"]),
                    normal_gaussians=0,
                    normal_angle_deg=0.0,
                ),
            )
        index = chosen[good]
        n = patches["normal"][index].detach()
        offset = patches["offset"][index].detach()
        dist = ((xyz[good] * n).sum(1) + offset) / size[gi[good]].clamp_min(1e-8)
        terms = F.smooth_l1_loss(
            dist, torch.zeros_like(dist), beta=1.0, reduction="none"
        )
        arm = os.environ.get("LATE_ARM")
        if arm == "N":
            # Detached radii: tilt cannot be reduced by shrinking the ellipse.
            var = footprint_variance(
                package["rotation"][good], package["scaling"][good].detach(), n
            ) / size[gi[good]].square().clamp_min(1e-12)
            terms = terms + 0.1 * torch.log1p(var)
        if arm == "P":
            corners = patches["corners"][index].detach()
            edge = corners.roll(-1, 1) - corners
            rel = xyz[good].detach()[:, None] - corners
            side = (torch.cross(edge, rel, dim=2) * n[:, None]).sum(2)
            inside = (side >= -1e-10).all(1) | (side <= 1e-10).all(1)
            terms = terms * inside
        if arm == "U":
            # Increase precision at small gaps, bound influence of mismatches.
            terms = 0.125 * torch.log1p(8 * dist.square())
        if METHOD in ("footprint", "footprint_detach"):
            radii = package["scaling"][good]
            if METHOD == "footprint_detach":
                radii = radii.detach()
            terms = terms + footprint_variance(
                package["rotation"][good], radii, n
            ) / size[gi[good]].square().clamp_min(1e-16)
        if weight is not None:
            terms = (
                terms * weight[index]
            )  # fixed denominator; rejected support cannot amplify others
        support = None
        if METHOD in ("finite_support", "support_finite", "support_random"):
            with torch.no_grad():
                corners = patches["corners"][index]
                edge = corners.roll(-1, 1) - corners
                relative = xyz[good].detach()[:, None] - corners
                side = (torch.cross(edge, relative, dim=2) * n[:, None]).sum(2)
                support = (side >= -1e-10).all(1) | (side <= 1e-10).all(1)
                if METHOD == "support_random":
                    if not hasattr(self, "mask_rng"):
                        self.mask_rng = torch.Generator(device=xyz.device).manual_seed(
                            420001 + int(os.environ.get("DTU_PAIRED_SEED", "0"))
                        )
                    support = support[
                        torch.randperm(
                            len(support), device=xyz.device, generator=self.mask_rng
                        )
                    ]
            terms = terms * support
        distance = terms.mean() if distance_due else zero
        normal, normal_count, angle = (
            base.gaussian_plane_normal_loss(package["rotation"], gi, selected, patches)
            if normal_due
            else (zero, 0, 0.0)
        )
        if support is not None and normal_due:
            w, x, y, z = F.normalize(package["rotation"][good], dim=1).unbind(1)
            axis = torch.stack(
                (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), 1
            )
            cosine = (F.normalize(axis, dim=1) * n).sum(1).clamp(-1, 1)
            normal = ((1 - cosine.square()) * support).mean()
        self.steps.append(
            dict(
                changed_assignment=int((selected != original).sum()),
                matched=int(good.sum()),
                confidence=float(weight[index].mean()) if weight is not None else 1.0,
                finite_support=float(support.float().mean())
                if support is not None
                else 1.0,
            )
        )
        return (
            distance,
            normal,
            dict(
                anchors=int((selected >= 0).sum()),
                gaussians=int(good.sum()),
                patches=len(patches["normal"]),
                normal_gaussians=normal_count,
                normal_angle_deg=angle,
            ),
        )


@torch.no_grad()
def connected_weights(depth, keep, center, window):
    """Maximum-product 4-neighbor paths from the query; depth-edge soft barriers."""
    z = depth.reshape(-1, window, window)
    valid = keep.reshape_as(z)
    dy = (z[:, 1:] - z[:, :-1]).abs()
    dx = (z[:, :, 1:] - z[:, :, :-1]).abs()
    vy = valid[:, 1:] & valid[:, :-1]
    vx = valid[:, :, 1:] & valid[:, :, :-1]
    differences = torch.cat((dy.flatten(1), dx.flatten(1)), 1)
    observed = torch.cat((vy.flatten(1), vx.flatten(1)), 1)
    median = (
        differences.masked_fill(~observed, float("nan"))
        .nanmedian(1)
        .values.nan_to_num()
    )
    sigma = torch.maximum(1.4826 * median, 0.002 * center).clamp_min(1e-10)
    ay = torch.exp(-0.5 * (dy / sigma[:, None, None]).square()) * vy
    ax = torch.exp(-0.5 * (dx / sigma[:, None, None]).square()) * vx
    reach = torch.zeros_like(z)
    reach[:, window // 2, window // 2] = 1.0
    for _ in range(window - 1):
        nxt = reach.clone()
        nxt[:, 1:] = torch.maximum(nxt[:, 1:], reach[:, :-1] * ay)
        nxt[:, :-1] = torch.maximum(nxt[:, :-1], reach[:, 1:] * ay)
        nxt[:, :, 1:] = torch.maximum(nxt[:, :, 1:], reach[:, :, :-1] * ax)
        nxt[:, :, :-1] = torch.maximum(nxt[:, :, :-1], reach[:, :, 1:] * ax)
        reach = nxt * valid
    return reach.flatten(1)


if METHOD == "connected":
    from pathlib import Path
    import inspect

    code = inspect.getsource(plane_pca.estimate_local_planes_gpu)
    key = "        weights=keep.to(dtype)"
    assert code.count(key) == 1
    code = code.replace(
        key, key + "\n        weights *= connected_weights(zn,keep,zc,window_size)"
    )
    namespace = dict(vars(plane_pca), connected_weights=connected_weights)
    exec(compile(code, str(Path(__file__)), "exec"), namespace)
    base.estimate_local_planes_gpu = namespace["estimate_local_planes_gpu"]
