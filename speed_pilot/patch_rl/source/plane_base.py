"""Detached finite PCA patches -> intersecting octree cells -> Gaussian loss."""

from collections import OrderedDict
import math
import torch
import torch.nn.functional as F
from plane_pca import estimate_local_planes_gpu


@torch.no_grad()
def triangle_box_intersection(triangle, center, half):
    """Exact separating-axis test for paired triangles and axis-aligned boxes."""
    v = triangle - center[:, None, :]
    edge = torch.stack((v[:, 1] - v[:, 0], v[:, 2] - v[:, 1], v[:, 0] - v[:, 2]), 1)
    basis = torch.eye(3, device=v.device, dtype=v.dtype)
    cross = torch.cross(
        edge[:, :, None, :].expand(-1, -1, 3, -1),
        basis[None, None, :, :].expand(len(v), 3, -1, -1),
        dim=-1,
    ).reshape(-1, 9, 3)
    face = torch.cross(edge[:, 0], edge[:, 1], dim=-1)[:, None, :]
    axes = torch.cat((basis[None].expand(len(v), -1, -1), face, cross), 1)
    # Normalize axes to make tolerance independent of triangle edge length.
    norm = axes.norm(dim=-1, keepdim=True)
    axes = axes / norm.clamp_min(1e-20)
    projection = torch.bmm(v, axes.transpose(1, 2))
    radius = (axes.abs() * half[:, None, :]).sum(-1)
    tol = 1e-6 * half.amax(1, keepdim=True).clamp_min(1e-6)
    separated = (projection.amin(1) > radius + tol) | (
        projection.amax(1) < -radius - tol
    )
    return ~separated.any(1)


@torch.no_grad()
def match_anchor_patches(anchors, sizes, patches, chunk_size=512):
    """Anchor is lower cell corner, consistent with set_anchor_mask().

    Broad phase AABB overlap, then two exact triangle-box tests. When several
    patches intersect, use the plane closest to the cell center, one per cell.
    """
    chosen = torch.full((len(anchors),), -1, device=anchors.device, dtype=torch.long)
    if len(anchors) == 0 or len(patches["normal"]) == 0:
        return chosen
    q = patches["corners"]
    pmin = q.amin(1)
    pmax = q.amax(1)
    for start in range(0, len(anchors), chunk_size):
        low = anchors[start : start + chunk_size]
        side = sizes[start : start + chunk_size, None]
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
            hit = triangle_box_intersection(corners[:, [0, 1, 2]], center[ai], half[ai])
            hit |= triangle_box_intersection(
                corners[:, [0, 2, 3]], center[ai], half[ai]
            )
            ai, pi = ai[hit], pi[hit]
            distance = (
                (center[ai] * patches["normal"][pi]).sum(1) + patches["offset"][pi]
            ).abs()
            score[ai, pi] = distance
        best, index = score.min(1)
        chosen[start : start + len(low)] = torch.where(torch.isfinite(best), index, -1)
    return chosen


def gaussian_plane_loss(
    xyz, gaussian_anchor_ids, anchor_patch_ids, cell_sizes, patches
):
    """Dimensionless smooth-L1 distance; assignment/planes/sizes are detached."""
    selected = anchor_patch_ids.detach()[gaussian_anchor_ids]
    good = selected >= 0
    if not good.any():
        return xyz.sum() * 0, 0
    index = selected[good]
    normal = patches["normal"].detach()[index]
    offset = patches["offset"].detach()[index]
    distance = ((xyz[good] * normal).sum(1) + offset) / cell_sizes.detach()[
        gaussian_anchor_ids[good]
    ].clamp_min(1e-8)
    return F.smooth_l1_loss(distance, torch.zeros_like(distance), beta=1.0), int(
        good.sum()
    )


def gaussian_plane_normal_loss(
    rotations, gaussian_anchor_ids, anchor_patch_ids, patches
):
    """Align the disk's local +Z axis with its assigned world-space plane."""
    selected = anchor_patch_ids.detach()[gaussian_anchor_ids]
    indices = (selected >= 0).nonzero(as_tuple=True)[0]
    if not indices.numel():
        return rotations.sum() * 0, 0, 0.0
    w, x, y, z = F.normalize(rotations[indices], dim=1).unbind(1)
    axis = torch.stack(
        (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), dim=1
    )
    normal = F.normalize(patches["normal"].detach()[selected[indices]], dim=1)
    cosine = (F.normalize(axis, dim=1) * normal).sum(1).clamp(-1, 1)
    loss = (1 - cosine.square()).mean()  # n and -n represent the same plane.
    angle = torch.rad2deg(torch.acos(cosine.detach().abs())).mean().item()
    return loss, len(indices), angle


def _centered_rectangle(support):
    """Largest nondegenerate pixel-aligned rectangle of supported pixel centers
    containing the query pixel. Every enclosed pixel has a 4-connected path
    to the query inside the rectangle itself, including on concave masks.
    """
    radius = support.shape[-1] // 2
    # In each row, count uninterrupted supported pixels from the query column.
    left = support[:, :, : radius + 1].flip([2]).int().cumprod(2).sum(2) - 1
    right = support[:, :, radius:].int().cumprod(2).sum(2) - 1

    def common_extent(extent):
        above = extent[:, : radius + 1].flip([1]).cummin(1).values
        below = extent[:, radius:].cummin(1).values
        return torch.minimum(above[:, :, None], below[:, None, :])

    # Enumerate vertical intervals containing the query row. Their common
    # horizontal run gives the widest valid rectangle for each interval.
    left = common_extent(left)
    right = common_extent(right)
    steps = torch.arange(radius + 1, device=support.device)
    height = steps[:, None] + steps[None, :]
    area = (left + right).clamp_min(0) * height
    best = area.flatten(1).argmax(1)
    up, down = best // (radius + 1), best % (radius + 1)
    batch = torch.arange(len(support), device=support.device)
    return (
        left[batch, up, down],
        right[batch, up, down],
        up,
        down,
        area[batch, up, down] > 0,
    )


@torch.no_grad()
def depth_to_patches(depth, alpha, camera, window=15, stride=16, max_patches=512):
    """Clip finite PCA patches to connected, observed depth support.

    Normals and corners are converted from camera to world coordinates.
    Grazing or ill-conditioned fits are discarded; no test views are required.
    """
    depth = depth.detach().squeeze(0)
    alpha = alpha.detach().squeeze(0)
    h, w = depth.shape
    fx = w / (2 * math.tan(camera.FoVx / 2))
    fy = h / (2 * math.tan(camera.FoVy / 2))
    cx, cy = (w - 1) / 2, (h - 1) / 2
    planes = estimate_local_planes_gpu(
        depth,
        fx,
        fy,
        cx,
        cy,
        alpha=alpha,
        window_size=window,
        query_stride=stride,
        min_alpha=0.8,
        max_eigen_ratio=0.2,
        max_relative_rms=0.15,
    )
    y, x = planes["valid_mask"].nonzero(as_tuple=True)
    normal = planes["normals"][y, x]
    offset = planes["offsets"][y, x]
    ray = torch.stack(((x - cx) / fx, (y - cy) / fy, torch.ones_like(x)), 1)
    keep = (normal * F.normalize(ray, dim=1)).sum(1).abs() > 0.15
    x, y, normal, offset = x[keep], y[keep], normal[keep], offset[keep]
    # Deterministic spatial sampling, rather than concentrating on one easy wall.
    if len(x) > max_patches:
        index = torch.linspace(0, len(x) - 1, max_patches, device=depth.device).long()
        x, y, normal, offset = x[index], y[index], normal[index], offset[index]
    r = window // 2
    delta = torch.arange(-r, r + 1, device=depth.device)
    cols = x[:, None, None] + delta[None, None, :]
    rows = y[:, None, None] + delta[None, :, None]
    inside = (cols >= 0) & (cols < w) & (rows >= 0) & (rows < h)
    ix, iy = cols.clamp(0, w - 1), rows.clamp(0, h - 1)
    observed, coverage = depth[iy, ix], alpha[iy, ix]
    denom = (
        normal[:, 0, None, None] * ((cols - cx) / fx)
        + normal[:, 1, None, None] * ((rows - cy) / fy)
        + normal[:, 2, None, None]
    )
    stable = denom.abs() > 1e-8
    predicted = -offset[:, None, None] / torch.where(stable, denom, 1.0)
    center = depth[y, x][:, None, None]
    support = (
        inside
        & stable
        & torch.isfinite(observed)
        & (observed > 0)
        & torch.isfinite(coverage)
        & (coverage >= 0.8)
        & torch.isfinite(predicted)
        & (predicted > 0)
        & ((observed - center).abs() <= 0.05 * center)
        & ((predicted - center).abs() <= 0.05 * center)
        & ((observed - predicted).abs() <= 0.05 * predicted)
    )
    left, right, up, down, good = _centered_rectangle(support)
    x, y, normal, offset = x[good], y[good], normal[good], offset[good]
    xmin, xmax = x - left[good], x + right[good]
    ymin, ymax = y - up[good], y + down[good]
    u = torch.stack((xmin, xmax, xmax, xmin), 1)
    v = torch.stack((ymin, ymin, ymax, ymax), 1)
    rays = torch.stack(((u - cx) / fx, (v - cy) / fy, torch.ones_like(u)), 2)
    denom = (rays * normal[:, None, :]).sum(2)
    z = -offset[:, None] / denom
    camera_corners = rays * z[:, :, None]
    matrix = camera.world_view_transform.detach().to(normal)
    inverse = torch.linalg.inv(matrix)
    return dict(
        corners=(camera_corners @ inverse[:3, :3] + inverse[3, :3]).detach(),
        normal=(normal @ matrix[:3, :3].T).detach(),
        offset=(offset + (normal * matrix[3, :3]).sum(1)).detach(),
    )


class PlaneConstraint:
    def __init__(self, opt):
        self.opt = opt
        self.cache = OrderedDict()
        self.last_refresh = None
        if opt.lambda_plane < 0 or not math.isfinite(opt.lambda_plane):
            raise ValueError("lambda_plane must be finite and nonnegative")
        self.normal_weight = getattr(opt, "lambda_plane_normal", 0.0)
        if self.normal_weight < 0 or not math.isfinite(self.normal_weight):
            raise ValueError("lambda_plane_normal must be finite and nonnegative")
        self.distance_interval = getattr(opt, "plane_distance_interval", None)
        self.normal_interval = getattr(opt, "plane_normal_interval", None)
        if self.distance_interval is None:
            self.distance_interval = opt.plane_loss_interval
        if self.normal_interval is None:
            self.normal_interval = opt.plane_loss_interval
        if (
            min(
                self.distance_interval,
                self.normal_interval,
                opt.plane_loss_interval,
                opt.plane_refresh_interval,
                opt.plane_max_patches,
                opt.plane_cache_views,
                opt.plane_sample_stride,
            )
            < 1
        ):
            raise ValueError(
                "Plane constraint intervals/cache/sampling must be positive"
            )
        if (
            opt.plane_loss_start < 0
            or opt.plane_loss_window < 3
            or opt.plane_loss_window % 2 != 1
        ):
            raise ValueError("Invalid plane warmup or window")

    def scheduled_losses(self, iteration):
        if iteration < self.opt.plane_loss_start:
            return False, False
        return (
            self.opt.lambda_plane > 0 and iteration % self.distance_interval == 0,
            self.normal_weight > 0 and iteration % self.normal_interval == 0,
        )

    def active(self, iteration):
        return any(self.scheduled_losses(iteration))

    def needs_depth(self, iteration):
        return self.active(iteration) and (
            self.last_refresh is None
            or iteration - self.last_refresh >= self.opt.plane_refresh_interval
        )

    @torch.no_grad()
    def update(self, package, camera, iteration):
        patches = depth_to_patches(
            package["depth"],
            package["alpha"],
            camera,
            self.opt.plane_loss_window,
            self.opt.plane_sample_stride,
            self.opt.plane_max_patches,
        )
        key = (camera.uid, camera.image_width, camera.image_height)
        self.cache[key] = patches
        self.cache.move_to_end(key)
        while len(self.cache) > self.opt.plane_cache_views:
            self.cache.popitem(last=False)
        self.last_refresh = iteration

    def loss(self, package, pc, visible_mask):
        """Backward-compatible distance-only result for existing callers."""
        distance, _, stats = self.loss_components(package, pc, visible_mask)
        return distance, stats

    def loss_components(
        self, package, pc, visible_mask, *, distance_due=True, normal_due=True
    ):
        xyz = package["gaussian_xyz"]
        zero = xyz.new_zeros(())
        if not self.cache:
            return (
                xyz.sum() * 0,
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
            for k in ("corners", "normal", "offset")
        }
        with torch.no_grad():
            ids = visible_mask.nonzero(as_tuple=True)[0]
            size = torch.as_tensor(
                pc.voxel_size, device=xyz.device, dtype=xyz.dtype
            ) / (float(pc.fork) ** pc.get_level[ids].flatten())
            selected = match_anchor_patches(pc.get_anchor.detach()[ids], size, patches)
            # The generator orders offsets by visible anchor, then filters opacity.
            gaussian_ids = torch.arange(len(ids), device=xyz.device).repeat_interleave(
                pc.n_offsets
            )[package["selection_mask"]]
        loss, count = zero, 0
        if distance_due:
            loss, count = gaussian_plane_loss(
                xyz, gaussian_ids, selected, size, patches
            )
        normal_loss, normal_count, angle = zero, 0, 0.0
        if normal_due and self.normal_weight > 0:
            normal_loss, normal_count, angle = gaussian_plane_normal_loss(
                package["rotation"], gaussian_ids, selected, patches
            )
        return (
            loss,
            normal_loss,
            dict(
                anchors=int((selected >= 0).sum()),
                gaussians=count,
                patches=len(patches["normal"]),
                normal_gaussians=normal_count,
                normal_angle_deg=angle,
            ),
        )
