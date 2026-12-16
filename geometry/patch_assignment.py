"""Match the spatial support of each visible anchor to one finite patch."""
import torch
import torch.nn.functional as F
from . import plane_base as base


@torch.no_grad()
def assignment(anchors, sizes, patches, reference, chunk_size=512):
    """Among intersecting patches, choose the closest plane to the cell center."""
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
            dist = (reference[start + ai] * n).sum(1) + patches["offset"][pi]
            score[ai, pi] = dist.square()
        best, index = score.min(1)
        chosen[start : start + len(low)] = torch.where(torch.isfinite(best), index, -1)
    return chosen


class Constraint(base.PlaneConstraint):
    @torch.no_grad()
    def update(self, package, camera, iteration):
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
            # Bound all selected disks by three times their larger radius.
            anchors = pc.get_anchor.detach()[ids]
            radii = 3 * package["scaling"].detach().amax(1, keepdim=True)
            low = xyz.new_full((len(ids), 3), float("inf"))
            high = xyz.new_full((len(ids), 3), -float("inf"))
            indices = gi[:, None].expand(-1, 3)
            low.scatter_reduce_(0, indices, xyz - radii, reduce="amin")
            high.scatter_reduce_(0, indices, xyz + radii, reduce="amax")
            empty = ~low.isfinite().all(1)
            low[empty] = anchors[empty]
            high[empty] = anchors[empty] + size[empty, None]
            selected = assignment(low, (high - low).clamp_min(1e-8),
                                  patches, anchors + size[:, None] / 2)
            chosen = selected[gi]
            good = chosen >= 0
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
        distance = terms.mean() if distance_due else zero
        normal, normal_count, angle = (
            base.gaussian_plane_normal_loss(package["rotation"], gi, selected, patches)
            if normal_due
            else (zero, 0, 0.0)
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
