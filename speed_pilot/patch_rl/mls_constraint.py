import json
import torch
import torch.nn.functional as F
from variants import Constraint as Parent


def mls_loss(xyz, gi, selected, size, patches, max_queries=1024):
    chosen = selected[gi]
    idx = (chosen >= 0).nonzero(as_tuple=True)[0]
    if len(idx) > max_queries:
        idx = idx[
            torch.linspace(0, len(idx) - 1, max_queries, device=idx.device).long()
        ]
    if not len(idx):
        return xyz.sum() * 0, dict(mls_queries=0, mls_supported=0)
    total = xyz.sum() * 0
    supported = 0
    for start in range(0, len(idx), 128):
        ids = idx[start : start + 128]
        p = chosen[ids]
        x = xyz[ids]
        with torch.no_grad():
            n = F.normalize(patches["normal"].detach(), dim=1)
            q = patches["corners"].detach()
            view = patches["view"]
            center = q.mean(1)
            radius = (q - center[:, None]).norm(dim=-1).amax(1).clamp_min(1e-6)
            delta = x.detach()[:, None] - center[None]
            gap = (delta * n[None]).sum(-1)
            projected = x.detach()[:, None, :] - gap[..., None] * n[None]
            edge = q.roll(-1, 1) - q
            side = (
                torch.cross(edge[None], projected[:, :, None] - q[None], dim=-1)
                * n[None, :, None]
            ).sum(-1)
            inside = (side >= -1e-9).all(-1) | (side <= 1e-9).all(-1)
            cosine = n[p] @ n.T
            distinct = view[p, None] != view[None]
            eligible = inside & distinct & (cosine.abs() > 0.85)
            tangent = (delta - gap[..., None] * n[None]).norm(dim=-1)
            weight = (
                torch.exp(-0.5 * (tangent / radius[None]).square())
                * cosine.pow(4)
                * eligible
            )
            # Detached robust support limits influence across separated depth layers.
            cell = size[gi[ids]].clamp_min(1e-6)
            weight *= torch.exp(-0.5 * (gap / (0.5 * cell[:, None])).square())
            mass = weight.sum(1)
            confidence = 1 - torch.exp(-mass)
            sign = torch.where(cosine >= 0, 1.0, -1.0)
            weights = weight / mass.clamp_min(1e-12)[:, None]
            supported += int((mass > 1e-4).sum())
        signed = (
            torch.einsum("bi,pi->bp", x, n) + patches["offset"].detach()[None]
        ) * sign
        field = (signed * weights).sum(1) / cell
        penalty = F.smooth_l1_loss(
            field, torch.zeros_like(field), reduction="none", beta=1.0
        )
        if __import__("os").environ.get("LATE_ARM") == "O":
            spread = (
                ((signed.detach() / cell[:, None] - field.detach()[:, None]) ** 2)
                * weights
            ).sum(1)
            confidence = confidence / (1 + spread / 0.01)
        total = total + (confidence * penalty).sum()
    return total / len(idx), dict(mls_queries=len(idx), mls_supported=supported)


class Constraint(Parent):
    def __init__(self, opt):
        super().__init__(opt)
        self.mls_logs = []
        self.current_step = -1
        self.output_directory = None

    def loss_components(
        self, package, pc, visible_mask, *, distance_due=True, normal_due=True
    ):
        d, n, stats = super().loss_components(
            package, pc, visible_mask, distance_due=distance_due, normal_due=normal_due
        )
        if not distance_due or not hasattr(self, "last_assignment"):
            return d, n, stats
        patches, gi, selected, size = self.last_assignment
        patches = dict(
            patches, view=torch.cat([v["view"] for v in self.cache.values()])
        )
        extra, record = mls_loss(package["gaussian_xyz"], gi, selected, size, patches)
        step = self.current_step
        assert step >= 20005 and step % 5 == 0, step
        self.mls_logs.append(
            dict(
                iteration=step,
                raw_loss=float(extra.detach()),
                coefficient=0.01,
                **record,
            )
        )
        if self.output_directory is not None and (step == 20005 or step % 500 == 0):
            latest = dict(
                self.mls_logs[-1],
                evaluations=len(self.mls_logs),
                supported_evaluations=sum(
                    x.get("mls_supported", 0) > 0 for x in self.mls_logs
                ),
            )
            (self.output_directory / "mls_progress.json").write_text(json.dumps(latest))
        # The unchanged outer distance coefficient .01 gives MLS weight .01.
        return d + (0.01 / self.opt.lambda_plane) * extra, n, stats
