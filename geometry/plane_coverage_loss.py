"""Finite-patch Poisson occupancy proxy, separate from renderer visibility.

Not alpha compositing: no depth order, no occlusion guarantee, and no new renderer.
"""

import torch
import torch.nn.functional as F


def loss(xyz, rotation, scaling, opacity, gi, selected, size, patches):
    if __import__("os").environ.get("LATE_ARM") == "RL":
        rotation, scaling, opacity = (
            rotation.detach(),
            scaling.detach(),
            opacity.detach(),
        )
    chosen = selected[gi]
    good = chosen >= 0
    pid = chosen[good]
    if not good.any():
        return xyz.sum() * 0, dict(patches=0)
    # Four bilinear quadrature points lie inside each convex finite quadrilateral.
    t = xyz.new_tensor([0.2113248654, 0.7886751346])
    a, b = torch.meshgrid(t, t, indexing="ij")
    a = a.flatten()[None, :, None]
    b = b.flatten()[None, :, None]
    corners = patches["corners"].detach()
    q = (
        (1 - a) * (1 - b) * corners[:, 0, None]
        + a * (1 - b) * corners[:, 1, None]
        + a * b * corners[:, 2, None]
        + (1 - a) * b * corners[:, 3, None]
    )
    delta = q[pid] - xyz[good, None]
    w, x, y, z = F.normalize(rotation[good], dim=1).unbind(1)
    u = torch.stack(
        (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), 1
    )
    v = torch.stack(
        (2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)), 1
    )
    n = torch.stack(
        (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), 1
    )
    tau = (0.5 * size[gi[good]]).detach().clamp_min(1e-6)
    ru = scaling[good, 0].clamp_min(1e-6)
    rv = scaling[good, 1].clamp_min(1e-6)
    rho = (
        ((delta * u[:, None]).sum(-1) / ru[:, None]).square()
        + ((delta * v[:, None]).sum(-1) / rv[:, None]).square()
        + ((delta * n[:, None]).sum(-1) / tau[:, None]).square()
    )
    logk = opacity[good].flatten().clamp_min(1e-8).log()[:, None] - 0.5 * rho
    total = len(corners)
    peak = xyz.new_full((total, 4), -float("inf"))
    peak.scatter_reduce_(0, pid[:, None].expand(-1, 4), logk.detach(), reduce="amax")
    mass = xyz.new_zeros((total, 4))
    mass.index_add_(0, pid, (logk - peak[pid]).exp())
    live = torch.bincount(pid, minlength=total) > 0
    logdensity = peak[live] + mass[live].clamp_min(1e-30).log()
    # -log(1-exp(-exp(logdensity))) with a stable small-density limit.
    stable = -torch.log(-torch.expm1(-logdensity.clamp(min=-10, max=15).exp()))
    penalty = torch.where(logdensity < -10, -logdensity, stable)
    robust = 8 * torch.log1p(penalty / 8)
    return robust.mean(), dict(
        patches=int(live.sum()),
        raw_penalty=float(penalty.detach().mean()),
        mean_log_density=float(logdensity.detach().mean()),
        coverage_proxy=float(
            (-torch.expm1(-logdensity.detach().clamp(max=15).exp())).mean()
        ),
    )
