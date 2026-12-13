import torch
import torch.nn.functional as F


def axes(rotation):
    w, x, y, z = F.normalize(rotation, dim=1).unbind(1)
    return torch.stack(
        (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), 1
    )


def fit_field(patches):
    center = patches["corners"].mean(1)
    n = F.normalize(patches["normal"], dim=1)
    u = F.normalize(patches["corners"][:, 1] - patches["corners"][:, 0], dim=1)
    v = F.normalize(torch.cross(n, u, dim=1), dim=1)
    radius = (patches["corners"] - center[:, None]).norm(dim=-1).amax(1).clamp_min(1e-6)
    view = patches["view"]
    blocks = []
    for start in range(0, len(center), 128):
        c = center[start : start + 128]
        nn = n[start : start + 128]
        uu = u[start : start + 128]
        vv = v[start : start + 128]
        rr = radius[start : start + 128]
        delta = center[None] - c[:, None]
        distance = delta.norm(dim=-1)
        cosine = nn @ n.T
        gap = (delta * nn[:, None]).sum(-1).abs()
        eligible = (
            (view[start : start + len(c), None] == view[None])
            & (distance < 1.5 * (rr[:, None] + radius[None]))
            & (gap < 0.1 * (rr[:, None] + radius[None]))
            & (cosine.abs() > 0.85)
        )
        weight = (
            torch.exp(-0.5 * (distance / (rr[:, None] + radius[None])).square())
            * cosine.pow(8)
            * eligible
        )
        k = min(8, len(center))
        w, idx = weight.topk(k, dim=1)
        dd = center[idx] - c[:, None]
        xy = (
            torch.stack(((dd * uu[:, None]).sum(-1), (dd * vv[:, None]).sum(-1)), -1)
            / rr[:, None, None]
        )
        sign = torch.where(cosine.gather(1, idx) >= 0, 1.0, -1.0)
        dn = n[idx] * sign[..., None] - nn[:, None]
        target = torch.stack(
            ((dn * uu[:, None]).sum(-1), (dn * vv[:, None]).sum(-1)), -1
        )
        a = torch.einsum("bki,bk,bkj->bij", xy, w, xy)
        b = torch.einsum("bki,bk,bkj->bij", xy, w, target)
        a = a + (0.01 * w.sum(1) + 1e-5)[:, None, None] * torch.eye(
            2, device=a.device, dtype=a.dtype
        )
        s = torch.linalg.solve(a, b)
        s = 0.5 * (s + s.transpose(1, 2))
        s *= torch.minimum(
            torch.ones(len(s), device=s.device, dtype=s.dtype),
            0.3 / s.flatten(1).norm(dim=1).clamp_min(1e-8),
        )[:, None, None]
        blocks.append(s)
    s = torch.cat(blocks) if blocks else center.new_empty((0, 2, 2))
    return center, n, u, v, radius, s


def field_target(xyz, pid, field):
    center, n, u, v, radius, s = field
    d = xyz.detach() - center[pid]
    xy = (
        torch.stack(((d * u[pid]).sum(-1), (d * v[pid]).sum(-1)), -1)
        / radius[pid, None]
    )
    xy = xy / xy.norm(dim=1, keepdim=True).clamp_min(1.0)
    dn = torch.bmm(xy[:, None], s[pid]).squeeze(1)
    return F.normalize(n[pid] + dn[:, :1] * u[pid] + dn[:, 1:] * v[pid], dim=1)
