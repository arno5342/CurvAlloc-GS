"""Chunked GPU local-plane PCA. No full-image unfolded neighborhood tensor."""

import math
import torch


@torch.no_grad()
def estimate_local_planes_gpu(
    depth,
    fx,
    fy,
    cx,
    cy,
    alpha=None,
    window_size=5,
    min_alpha=0.5,
    depth_threshold=0.05,
    min_points=6,
    chunk_size=2048,
    weighted=False,
    robust_iters=0,
    max_eigen_ratio=None,
    max_relative_rms=None,
    query_stride=1,
    compute_dtype=torch.float64,
):
    """Same maps/semantics as the NumPy estimator, returned on depth.device.

    Float64 is the default for agreement near ill-conditioned neighborhoods.
    Callers may explicitly opt into float32 with compute_dtype. Relative-to-query
    coordinates avoid cancellation from large absolute positions. Covariance
    uses six second moments: no centered or weighted [chunk,K,3] copies.
    This is inference-only; output floating maps use float32 as in CPU code.
    """
    if not torch.is_tensor(depth) or not depth.is_cuda:
        raise ValueError("depth must be a CUDA tensor")
    if depth.ndim != 2:
        raise ValueError("depth must have shape [H,W]")
    if not isinstance(window_size, int) or window_size < 3 or window_size % 2 != 1:
        raise ValueError("window_size must be odd and at least 3")
    if not 3 <= min_points <= window_size**2 or chunk_size < 1:
        raise ValueError("Invalid min_points or chunk_size")
    if not all(
        math.isfinite(float(v)) for v in (fx, fy, cx, cy, min_alpha, depth_threshold)
    ):
        raise ValueError("Parameters must be finite")
    if fx <= 0 or fy <= 0 or not 0 <= min_alpha <= 1 or depth_threshold <= 0:
        raise ValueError("Invalid focal length, alpha or depth threshold")
    if (
        not isinstance(robust_iters, int)
        or robust_iters < 0
        or not isinstance(query_stride, int)
        or query_stride < 1
    ):
        raise ValueError("Invalid iteration count or query stride")
    for threshold in (max_eigen_ratio, max_relative_rms):
        if threshold is not None and (not math.isfinite(threshold) or threshold <= 0):
            raise ValueError("Confidence thresholds must be finite and positive")
    if compute_dtype not in (torch.float32, torch.float64):
        raise ValueError("compute_dtype must be float32 or float64")
    depth = depth.to(compute_dtype)
    device, dtype = depth.device, depth.dtype
    h, w = depth.shape
    valid = torch.isfinite(depth) & (depth > 0)
    if alpha is not None:
        if alpha.shape != depth.shape or alpha.device != device:
            raise ValueError("alpha must match depth shape and device")
        valid &= torch.isfinite(alpha) & (alpha >= min_alpha)
    zsafe = torch.where(valid, depth, 0).reshape(-1)
    vf = valid.reshape(-1)
    sampled = torch.zeros_like(valid)
    sampled[::query_stride, ::query_stride] = True
    ids_all = torch.nonzero((valid & sampled).reshape(-1), as_tuple=False).flatten()
    output = {
        key: torch.zeros((h, w), device=device, dtype=torch.float32)
        for key in (
            "offsets",
            "rms",
            "curvature",
            "eigen_ratio",
            "relative_rms",
            "effective_count",
        )
    }
    output["normals"] = torch.zeros((h, w, 3), device=device, dtype=torch.float32)
    for key in ("candidate_mask", "valid_mask"):
        output[key] = torch.zeros((h, w), device=device, dtype=torch.bool)
    output["neighbor_count"] = torch.zeros((h, w), device=device, dtype=torch.int32)
    flat = {
        k: v.reshape(-1, 3) if k == "normals" else v.reshape(-1)
        for k, v in output.items()
    }
    offsets = torch.arange(-(window_size // 2), window_size // 2 + 1, device=device)
    oy, ox = torch.meshgrid(offsets, offsets, indexing="ij")
    oy, ox = oy.flatten(), ox.flatten()
    spatial = torch.exp(
        -(ox.to(dtype).square() + oy.to(dtype).square())
        / (2 * (window_size / 3.0) ** 2)
    )
    af = alpha.reshape(-1) if alpha is not None else None
    for start in range(0, ids_all.numel(), chunk_size):
        ids = ids_all[start : start + chunk_size]
        y = ids // w
        x = ids % w
        zc = zsafe[ids]
        ny = y[:, None] + oy
        nx = x[:, None] + ox
        inside = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        indices = ny.clamp(0, h - 1) * w + nx.clamp(0, w - 1)
        zn = zsafe[indices]
        dz = zn - zc[:, None]
        keep = inside & vf[indices] & (dz.abs() <= depth_threshold * zc[:, None])
        count = keep.sum(1)
        # Algebraically subtract the query before backprojection.
        dx = (ox * zn + (x[:, None] - cx) * dz) / fx
        dy = (oy * zn + (y[:, None] - cy) * dz) / fy
        dx = dx.masked_fill(~keep, 0)
        dy = dy.masked_fill(~keep, 0)
        dz = dz.masked_fill(~keep, 0)
        weights = keep.to(dtype)
        if weighted:
            weights *= spatial * torch.exp(
                -0.5 * (dz / (depth_threshold * zc[:, None] / 2)).square()
            )
            if af is not None:
                weights *= torch.where(keep, af[indices].clamp(0, 1), 0)
        base_weights = weights
        del ny, nx, indices, inside, zn
        coords = (dx, dy, dz)
        for iteration in range(robust_iters + 1):
            total = weights.sum(1).clamp_min(1e-30)
            means = torch.stack([(weights * a).sum(1) / total for a in coords], dim=1)
            cov = torch.empty((len(ids), 3, 3), device=device, dtype=dtype)
            for i in range(3):
                for j in range(i, 3):
                    value = (weights * coords[i] * coords[j]).sum(1) / total - means[
                        :, i
                    ] * means[:, j]
                    cov[:, i, j] = value
                    cov[:, j, i] = value
            values, vectors = torch.linalg.eigh(cov)
            if iteration < robust_iters:
                n = vectors[:, :, 0]
                residual = (
                    dx * n[:, 0, None]
                    + dy * n[:, 1, None]
                    + dz * n[:, 2, None]
                    - (means * n).sum(1)[:, None]
                ).abs()
                # NumPy nanmedian averages the two center values for even counts.
                ordered = residual.masked_fill(~keep, float("inf")).sort(dim=1).values
                lo = ((count - 1) // 2).clamp_min(0)
                hi = (count // 2).clamp_min(0)
                median = (
                    ordered.gather(1, lo[:, None]) + ordered.gather(1, hi[:, None])
                ).squeeze(1) * 0.5
                scale = torch.maximum(median * 1.4826, zc / max(fx, fy) * 0.01)
                weights = base_weights * (
                    1.345 * scale[:, None] / residual.clamp_min(1e-30)
                ).clamp_max(1)
        effective = total.square() / weights.square().sum(1).clamp_min(1e-30)
        good = (
            (count >= min_points)
            & (effective >= min_points - 1e-6)
            & (values[:, 2] > 0)
            & (values[:, 1] > 1e-8 * values[:, 2])
        )
        ratio = values[:, 0].clamp_min(0) / values[:, 1].clamp_min(1e-30)
        relative = (
            values[:, 0].clamp_min(0) / (values[:, 1] + values[:, 2]).clamp_min(1e-30)
        ).sqrt()
        flat["candidate_mask"][ids] = good
        flat["eigen_ratio"][ids] = ratio.float()
        flat["relative_rms"][ids] = relative.float()
        flat["effective_count"][ids] = effective.float()
        flat["neighbor_count"][ids] = count.int()
        if max_eigen_ratio is not None:
            good = good & (ratio <= max_eigen_ratio)
        if max_relative_rms is not None:
            good = good & (relative <= max_relative_rms)
        normal = vectors[:, :, 0]
        center = torch.stack(((x - cx) * zc / fx, (y - cy) * zc / fy, zc), 1) + means
        dot = (normal * center).sum(1)
        grazing = dot.abs() <= 1e-5 * torch.linalg.vector_norm(center, dim=1)
        dominant = normal.gather(1, normal.abs().argmax(1)[:, None]).squeeze(1)
        flip = torch.where(grazing, dominant < 0, dot > 0)
        normal = normal * torch.where(flip, -1.0, 1.0)[:, None]
        flat["normals"][ids] = torch.where(good[:, None], normal, 0).float()
        flat["offsets"][ids] = torch.where(good, -(normal * center).sum(1), 0).float()
        flat["rms"][ids] = torch.where(
            good, values[:, 0].clamp_min(0).sqrt(), 0
        ).float()
        flat["curvature"][ids] = torch.where(
            good, values[:, 0].clamp_min(0) / values.sum(1).clamp_min(1e-30), 0
        ).float()
        flat["valid_mask"][ids] = good
    return output
