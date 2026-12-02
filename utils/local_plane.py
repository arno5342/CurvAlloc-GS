"""CPU PCA of depth-map neighborhoods, in camera coordinates (inference only)."""
import math
import os
import numpy as np
from PIL import Image


def fit_local_plane(points, camera_center=None):
    """Fit n dot p + d = 0; return normal, d, centroid, RMS distance."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('points must have shape [N,3]')
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 3:
        raise ValueError('At least three finite points required')
    center = points.mean(axis=0)
    delta = points - center
    values, vectors = np.linalg.eigh(delta.T @ delta / len(points))
    if values[2] <= 0 or values[1] <= 1e-8 * values[2]:
        raise ValueError('Coincident or collinear neighborhood')
    normal = vectors[:, 0]
    if camera_center is not None and normal @ (np.asarray(camera_center) - center) < 0:
        normal = -normal
    return normal, float(-normal @ center), center, float(np.sqrt(max(values[0], 0)))


def estimate_local_planes(depth, fx, fy, cx, cy, alpha=None, window_size=5,
                          min_alpha=0.5, depth_threshold=0.05,
                          min_points=6, chunk_size=1024, weighted=False,
                          robust_iters=0, max_eigen_ratio=None,
                          max_relative_rms=None, query_stride=1):
    """Backproject camera-Z depth and fit one PCA plane per valid pixel.

    Only neighbors within depth_threshold * center_depth are included.
    Boundary pixels use available neighbors. Normals face the camera origin.
    All maps use camera coordinates; invalid results are zero with mask=False.
    Chunks bound temporary neighborhood memory independently of image size.
    """
    depth = np.asarray(depth, dtype=np.float64)
    if depth.ndim != 2:
        raise ValueError('depth must have shape [H,W]')
    if window_size < 3 or window_size % 2 != 1:
        raise ValueError('window_size must be odd and at least 3')
    if not (3 <= min_points <= window_size ** 2) or chunk_size < 1:
        raise ValueError('Invalid min_points or chunk_size')
    if not np.isfinite([fx, fy, cx, cy, min_alpha, depth_threshold]).all():
        raise ValueError('Parameters must be finite')
    if fx <= 0 or fy <= 0 or not 0 <= min_alpha <= 1 or depth_threshold <= 0:
        raise ValueError('Invalid focal length, alpha or depth threshold')
    if not isinstance(robust_iters, int) or robust_iters < 0 or not isinstance(query_stride, int) or query_stride < 1:
        raise ValueError('robust_iters must be nonnegative; query_stride must be positive integers')
    for threshold in (max_eigen_ratio, max_relative_rms):
        if threshold is not None and (not np.isfinite(threshold) or threshold <= 0):
            raise ValueError('Confidence thresholds must be finite and positive')
    h, w = depth.shape
    valid = np.isfinite(depth) & (depth > 0)
    if alpha is not None:
        alpha = np.asarray(alpha)
        if alpha.shape != depth.shape:
            raise ValueError('alpha shape must match depth')
        valid &= np.isfinite(alpha) & (alpha >= min_alpha)
    safe_depth = np.where(valid, depth, 0)
    yy, xx = np.indices((h, w))
    points = np.stack(((xx - cx) * safe_depth / fx,
                       (yy - cy) * safe_depth / fy, safe_depth), axis=-1)
    output = dict(normals=np.zeros((h, w, 3), np.float32),
                  offsets=np.zeros((h, w), np.float32),
                  rms=np.zeros((h, w), np.float32),
                  curvature=np.zeros((h, w), np.float32),
                  eigen_ratio=np.zeros((h, w), np.float32),
                  relative_rms=np.zeros((h, w), np.float32),
                  effective_count=np.zeros((h, w), np.float32),
                  candidate_mask=np.zeros((h, w), bool),
                  valid_mask=np.zeros((h, w), bool),
                  neighbor_count=np.zeros((h, w), np.int32))
    sampled = np.zeros((h,w), bool)
    sampled[::query_stride, ::query_stride] = True
    centers = np.flatnonzero(valid & sampled)
    radius = window_size // 2
    dy, dx = np.mgrid[-radius:radius+1, -radius:radius+1]
    dy, dx = dy.ravel(), dx.ravel()
    spatial = np.exp(-(dx*dx + dy*dy) / (2 * (window_size / 3.)**2))
    for start in range(0, len(centers), chunk_size):
        ids = centers[start:start + chunk_size]
        y, x = np.unravel_index(ids, (h, w))
        ny, nx = y[:, None] + dy, x[:, None] + dx
        inside = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        ny, nx = ny.clip(0, h - 1), nx.clip(0, w - 1)
        keep = inside & valid[ny, nx]
        keep &= np.abs(safe_depth[ny, nx] - depth[y, x, None]) <= depth_threshold * depth[y, x, None]
        count = keep.sum(axis=1)
        # Center on the query point before summation to reduce cancellation.
        delta = points[ny, nx] - points[y, x, None, :]
        delta = np.where(keep[..., None], delta, 0)
        weights = keep.astype(np.float64)
        if weighted:
            dz = (safe_depth[ny,nx] - depth[y,x,None]) / (depth_threshold * depth[y,x,None] / 2)
            weights *= spatial * np.exp(-.5 * dz**2)
            if alpha is not None:
                weights *= np.where(keep, np.clip(alpha[ny,nx],0,1), 0)
        base_weights = weights.copy()
        for iteration in range(robust_iters + 1):
            total = np.maximum(weights.sum(axis=1), 1e-30)
            mean = (weights[...,None] * delta).sum(axis=1) / total[:,None]
            centered = np.where(keep[..., None], delta - mean[:, None, :], 0)
            cov = np.einsum('nk,nki,nkj->nij', weights, centered, centered) / total[:,None,None]
            values, vectors = np.linalg.eigh(cov)
            if iteration < robust_iters:
                residual = np.abs(np.einsum('nki,ni->nk', centered, vectors[:,:,0]))
                # Huber IRLS, robust MAD-like scale with a pixel-footprint floor.
                scale = np.nanmedian(np.where(keep, residual, np.nan), axis=1) * 1.4826
                scale = np.maximum(scale, depth[y,x] / max(fx,fy) * .01)
                weights = base_weights * np.minimum(1., 1.345 * scale[:,None] / np.maximum(residual,1e-30))
        effective = total**2 / np.maximum((weights**2).sum(axis=1),1e-30)
        good = (count >= min_points) & (effective >= min_points - 1e-6) & (values[:, 2] > 0) & (values[:, 1] > 1e-8 * values[:, 2])
        ratio = np.maximum(values[:,0],0) / np.maximum(values[:,1],1e-30)
        relative = np.sqrt(np.maximum(values[:,0],0) / np.maximum(values[:,1]+values[:,2],1e-30))
        output['candidate_mask'][y,x] = good
        output['eigen_ratio'][y,x] = ratio
        output['relative_rms'][y,x] = relative
        output['effective_count'][y,x] = effective
        if max_eigen_ratio is not None:
            good &= ratio <= max_eigen_ratio
        if max_relative_rms is not None:
            good &= relative <= max_relative_rms
        normal = vectors[:, :, 0]
        centroid = points[y, x] + mean
        facing = np.einsum('ni,ni->n', normal, centroid)
        # At grazing incidence the camera-facing sign is numerically ambiguous.
        # Use a deterministic dominant-component sign in this tiny angular band.
        grazing = np.abs(facing) <= 1e-5 * np.linalg.norm(centroid, axis=1)
        dominant = normal[np.arange(len(normal)), np.abs(normal).argmax(axis=1)]
        flip = np.where(grazing, dominant < 0, facing > 0)
        normal[flip] *= -1
        offset = -np.einsum('ni,ni->n', normal, centroid)
        gy, gx = y[good], x[good]
        output['normals'][gy, gx] = normal[good]
        output['offsets'][gy, gx] = offset[good]
        output['rms'][gy, gx] = np.sqrt(np.maximum(values[good, 0], 0))
        output['curvature'][gy, gx] = np.maximum(values[good, 0], 0) / values[good].sum(axis=1)
        output['valid_mask'][gy, gx] = True
        output['neighbor_count'][y, x] = count
    return output


def save_plane_outputs(package, camera, output_dir, stem, backend="cuda", **options):
    """Use this renderer's centered FoV camera and exact raster pixel centers."""
    depth = package['depth'].detach().squeeze(0)
    alpha = package['alpha'].detach().squeeze(0)
    h, w = depth.shape
    if (h, w) != (camera.image_height, camera.image_width):
        raise ValueError('Camera dimensions must match depth')
    fx = w / (2 * math.tan(camera.FoVx / 2))
    fy = h / (2 * math.tan(camera.FoVy / 2))
    cx, cy = (w - 1) / 2, (h - 1) / 2
    if backend == 'cuda':
        from utils.local_plane_gpu import estimate_local_planes_gpu
        result = estimate_local_planes_gpu(depth, fx, fy, cx, cy, alpha=alpha, **options)
        result = {key: value.cpu().numpy() for key, value in result.items()}
    elif backend == 'cpu':
        result = estimate_local_planes(depth.cpu().numpy(), fx, fy, cx, cy,
                                       alpha=alpha.cpu().numpy(), **options)
    else:
        raise ValueError('backend must be cuda or cpu')
    for folder in ('planes', 'normal_vis'):
        os.makedirs(os.path.join(output_dir, folder), exist_ok=True)
    np.savez_compressed(os.path.join(output_dir, 'planes', stem + '.npz'),
                        **result, intrinsics=np.array([fx, fy, cx, cy]),
                        world_view_transform=camera.world_view_transform.detach().cpu().numpy())
    preview = ((result['normals'] + 1) * 127.5).clip(0, 255).astype(np.uint8)
    preview[~result['valid_mask']] = 0
    Image.fromarray(preview).save(os.path.join(output_dir, 'normal_vis', stem + '.png'))
    return result
