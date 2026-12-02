"""Our geometry controller, using unmodified SADGS statistics and CUDA.

Boundary contraction and the anchor-MLP training targets are our adaptations,
not claims that SADGS itself implements anchor allocation or coarse replacement.
"""
import hashlib
import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from utils.sadgs_source import (build_rotation, get_multiscale_structure_tensor_v1,
                               update_freq_stats_online)


@torch.no_grad()
def conservative_anchor_mask(camera, pc, scaling_modifier=1.):
    """Bound decoded centers and projected covariance before the MLP/CLCA pass.

Sigmoid scales are bounded by the anchor's learned base scales. The trace
bound includes the rasterizer's clamped perspective Jacobian and blur floor.
This avoids including the entire off-screen scene in CLCA layer means.
"""
    selected = pc._anchor_mask.nonzero(as_tuple=True)[0]
    mask = pc._anchor_mask.clone()
    if not len(selected):
        return mask
    anchors = pc.get_anchor[selected]
    scale = pc.get_scaling[selected]
    offsets = pc._offset[selected] * scale[:, None, :3]
    radius2 = offsets.square().sum(-1).amax(-1)
    state = getattr(pc, 'geometry', None)
    if state is not None and state.active:
        d = state.data
        edge = d['valid'][selected] & (d['views'][selected] >= state.cfg.min_views)
        edge &= d['edge'][selected] > state.cfg.edge_threshold
        slab = d['bounds'][selected].abs().amax(-1).square()
        radius2 += torch.where(edge[:, None] & (d['view_weight'][selected] > 0), slab, 0).sum(-1)
    radius = radius2.sqrt()
    centers = torch.cat((anchors, torch.ones_like(anchors[:, :1])), -1) @ camera.world_view_transform
    zlo = (centers[:, 2] - radius).clamp_min(1e-6)
    zhi = (centers[:, 2] + radius).clamp_min(1e-6)
    tanx, tany = math.tan(camera.FoVx / 2), math.tan(camera.FoVy / 2)
    fx, fy = camera.image_width / (2*tanx), camera.image_height / (2*tany)
    sigma = scale[:, 3:].amax(-1) * scaling_modifier
    trace = (sigma/zlo).square() * (fx*fx*(1+(1.3*tanx)**2) + fy*fy*(1+(1.3*tany)**2)) + .6
    margin = 3*trace.sqrt() + 32  # Include partial raster tiles at image borders.
    intersects = torch.ones(len(selected), dtype=torch.bool, device=anchors.device)
    for axis, focal, size in ((0, fx, camera.image_width), (1, fy, camera.image_height)):
        low = centers[:, axis] - radius
        high = centers[:, axis] + radius
        pixel_low = focal * torch.minimum(low/zlo, low/zhi) + (size-1)/2
        pixel_high = focal * torch.maximum(high/zlo, high/zhi) + (size-1)/2
        intersects &= (pixel_low <= size + margin) & (pixel_high >= -margin)
    intersects |= centers[:, 2] <= radius
    intersects &= centers[:, 2] + radius > 0
    mask[selected] = intersects
    return mask


def restrict_direction(scales, axes, direction, half_width):
    """Contract the diagonal covariance until its exact 3-sigma extent fits.

The monotone upper endpoint remains feasible throughout bisection. Axes
orthogonal to the constraint are unchanged, unlike uniform radius scaling.
"""
    projection = torch.einsum('nij,ni->nj', axes, direction).square()
    budget = (half_width.clamp_min(1e-8) / 3).square()
    variance = (scales.square() * projection).sum(-1)
    low = torch.zeros_like(variance)
    high = ((3*scales.square()*projection/budget[:, None].clamp_min(1e-20)-1).clamp_min(0)
            / projection.clamp_min(1e-20)).amax(-1)
    for _ in range(14):
        middle = (low + high) * .5
        candidate = (scales.square() * projection / (1 + middle[:, None] * projection)).sum(-1)
        excessive = candidate > budget
        low = torch.where(excessive, middle, low)
        high = torch.where(excessive, high, middle)
    restricted = scales / torch.sqrt(1 + high[:, None] * projection)
    return torch.where((variance > budget)[:, None], restricted, scales)


def shape_generation(pc, xyz, scales, rotations, visible, selection):
    state, cfg = pc.geometry, pc.geometry.cfg
    d = state.data
    ids = visible.nonzero(as_tuple=True)[0].repeat_interleave(pc.n_offsets)[selection]
    slots = torch.arange(pc.n_offsets, device=xyz.device).repeat(int(visible.sum()))[selection]
    reliable = d['valid'][ids] & (d['views'][ids] >= cfg.min_views)
    progress = 1. if state.inference_only else min(max(
        (state.last_update - cfg.shape_warmup) / cfg.shape_ramp, 0.), 1.)
    original = scales
    edges = reliable & (d['edge'][ids] > cfg.edge_threshold)
    if cfg.boundary and progress > 0:
        index = edges.nonzero(as_tuple=True)[0]
        restricted = scales[index]
        axes = build_rotation(rotations[index])
        offset = xyz[index] - pc.get_anchor[ids[index]]
        for view in range(cfg.views if len(index) else 0):
            direction = d['direction'][ids[index], view]
            position = (offset * direction).sum(-1)
            low, high = d['bounds'][ids[index], view].unbind(-1)
            half_width = torch.minimum(position - low, high - position).clamp_min(1e-8)
            candidate = restrict_direction(restricted, axes, direction, half_width)
            use = d['view_weight'][ids[index], view] > 0
            restricted = torch.where(use[:, None], candidate, restricted)
        scales = scales.index_copy(0, index, original[index] + progress * (restricted - original[index]))
    loss = scales.new_zeros(())
    flat_count = 0
    expanded = 0
    if cfg.flat and pc.mlp_color.training and not state.inference_only and progress > 0:
        target = d['scale_target'][ids, slots]
        weights = d['scale_weight'][ids, slots]
        active = (weights.sum(-1) > 0) & reliable
        flat_count = int(active.sum())
        if active.any():
            predicted = original[active].clamp_min(1e-8)
            desired = target[active].clamp_min(1e-8)
            w = weights[active]
            reference = d['scale_reference'][ids[active], slots[active]]
            expanded = int(((predicted.detach() > reference * 1.01) & (desired > reference * 1.02)).sum())
            size_loss = ((predicted.log() - desired.log()).square() * w).sum() / w.sum().clamp_min(1)
            smallest = predicted.argmin(-1)
            normals = build_rotation(rotations[active]).gather(2, smallest[:, None, None].expand(-1, 3, 1)).squeeze(-1)
            alignment = 1 - (normals * d['normal'][ids[active]]).sum(-1).square().clamp(0, 1)
            loss = cfg.flat_weight * progress * (size_loss + .1 * alignment.mean())
    if pc.mlp_color.training and torch.is_grad_enabled():
        pc._shape_loss = loss
        pc._shape_metrics = dict(
            decoded=len(scales), edge_candidates=int(edges.sum()), flat_candidates=flat_count,
            expanded_axes=expanded,
            contracted=int((scales.detach() < original.detach() * .999).any(-1).sum()),
            scale_ratio=float((scales.detach() / original.detach().clamp_min(1e-8)).mean()) if len(scales) else 1.,
            flat_loss=float(loss.detach()), progress=progress)
    return scales


@torch.no_grad()
def sad_raster_statistics(camera, decoded, structure_tensor):
    """Actual upstream 2D covariance, pixel means, depth and max transmittance."""
    from diff_gaussian_rasterization_structgs import GaussianRasterizationSettings, GaussianRasterizer
    xyz, color, opacity, scales, rotations = decoded[:5]
    settings = GaussianRasterizationSettings(
        image_height=camera.image_height, image_width=camera.image_width,
        tanfovx=math.tan(camera.FoVx / 2), tanfovy=math.tan(camera.FoVy / 2),
        bg=xyz.new_zeros(3), scale_modifier=1., viewmatrix=camera.world_view_transform,
        projmatrix=camera.full_proj_transform, sh_degree=0, campos=camera.camera_center,
        mult=.7, prefiltered=False, debug=False, get_flag=False,
        metric_map=torch.zeros(camera.image_height * camera.image_width, dtype=torch.int32, device=xyz.device),
        compute_extra=False)
    result = GaussianRasterizer(settings)(
        means3D=xyz.contiguous(), means2D=xyz.new_zeros((len(xyz), 4)),
        colors_precomp=color.contiguous(), opacities=opacity.contiguous(),
        scales=scales.contiguous(), rotations=rotations.contiguous())
    proxy = SimpleNamespace(get_opacity=opacity, get_scaling=scales, get_rotation=rotations)
    for name in ('accum_eta', 'accum_view_count', 'accum_weights_valid',
                 'eta_high_count', 'eta_mid_count', 'eta_low_count'):
        setattr(proxy, name, xyz.new_zeros(len(xyz)))
    for name in ('max_eta_3ch', 'eta_high_sum_3ch', 'eta_mid_sum_3ch'):
        setattr(proxy, name, xyz.new_zeros((len(xyz), 3)))
    camera_adapter = SimpleNamespace(
        focal_x=camera.image_width / (2 * math.tan(camera.FoVx / 2)),
        focal_y=camera.image_height / (2 * math.tan(camera.FoVy / 2)),
        image_width=camera.image_width, image_height=camera.image_height,
        world_view_transform=camera.world_view_transform, image_name=camera.image_name)
    update_freq_stats_online(camera_adapter, proxy, result[3], result[1] > 0,
        {camera.image_name: structure_tensor}, viewspace_point_tensor=None,
        grad_threshold=None, transmittance_threshold=0., opacity_threshold=.05,
        eta_compute_mode='wavelength')
    return proxy, result[3]


@torch.no_grad()
def update_scale_targets(scene, pipe, background, iteration, ids, cameras):
    """Bounded training targets; does not replace the RGB rendering backend."""
    from gaussian_renderer import generate_neural_gaussians, prefilter_voxel
    pc, state = scene.gaussians, scene.gaussians.geometry
    cfg, d = state.cfg, state.data
    if not cfg.flat or iteration < cfg.shape_warmup:
        return {}
    count, slots = len(ids), pc.n_offsets
    lookup = torch.full((len(pc.get_anchor),), -1, device=ids.device, dtype=torch.long)
    lookup[ids] = torch.arange(count, device=ids.device)
    eta = background.new_zeros((count, slots, 3))
    observations = background.new_zeros((count, slots))
    target = background.new_full((count, slots, 3), float('inf'))
    current = background.new_zeros((count, slots, 3))
    normal_overlap = background.new_zeros((count, slots, 3))
    was_training = pc.mlp_color.training
    pc.eval()
    try:
        for camera in cameras:
            pc.set_anchor_mask(camera.camera_center, iteration, camera.resolution_scale)
            visible = prefilter_voxel(camera, pc, pipe, background)
            decoded = generate_neural_gaussians(camera, pc, visible, return_aux=True)
            xyz, _, opacity, scales, rotations, _, selected = decoded
            if not len(xyz):
                continue
            # Preserve training RNG while retaining the upstream jitter sampler.
            digest = hashlib.sha256((camera.image_name + ':' + str(iteration)).encode()).digest()
            with torch.random.fork_rng(devices=[xyz.device.index]):
                torch.manual_seed(int.from_bytes(digest[:4], 'little'))
                tensor = get_multiscale_structure_tensor_v1(camera.original_image.to(xyz.device)[None], levels=4)
                stats, _ = sad_raster_statistics(camera, decoded, tensor)
            global_ids = visible.nonzero(as_tuple=True)[0].repeat_interleave(slots)[selected]
            slot_ids = torch.arange(slots, device=ids.device).repeat(int(visible.sum()))[selected]
            local_ids = lookup[global_ids]
            valid = (local_ids >= 0) & (stats.accum_view_count > 0)
            a, k = local_ids[valid], slot_ids[valid]
            frequency = stats.max_eta_3ch[valid]
            eta[a, k] = torch.maximum(eta[a, k], frequency)
            observations[a, k] += 1
            s = scales[valid]
            # Upstream wavelength eta is linear in scale, not a squared energy.
            frequency_limit = .8 * s / frequency.clamp_min(1e-5)
            target[a, k] = torch.minimum(target[a, k], torch.minimum(s * cfg.flat_gain, frequency_limit))
            current[a, k] += s
            normal = d['normal'][global_ids[valid]]
            rotation = build_rotation(rotations[valid])
            normal_overlap[a, k] += torch.einsum('nij,ni->nj', rotation, normal).square()
    finally:
        pc.train() if was_training else pc.eval()
    observations_safe = observations.clamp_min(1)
    current /= observations_safe[..., None]
    normal_overlap /= observations_safe[..., None]
    reliable = d['valid'][ids] & d['fit_valid'][ids] & (d['views'][ids] >= cfg.min_views)
    flat = reliable & (d['curvature'][ids] <= cfg.flat_curvature) & (d['edge'][ids] <= cfg.edge_threshold)
    eligible = flat[:, None] & (observations >= cfg.min_views) & (eta.amax(-1) <= cfg.flat_eta)
    diagnostics = dict(quadric_anchors=int(reliable.sum()), flat_geometry_anchors=int(flat.sum()),
                       low_eta_slots=int(((observations >= cfg.min_views) & (eta.amax(-1) <= cfg.flat_eta)).sum()),
                       flat_low_eta_slots=int(eligible.sum()))
    tangent = normal_overlap < .25
    radius = d['radius'][ids, None, None]
    target = torch.minimum(target, radius / 3)
    target = torch.where(tangent, target, torch.minimum(current, radius * cfg.normal_fraction / 3))
    increase = tangent & (target > current * 1.02)
    eligible &= increase.any(-1) & torch.isfinite(target).all(-1)
    d['scale_target'][ids] = torch.where(eligible[..., None], target, torch.zeros_like(target))
    d['scale_reference'][ids] = torch.where(eligible[..., None], current, torch.zeros_like(current))
    d['scale_weight'][ids] = eligible[..., None].expand(-1, -1, 3).to(target.dtype)
    d['spectral_low'][ids] = eligible
    return dict(sad_observed_slots=int((observations >= cfg.min_views).sum()),
                flat_target_slots=int(eligible.sum()), flat_target_anchors=int(eligible.any(-1).sum()), **diagnostics)
