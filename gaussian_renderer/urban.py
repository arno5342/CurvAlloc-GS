"""Interface adapter for Urban-GS masked gsplat; see the dependency's UPSTREAM.txt."""
import inspect
import math

import torch


def rasterize_urban(camera, xyz, color, opacity, scaling, rotation, masks,
                    background, retain_grad=False, geometry_depth=False):
    from gsplat import rasterization

    if 'gs_masks' not in inspect.signature(rasterization).parameters:
        raise RuntimeError('Install submodules/gsplat-urbangs, not the standard gsplat package')
    width, height = int(camera.image_width), int(camera.image_height)
    # gsplat samples pixels at x+.5; this matches native ndc2Pix's -.5 shift.
    intrinsic = xyz.new_tensor([[width / (2*math.tan(camera.FoVx/2)), 0, width/2],
                                [0, height / (2*math.tan(camera.FoVy/2)), height/2],
                                [0, 0, 1]])
    if len(xyz):
        colors, alphas, info = rasterization(
            means=xyz, quats=rotation, scales=scaling, opacities=opacity.flatten(),
            colors=color, viewmats=camera.world_view_transform.T[None], Ks=intrinsic[None],
            width=width, height=height, gs_masks=masks,
            backgrounds=background[None], packed=False, sh_degree=None,
            rasterize_mode='classic', render_mode='RGB+ED' if geometry_depth else 'RGB')
        means2d = info['means2d']
        if retain_grad and means2d.requires_grad:
            means2d.retain_grad()
        package = {'render': colors[0, ..., :3].permute(2, 0, 1),
                   'viewspace_points': means2d, 'radii': info['radii'].reshape(-1),
                   'pixels_num': info['pixels'].reshape(-1, 1),
                   'weights_scaled': info['weights_scaled'].reshape(-1, 1)}
        if geometry_depth:
            alpha = alphas[0].permute(2, 0, 1).detach()
            depth = colors[0, ..., 3:4].permute(2, 0, 1).detach()
            package.update(alpha=alpha, depth=torch.where(alpha > 1e-6, depth, torch.zeros_like(depth)))
    else:
        # The CUDA kernels cannot launch an empty grid. Keep a zero-gradient graph.
        means2d = xyz.new_empty((1, 0, 2), requires_grad=torch.is_grad_enabled())
        zero = (xyz.sum()+color.sum()+opacity.sum()+scaling.sum()+rotation.sum()+masks.sum()+means2d.sum())*0
        package = {'render': background[:, None, None].expand(3, height, width)+zero,
                   'viewspace_points': means2d, 'radii': xyz.new_empty(0, dtype=torch.int32),
                   'pixels_num': xyz.new_empty((0, 1), dtype=torch.int32),
                   'weights_scaled': xyz.new_empty((0, 1), dtype=torch.int32)}
        if geometry_depth:
            package.update(alpha=xyz.new_zeros((1, height, width)), depth=xyz.new_zeros((1, height, width)))
    package['visibility_filter'] = package['radii'] > 0
    # Convert retained pixel-coordinate gradients at statistics time, not in backward.
    package['gradient_scale'] = xyz.new_tensor([width/2, height/2])
    return package
