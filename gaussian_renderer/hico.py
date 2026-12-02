"""Single-camera adapter for HiCo's original differentiable geometry renderer."""
import math

import torch
import torch.nn.functional as F

from utils.hico_dngc import normal_from_depth_image, quaternion_to_matrix


def geometry_inputs(camera, xyz, scaling, rotation):
    # From official render_final; variable names adapted to one camera.
    rotation_matrices = quaternion_to_matrix(F.normalize(rotation, p=2, dim=-1))
    smallest_axis_idx = torch.exp(scaling).min(dim=-1)[1][..., None, None].expand(-1, 3, -1)
    normal_global = rotation_matrices.gather(2, smallest_axis_idx).squeeze(dim=2)
    gaussian_to_cam_global = camera.camera_center - xyz
    neg_mask = (normal_global * gaussian_to_cam_global).sum(-1) < 0.0
    normal_global[neg_mask] = -normal_global[neg_mask]
    local_normal = normal_global @ camera.world_view_transform[:3, :3]
    pts_in_cam = xyz @ camera.world_view_transform[:3, :3] + camera.world_view_transform[3, :3]
    local_distance = (local_normal * pts_in_cam).sum(-1).abs()
    all_map = torch.zeros((xyz.shape[0], 5), device=xyz.device, dtype=xyz.dtype)
    all_map[:, :3] = local_normal
    all_map[:, 3] = 1.0
    all_map[:, 4] = local_distance
    return all_map


def rasterize_geometry(camera, xyz, color, opacity, scaling, rotation, masks, background,
                       retain_grad=False):
    from hico_diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

    width, height = int(camera.image_width), int(camera.image_height)
    settings = GaussianRasterizationSettings(
        image_height=height, image_width=width,
        tanfovx=math.tan(camera.FoVx * .5), tanfovy=math.tan(camera.FoVy * .5),
        bg=background, scale_modifier=1., viewmatrix=camera.world_view_transform,
        projmatrix=camera.full_proj_transform, sh_degree=0, campos=camera.camera_center,
        prefiltered=False, render_geo=True, debug=False)
    rasterizer = GaussianRasterizer(settings)
    cuda_args = dict(mode='train', world_size='1', global_rank='0', local_rank='0',
        mp_world_size='1', mp_rank='0', log_folder='', log_interval='1000', iteration='0',
        zhx_debug='False', zhx_time='False', avoid_pixel_all2all=False, stats_collector={})
    if len(xyz) < 10:
        # The official render_final omits geometry for undersized local sets.
        return None
    means2d, _, conic, radii, depths = rasterizer.preprocess_gaussians(
        means3D=xyz, scales=scaling, rotations=rotation, shs=color,
        opacities=opacity * masks[:, None], cuda_args=cuda_args)
    if retain_grad and means2d.requires_grad:
        means2d.retain_grad()
    all_map = geometry_inputs(camera, xyz, scaling, rotation)
    means2d_abs = torch.zeros_like(xyz, requires_grad=torch.is_grad_enabled()) + 0
    tiles = torch.ones(((height + 15)//16, (width + 15)//16), dtype=torch.bool, device=xyz.device)
    rgb, _, _, _, _, maps, depth = rasterizer.render_gaussians(
        means2D=means2d, means2D_abs=means2d_abs, conic_opacity=conic, rgb=color,
        all_map=all_map, depths=depths, radii=radii, compute_locally=tiles,
        extended_compute_locally=tiles, cuda_args=cuda_args)
    intrinsic = xyz.new_tensor([[width/(2*math.tan(camera.FoVx/2)), 0, width/2],
                                [0, height/(2*math.tan(camera.FoVy/2)), height/2], [0, 0, 1]])
    normal = normal_from_depth_image(depth.squeeze(0), intrinsic, camera.world_view_transform.T)
    return dict(render=rgb, rendered_normal=maps[:3], rendered_alpha=maps[3:4],
                rendered_distance=maps[4:5], plane_depth=depth,
                depth_normal=normal.permute(2, 0, 1)*maps[3:4].detach(),
                viewspace_points=means2d, radii=radii)


@torch.no_grad()
def merge_screen_statistics(package):
    """Combine RGB and DNGC screen gradients after backward, for density stats only."""
    geometry = package.get('dngc')
    if geometry is None:
        return
    main, extra = package['viewspace_points'], geometry['viewspace_points']
    if extra.grad is None:
        raise RuntimeError('DNGC screen gradient is disconnected')
    if main.grad is None:
        raise RuntimeError('RGB screen gradient was not retained')
    # HiCo returns NDC gradients; Urban returns pixel gradients.
    addition = extra.grad / package['gradient_scale']
    main.grad.add_(addition.reshape_as(main.grad))
