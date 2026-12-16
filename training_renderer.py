#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import torch
from einops import repeat

import math
from rasterizer_log.diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel


def build_rotation(r):
    norm = torch.sqrt(
        r[:, 0] * r[:, 0] + r[:, 1] * r[:, 1] + r[:, 2] * r[:, 2] + r[:, 3] * r[:, 3]
    )

    q = r / norm[:, None]

    R = torch.zeros((q.size(0), 3, 3), device="cuda")

    r = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]

    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - r * z)
    R[:, 0, 2] = 2 * (x * z + r * y)
    R[:, 1, 0] = 2 * (x * y + r * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - r * x)
    R[:, 2, 0] = 2 * (x * z - r * y)
    R[:, 2, 1] = 2 * (y * z + r * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


import os


def generate_neural_gaussians(
    viewpoint_camera,
    pc: GaussianModel,
    visible_mask=None,
    is_training=False,
    ape_code=-1,
):
    ## view frustum filtering for acceleration
    if visible_mask is None:
        visible_mask = torch.ones(
            pc.get_anchor.shape[0], dtype=torch.bool, device=pc.get_anchor.device
        )

    visible_indices = visible_mask.nonzero(as_tuple=True)[0]
    anchor = pc.get_anchor.index_select(0, visible_indices)
    feat = pc.get_anchor_feat.index_select(0, visible_indices)
    level = pc.get_level.index_select(0, visible_indices)
    grid_offsets = pc._offset.index_select(0, visible_indices)
    grid_scaling = pc.get_scaling.index_select(0, visible_indices)

    ## get view properties for anchor
    ob_view = anchor - viewpoint_camera.camera_center
    # dist
    ob_dist = ob_view.norm(dim=1, keepdim=True)
    # view
    ob_view = ob_view / ob_dist

    ## view-adaptive feature
    if pc.use_feat_bank:
        if pc.add_level:
            cat_view = torch.cat([ob_view, level], dim=1)
        else:
            cat_view = ob_view

        bank_weight = pc.get_featurebank_mlp(cat_view).unsqueeze(dim=1)  # [n, 1, 3]

        ## multi-resolution feat
        feat = feat.unsqueeze(dim=-1)
        feat = (
            feat[:, ::4, :1].repeat([1, 4, 1]) * bank_weight[:, :, :1]
            + feat[:, ::2, :1].repeat([1, 2, 1]) * bank_weight[:, :, 1:2]
            + feat[:, ::1, :1] * bank_weight[:, :, 2:]
        )
        feat = feat.squeeze(dim=-1)  # [n, c]

    if pc.add_level:
        cat_local_view = torch.cat(
            [feat, ob_view, ob_dist, level], dim=1
        )  # [N, c+3+1+1]
        cat_local_view_wodist = torch.cat([feat, ob_view, level], dim=1)  # [N, c+3+1]
    else:
        cat_local_view = torch.cat([feat, ob_view, ob_dist], dim=1)  # [N, c+3+1]
        cat_local_view_wodist = torch.cat([feat, ob_view], dim=1)  # [N, c+3]

    if pc.appearance_dim > 0:
        if is_training or ape_code < 0:
            camera_indicies = (
                torch.ones_like(
                    cat_local_view[:, 0], dtype=torch.long, device=ob_dist.device
                )
                * viewpoint_camera.uid
            )
            appearance = pc.get_appearance(camera_indicies)
        else:
            camera_indicies = (
                torch.ones_like(
                    cat_local_view[:, 0], dtype=torch.long, device=ob_dist.device
                )
                * ape_code[0]
            )
            appearance = pc.get_appearance(camera_indicies)

    # get offset's opacity
    if pc.add_opacity_dist:
        neural_opacity = pc.get_opacity_mlp(cat_local_view)  # [N, k]
    else:
        neural_opacity = pc.get_opacity_mlp(cat_local_view_wodist)

    if pc.dist2level == "progressive":
        prog = pc._prog_ratio[visible_mask]
        transition_mask = pc.transition_mask[visible_mask]
        prog[~transition_mask] = 1.0
        neural_opacity = neural_opacity * prog

    # opacity mask generation
    neural_opacity = neural_opacity.reshape([-1, 1])
    mask = neural_opacity > 0.0
    mask = mask.view(-1)

    # select opacity
    offset_indices = mask.nonzero(as_tuple=True)[0]
    opacity = neural_opacity.index_select(0, offset_indices)

    # get offset's color
    if pc.appearance_dim > 0:
        if pc.add_color_dist:
            color = pc.get_color_mlp(torch.cat([cat_local_view, appearance], dim=1))
        else:
            color = pc.get_color_mlp(
                torch.cat([cat_local_view_wodist, appearance], dim=1)
            )
    else:
        if pc.add_color_dist:
            color = pc.get_color_mlp(cat_local_view)
        else:
            color = pc.get_color_mlp(cat_local_view_wodist)
    color = color.reshape([anchor.shape[0] * pc.n_offsets, 3])  # [mask]

    # get offset's cov
    if pc.add_cov_dist:
        scale_rot = pc.get_cov_mlp(cat_local_view)
    else:
        scale_rot = pc.get_cov_mlp(cat_local_view_wodist)
    scale_rot = scale_rot.reshape([anchor.shape[0] * pc.n_offsets, 6])  # [mask]

    # offsets
    offsets = grid_offsets.view([-1, 3])  # [mask]

    # combine for parallel masking
    concatenated = torch.cat([grid_scaling, anchor], dim=-1)
    concatenated_repeated = repeat(concatenated, "n (c) -> (n k) (c)", k=pc.n_offsets)
    concatenated_all = torch.cat(
        [concatenated_repeated, color, scale_rot, offsets], dim=-1
    )
    masked = concatenated_all.index_select(0, offset_indices)
    scaling_repeat, repeat_anchor, color, scale_rot, offsets = masked.split(
        [5, 3, 3, 6, 3], dim=-1
    )

    # post-process cov
    scaling = scaling_repeat[:, 3:] * torch.sigmoid(
        scale_rot[:, :2]
    )  # * (1+torch.sigmoid(repeat_dist))
    rot = pc.rotation_activation(scale_rot[:, 2:6])

    # post-process offsets to get centers for gaussians
    offsets = offsets * scaling_repeat[:, :3]
    xyz = repeat_anchor + offsets

    if is_training:
        return xyz, color, opacity, scaling, rot, neural_opacity, mask
    else:
        return xyz, color, opacity, scaling, rot


def decode_selected(head, features, indices, offsets, channels):
    return (
        head(features)
        .reshape(features.size(0) * offsets, channels)
        .index_select(0, indices)
    )


def generate_selected(
    viewpoint_camera,
    pc: GaussianModel,
    visible_mask=None,
    is_training=False,
    ape_code=-1,
):
    ## view frustum filtering for acceleration
    if visible_mask is None:
        visible_mask = torch.ones(
            pc.get_anchor.shape[0], dtype=torch.bool, device=pc.get_anchor.device
        )

    indices = visible_mask.nonzero(as_tuple=True)[0]
    anchor = pc.get_anchor.index_select(0, indices)
    feat = pc.get_anchor_feat.index_select(0, indices)
    level = pc.get_level.index_select(0, indices)
    grid_offsets = pc._offset.index_select(0, indices)
    grid_scaling = pc.get_scaling.index_select(0, indices)

    ## get view properties for anchor
    ob_view = anchor - viewpoint_camera.camera_center
    # dist
    ob_dist = ob_view.norm(dim=1, keepdim=True)
    # view
    ob_view = ob_view / ob_dist

    ## view-adaptive feature
    if pc.use_feat_bank:
        if pc.add_level:
            cat_view = torch.cat([ob_view, level], dim=1)
        else:
            cat_view = ob_view

        bank_weight = pc.get_featurebank_mlp(cat_view).unsqueeze(dim=1)  # [n, 1, 3]

        ## multi-resolution feat
        feat = feat.unsqueeze(dim=-1)
        feat = (
            feat[:, ::4, :1].repeat([1, 4, 1]) * bank_weight[:, :, :1]
            + feat[:, ::2, :1].repeat([1, 2, 1]) * bank_weight[:, :, 1:2]
            + feat[:, ::1, :1] * bank_weight[:, :, 2:]
        )
        feat = feat.squeeze(dim=-1)  # [n, c]

    if pc.add_level:
        cat_local_view = torch.cat(
            [feat, ob_view, ob_dist, level], dim=1
        )  # [N, c+3+1+1]
        cat_local_view_wodist = torch.cat([feat, ob_view, level], dim=1)  # [N, c+3+1]
    else:
        cat_local_view = torch.cat([feat, ob_view, ob_dist], dim=1)  # [N, c+3+1]
        cat_local_view_wodist = torch.cat([feat, ob_view], dim=1)  # [N, c+3]

    if pc.appearance_dim > 0:
        if is_training or ape_code < 0:
            camera_indicies = (
                torch.ones_like(
                    cat_local_view[:, 0], dtype=torch.long, device=ob_dist.device
                )
                * viewpoint_camera.uid
            )
            appearance = pc.get_appearance(camera_indicies)
        else:
            camera_indicies = (
                torch.ones_like(
                    cat_local_view[:, 0], dtype=torch.long, device=ob_dist.device
                )
                * ape_code[0]
            )
            appearance = pc.get_appearance(camera_indicies)

    # get offset's opacity
    if pc.add_opacity_dist:
        neural_opacity = pc.get_opacity_mlp(cat_local_view)  # [N, k]
    else:
        neural_opacity = pc.get_opacity_mlp(cat_local_view_wodist)

    if pc.dist2level == "progressive":
        prog = pc._prog_ratio[visible_mask]
        transition_mask = pc.transition_mask[visible_mask]
        prog[~transition_mask] = 1.0
        neural_opacity = neural_opacity * prog

    # opacity mask generation
    neural_opacity = neural_opacity.reshape([-1, 1])
    mask = neural_opacity > 0.0
    mask = mask.view(-1)

    selected = mask.nonzero(as_tuple=True)[0]
    opacity = neural_opacity.index_select(0, selected)
    color_input = cat_local_view if pc.add_color_dist else cat_local_view_wodist
    if pc.appearance_dim > 0:
        color_input = torch.cat([color_input, appearance], dim=1)
    cov_input = cat_local_view if pc.add_cov_dist else cat_local_view_wodist
    color = decode_selected(pc.get_color_mlp, color_input, selected, pc.n_offsets, 3)
    scale_rot = decode_selected(pc.get_cov_mlp, cov_input, selected, pc.n_offsets, 6)

    parents = torch.div(selected, pc.n_offsets, rounding_mode="floor")
    scaling_repeat = grid_scaling.index_select(0, parents)
    repeat_anchor = anchor.index_select(0, parents)
    offsets = grid_offsets.view(-1, 3).index_select(0, selected)

    # post-process cov
    scaling = scaling_repeat[:, 3:] * torch.sigmoid(
        scale_rot[:, :2]
    )  # * (1+torch.sigmoid(repeat_dist))
    rot = pc.rotation_activation(scale_rot[:, 2:6])

    # post-process offsets to get centers for gaussians
    offsets = offsets * scaling_repeat[:, :3]
    xyz = repeat_anchor + offsets

    if is_training:
        return xyz, color, opacity, scaling, rot, neural_opacity, mask
    else:
        return xyz, color, opacity, scaling, rot


# Preserve the decoder used in both scan37 runs.
if os.environ.get("RL_SCAN") == "37":
    generate_neural_gaussians = generate_selected


def render(
    viewpoint_camera,
    pc: GaussianModel,
    pipe,
    bg_color: torch.Tensor,
    scaling_modifier=1.0,
    visible_mask=None,
    retain_grad=False,
    ape_code=-1,
    render_depth=False,
    detach_depth=False,
):
    """
    Render the scene.

    Background tensor (bg_color) must be on GPU!
    """

    is_training = pc.get_color_mlp.training

    if is_training:
        xyz, color, opacity, scaling, rot, neural_opacity, mask = (
            generate_neural_gaussians(
                viewpoint_camera, pc, visible_mask, is_training=is_training
            )
        )
    else:
        xyz, color, opacity, scaling, rot = generate_neural_gaussians(
            viewpoint_camera,
            pc,
            visible_mask,
            is_training=is_training,
            ape_code=ape_code,
        )

    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = (
        torch.zeros_like(
            xyz, dtype=pc.get_anchor.dtype, requires_grad=True, device="cuda"
        )
        + 0
    )
    if retain_grad:
        try:
            screenspace_points.retain_grad()
        except:
            pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=1,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    # Rasterize visible Gaussians to image, obtain their radii (on screen).
    if len(xyz):
        rendered_image, radii, maps = rasterizer(
            means3D=xyz,
            means2D=screenspace_points,
            colors_precomp=color,
            opacities=opacity,
            scales=scaling.contiguous(),
            rotations=rot.contiguous(),
        )
    else:
        # A view may have no LOD candidates or no positive opacities.
        h, w = raster_settings.image_height, raster_settings.image_width
        rendered_image = (
            bg_color[:, None, None].expand(3, h, w)
            + xyz.sum()
            + screenspace_points.sum()
        )
        radii = xyz.new_empty((0,), dtype=torch.int32)
        maps = xyz.new_zeros((7, h, w))

    depth_outputs = {}
    if render_depth:
        aux = maps.detach() if detach_depth else maps
        accumulated, alpha = aux[0:1], aux[1:2]
        valid = (alpha > 1e-6) & torch.isfinite(accumulated)
        depth = torch.where(valid, accumulated / alpha.clamp_min(1e-6), 0.0)
        depth_outputs = dict(
            depth=depth,
            median_depth=torch.nan_to_num(aux[5:6], nan=0.0, posinf=0.0, neginf=0.0),
            accumulated_depth=accumulated,
            alpha=alpha,
            depth_mask=valid,
            view_normal=aux[2:5],
            rend_dist=aux[6:7],
            detail=aux[7:11].detach(),
        )

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    if is_training:
        return {
            **depth_outputs,
            "render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter": radii > 0,
            "radii": radii,
            "selection_mask": mask,
            "gaussian_xyz": xyz,
            "rotation": rot,
            "neural_opacity": neural_opacity,
            "scaling": scaling,
        }
    else:
        return {
            **depth_outputs,
            "render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter": radii > 0,
            "radii": radii,
        }


@torch.no_grad()
def prefilter_voxel(
    viewpoint_camera, pc, pipe, bg_color, scaling_modifier=1.0, override_color=None
):
    """Conservative view-frustum test for the disks an LOD-selected anchor can emit."""
    visible = pc._anchor_mask.clone()
    anchor = pc.get_anchor[visible]
    scales = pc.get_scaling[visible]
    offset_bound = (pc._offset[visible] * scales[:, None, :3]).norm(dim=2).amax(dim=1)
    radius = offset_bound + 3 * scaling_modifier * scales[:, 3:].amax(dim=1)
    matrix = viewpoint_camera.world_view_transform
    x, y, z = (anchor @ matrix[:3, :3] + matrix[3, :3]).unbind(1)
    # Include the rasterizer's minimum screen-space footprint at the image border.
    tx = math.tan(viewpoint_camera.FoVx / 2) * (1 + 8 / viewpoint_camera.image_width)
    ty = math.tan(viewpoint_camera.FoVy / 2) * (1 + 8 / viewpoint_camera.image_height)
    visible[pc._anchor_mask] = (
        (z + radius > 0)
        & (x.abs() <= z * tx + radius * math.hypot(1, tx))
        & (y.abs() <= z * ty + radius * math.hypot(1, ty))
    )
    return visible
