"""Explicit transformations of the pinned Octree2DGS training entry.

The base trainer remains unchanged. Each replacement must match exactly once;
source drift raises before training rather than silently disabling a loss.
"""
import json
from pathlib import Path


def record_recovery(model_path, iteration, camera, failed, fallback_failed):
    row = dict(iteration=iteration, camera=camera, failed=failed,
               fallback_failed=fallback_failed,
               action="skip_update" if fallback_failed else "rgb_recomputed")
    with (Path(model_path)/"depth_recovery_events.jsonl").open("a") as file:
        file.write(json.dumps(row)+"\n")


def patch_trainer(code):
    def replace(old, new):
        nonlocal code
        if code.count(old) != 1:
            raise RuntimeError(f"Unexpected upstream training source at {old!r}")
        code = code.replace(old, new)

    replace("    gaussians.training_setup(opt)", """    if opt.lambda_plane or opt.lambda_plane_normal:
        raise ValueError('Depth experiment requires zero PCA plane losses')
    convergence_threshold = float(scene.cameras_extent) / 4.
    if not convergence_threshold > 0:
        raise ValueError('Invalid scene extent for convergence threshold')
    depth_consecutive_skips = 0
    logger.info('Depth mode=%s, distortion=%g after %d, convergence=%g after %d, gap=%g',
                depth_mode, distortion_weight, distortion_start,
                convergence_weight, convergence_start, convergence_threshold)
    gaussians.training_setup(opt)""")
    replace("""        need_plane_depth = plane_constraint.needs_depth(iteration)
        render_pkg = render(viewpoint_cam, gaussians, pipe, background,
                            visible_mask=voxel_visible_mask, retain_grad=retain_grad,
                            render_depth=need_plane_depth, detach_depth=True)""", """        need_plane_depth = False
        use_distortion = depth_mode in ('distortion', 'combined') and iteration > distortion_start
        use_convergence = depth_mode in ('convergence', 'combined') and iteration > convergence_start
        render_pkg = render(viewpoint_cam, gaussians, pipe, background,
                            visible_mask=voxel_visible_mask, retain_grad=retain_grad,
                            render_depth=use_distortion, detach_depth=False)""")
    replace("        loss.backward()", """        distortion_loss = image.new_zeros(())
        convergence_loss = image.new_zeros(())
        if use_distortion:
            distortion_loss = render_pkg['ray_regularizer'].mean()
            loss = loss + distortion_weight * distortion_loss
        loss.backward()
        if use_convergence:
            # The extension chooses its auxiliary channel at forward and backward.
            # Keep the switch active until the second backward has completed.
            os.environ['DTU_CONVERGENCE_THRESHOLD'] = str(convergence_threshold)
            try:
                convergence_pkg = render(viewpoint_cam, gaussians, pipe, background,
                                         visible_mask=voxel_visible_mask, retain_grad=retain_grad,
                                         render_depth=True, detach_depth=False)
                convergence_loss = convergence_pkg['ray_regularizer'].mean()
                if convergence_loss.requires_grad:
                    (convergence_weight * convergence_loss).backward()
                else:
                    assert convergence_pkg['gaussian_xyz'].numel() == 0
                    assert convergence_loss.detach().item() == 0.
                if retain_grad:
                    assert torch.equal(convergence_pkg['selection_mask'], render_pkg['selection_mask'])
                    extra_screen = convergence_pkg['viewspace_points']
                    assert extra_screen.shape == viewspace_point_tensor.shape
                    if extra_screen.grad is not None:
                        assert viewspace_point_tensor.grad is not None
                        viewspace_point_tensor.grad.add_(extra_screen.grad)
                loss = loss.detach() + convergence_weight * convergence_loss.detach()
            finally:
                os.environ.pop('DTU_CONVERGENCE_THRESHOLD', None)
        if iteration % 500 == 0:
            logger.info('Depth losses step=%d standard=%.8g adjacent=%.8g', iteration,
                        distortion_loss.detach().item(), convergence_loss.detach().item())""")
    replace("        if invalid:\n            skipped_updates += 1", """        if invalid and depth_recovery == 'rgb':
            failed_depth = list(invalid)
            gaussians.optimizer.zero_grad(set_to_none=True)
            render_pkg = render(viewpoint_cam, gaussians, pipe, background,
                                visible_mask=voxel_visible_mask, retain_grad=retain_grad,
                                render_depth=False)
            image, viewspace_point_tensor = render_pkg['render'], render_pkg['viewspace_points']
            visibility_filter, offset_selection_mask = render_pkg['visibility_filter'], render_pkg['selection_mask']
            scaling, opacity = render_pkg['scaling'], render_pkg['neural_opacity']
            Ll1 = l1_loss(image, gt_image)
            ssim_loss = 1.0 - train_ssim(image, gt_image)
            scaling_reg = scaling.prod(dim=1).mean() if len(scaling) else image.new_zeros(())
            loss = (1.0-opt.lambda_dssim)*Ll1 + opt.lambda_dssim*ssim_loss + 0.01*scaling_reg
            loss.backward()
            invalid = invalid_training_gradients(loss, gaussians.optimizer,
                                                viewspace_point_tensor.grad if retain_grad else None)
            record_depth_recovery(dataset.model_path, iteration, viewpoint_cam.image_name,
                                  failed_depth, invalid)
            logger.warning('Depth recovery step=%d camera=%s failed=%s fallback=%s',
                           iteration, viewpoint_cam.image_name, failed_depth, invalid)
        if invalid and depth_recovery == 'error':
            raise FloatingPointError(f'Nonfinite update at {iteration}: {invalid}')
        depth_consecutive_skips = depth_consecutive_skips + 1 if invalid else 0
        if depth_consecutive_skips >= 5:
            raise FloatingPointError('Five consecutive invalid fallback updates')
        if invalid:
            skipped_updates += 1""")
    return code


def expose_ray_channel(renderer):
    marker = "alpha=alpha, depth_mask=valid)"
    if renderer.count(marker) != 1:
        raise RuntimeError('Unexpected renderer auxiliary-output interface')
    return renderer.replace(marker, "alpha=alpha, depth_mask=valid, ray_regularizer=aux[6:7])")
