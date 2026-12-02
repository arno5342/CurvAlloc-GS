"""CAP source-parity, real CUDA gradients and dynamic-anchor lifecycle tests."""
import ast
import os
from argparse import ArgumentParser
from pathlib import Path
import tempfile
from types import SimpleNamespace, MethodType
import unittest
from unittest.mock import patch

import torch
from torch import nn

import test_geometry_adaptive as geometry_tests


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = Path(os.environ.get('URBAN_SOURCE', ROOT.parent / 'github_repository' / 'Urban-GS'))


def upstream_function(path, name):
    tree = ast.parse((UPSTREAM / path).read_text())
    node = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace = {'torch': torch, 'nn': nn, 'FUSED_SSIM_AVAILABLE': False,
                 'l1_loss': lambda a, b: (a-b).abs().mean(),
                 'ssim': lambda a, b: a.new_tensor(1.)}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


@unittest.skipUnless(torch.cuda.is_available(), 'CAP integration requires CUDA')
class CapTests(unittest.TestCase):
    def setUp(self):
        self.helpers = geometry_tests.GeometryCudaTests()
        self.opt = __import__('arguments').OptimizationParams(ArgumentParser())
        self.pipe = SimpleNamespace(debug=False, compute_cov3D_python=False)
        self.background = torch.zeros(3, device='cuda')

    def model(self):
        model = self.helpers.make_model()
        model.configure_cap(SimpleNamespace(cap=True, raster_backend='urban'))
        model.training_setup(self.opt)
        return model

    def package(self, model, **kwargs):
        from gaussian_renderer import render
        return render(self.helpers.make_cameras()[0], model, self.pipe, self.background, **kwargs)

    @unittest.skipUnless((UPSTREAM / 'train.py').exists(), 'Original Urban-GS source required for parity audit')
    def test_loss_and_mask_gradient_match_original_source(self):
        model = self.model()
        with torch.no_grad():
            model._anchor_mask_score_base.normal_()
            model.weights_max_scaled.uniform_(0, 1000)
            model.weights_max_scaled[::3] = 0
            model.weights_max_scaled_pixles.uniform_(1, 10)
            model.anchor_demon_grad[:] = 11
            model.anchor_demon_grad[::3] = 10
        reference = SimpleNamespace(mask_type='whole', mask_activation=nn.LogSoftmax(dim=-1),
            _anchor_mask_score_base=model._anchor_mask_score_base.detach().clone().requires_grad_(),
            weights_max_scaled=model.weights_max_scaled, weights_max_scaled_pixles=model.weights_max_scaled_pixles,
            anchor_demon_grad=model.anchor_demon_grad, n_offsets=model.n_offsets)
        reference.get_view_mask = MethodType(upstream_function('scene/lod_model_mask.py', 'get_view_mask'), reference)
        opt = SimpleNamespace(lambda_dssim=0., lambda_dreg=0., lambda_sky_opa=0.,
            lambda_opacity_entropy=0., view_mask_enable_begin=0, view_mask_enable_end=40000,
            weights_scale=self.opt.weights_scale, lambda_mask=self.opt.lambda_mask)
        rng = torch.cuda.get_rng_state()
        actual = model.cap_loss(self.opt)*self.opt.lambda_mask
        actual.backward()
        torch.cuda.set_rng_state(rng)
        zero = self.background[:, None, None]
        expected, _ = upstream_function('train.py', 'cal_loss')(
            100, reference, opt, zero, zero, None, None, None, None, None, {}, None, 'colmap')
        expected.backward()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(model._anchor_mask_score_base.grad,
                                   reference._anchor_mask_score_base.grad, rtol=0, atol=0)

    @unittest.skipUnless((UPSTREAM / 'scene/lod_model_mask.py').exists(), 'Original Urban-GS source required for parity audit')
    def test_ten_sample_prune_matches_original_source(self):
        model = self.model()
        with torch.no_grad():
            model._anchor_mask_score_base.normal_()
            model._anchor_mask_score_base[:10, 1] += 4
        masks = []
        reference = SimpleNamespace(_anchor_mask_score_base=model._anchor_mask_score_base,
            mask_activation=nn.LogSoftmax(dim=-1), prune=lambda mask, *args: masks.append(mask.clone()))
        rng = torch.cuda.get_rng_state()
        with patch.object(model, 'prune_anchor') as prune:
            count = model.prune_with_gs_mask()
        torch.cuda.set_rng_state(rng)
        upstream_function('scene/lod_model_mask.py', 'prune_with_gs_mask')(reference, None, None, 0)
        self.assertTrue(torch.equal(prune.call_args.args[0], masks[0]))
        self.assertEqual(count, int(masks[0].sum()))

    def test_zero_mask_has_reconstruction_gradient_and_exact_pixel_score(self):
        from gaussian_renderer.urban import rasterize_urban
        camera = self.helpers.make_cameras()[0]
        xyz = torch.tensor([[0., 0., 2.]], device='cuda', requires_grad=True)
        color = torch.ones(1, 3, device='cuda', requires_grad=True)
        opacity = torch.tensor([[.5]], device='cuda', requires_grad=True)
        scale = torch.full((1, 3), .15, device='cuda', requires_grad=True)
        rotation = torch.tensor([[1., 0., 0., 0.]], device='cuda', requires_grad=True)
        mask = torch.zeros(1, device='cuda', requires_grad=True)
        args = (camera, xyz, color, opacity, scale, rotation)
        off = rasterize_urban(*args, mask, self.background, True)
        (-off['render'].sum()).backward()
        self.assertLess(float(mask.grad), 0)
        self.assertTrue(torch.isfinite(mask.grad).all())
        self.assertEqual(float(opacity.grad.abs().sum()), 0.)
        self.assertEqual(float(xyz.grad.abs().sum()), 0.)
        self.assertGreater(int(off['pixels_num'].sum()), 0)
        self.assertEqual(int(off['weights_scaled'].sum()), 0)
        with torch.no_grad():
            small = rasterize_urban(*args, mask.new_tensor([1e-3]), self.background)
            derivative = -(small['render'].sum()-off['render'].sum())/1e-3
        torch.testing.assert_close(mask.grad[0], derivative, rtol=1e-4, atol=1e-3)
        on = rasterize_urban(*args, torch.ones_like(mask), self.background)
        # One unsaturated Gaussian is the maximum contributor at every covered pixel.
        # The source denominator adds 1e-6 then truncates to integer thousandths.
        self.assertEqual(int(on['weights_scaled'].sum()), 999*int(on['pixels_num'].sum()))

    def test_filtered_slot_mapping_statistics_and_gradient_units(self):
        model = self.model()
        with torch.no_grad():
            model.geometry.data['valid'][:] = True
            model.geometry.data['views'][:] = 4
        visible = torch.arange(49, device='cuda') % 3 == 1
        package = self.package(model, visible_mask=visible, retain_grad=True, geometry_depth=True)
        expected = (visible.nonzero().flatten()[:, None]*4 + torch.arange(4, device='cuda')).flatten()[package['selection_mask']]
        self.assertTrue(torch.equal(package['slot_ids'], expected))
        package['render'].square().mean().backward()
        grad_before = package['viewspace_points'].grad.clone()
        model.update_cap_statistics(package)
        active = package['visibility_filter']
        expected_weights = torch.zeros_like(model.weights_max_scaled)
        pixels = package['pixels_num']
        expected_weights[expected[active]] = (pixels*package['weights_scaled']/(pixels+1e-5))[active]
        torch.testing.assert_close(model.weights_max_scaled, expected_weights)
        torch.testing.assert_close(package['viewspace_points'].grad, grad_before, rtol=0, atol=0)
        self.assertGreater(int(model.anchor_demon_grad.sum()), 0)
        covered = package['alpha'] > .7
        self.assertTrue(covered.any())
        torch.testing.assert_close(package['depth'][covered], torch.full_like(package['depth'][covered], 2.), rtol=1e-4, atol=1e-4)

    def test_contribution_matches_source_pixel_rule_beyond_64_splats(self):
        from gaussian_renderer.urban import rasterize_urban
        camera = SimpleNamespace(image_width=1, image_height=1, FoVx=.6, FoVy=.6,
                                 world_view_transform=torch.eye(4, device='cuda'))
        count = 70
        xyz = torch.zeros(count, 3, device='cuda')
        xyz[:, 2] = torch.linspace(2, 3, count, device='cuda')
        opacity = torch.full((count, 1), .01, device='cuda')
        opacity[-1] = .3
        masks = torch.ones(count, device='cuda')
        masks[::9] = 0
        rotations = torch.zeros(count, 4, device='cuda')
        rotations[:, 0] = 1
        package = rasterize_urban(camera, xyz, torch.ones_like(xyz), opacity,
                                  torch.full_like(xyz, .3), rotations, masks, self.background)
        transmittance = torch.tensor(1., dtype=torch.float32)
        maximum = torch.tensor(0., dtype=torch.float32)
        contributions, expected = [], []
        for value, mask in zip(opacity.cpu().flatten(), masks.cpu()):
            alpha = value*mask
            contribution = transmittance*alpha
            maximum = torch.maximum(maximum, contribution)
            contributions.append(contribution)
            expected.append(int(contribution/(maximum+1e-6)*1000))
            transmittance = transmittance*(1-alpha)
        for index in range(64):
            expected[index] = int(contributions[index]/(maximum+1e-6)*1000)
        self.assertTrue(torch.equal(package['pixels_num'], torch.ones_like(package['pixels_num'])))
        torch.testing.assert_close(package['weights_scaled'].cpu().flatten(), torch.tensor(expected, dtype=torch.int32), atol=1, rtol=0)

    def test_growth_inherits_masks_for_same_and_next_level(self):
        model = self.model()
        model.levels = 2
        model._level[25:] = 1
        model.cam_infos = torch.tensor([[0., 0., 0., 1.]], device='cuda')
        model.visible_threshold = 0.
        with torch.no_grad():
            ids = torch.arange(49, device='cuda', dtype=torch.float32)
            model._anchor_mask_score_base[:] = torch.stack((ids+1, -ids), -1)
            model._anchor_feat[:, 0] = ids
            original_scores = model._anchor_mask_score_base.clone()
            model._offset[:, :, 0] = 3.
            # Two parents collide in one voxel; the first feature channel selects parent 1.
            model._offset[:2, :, :] = (model._anchor.new_tensor([1.5, .2, 2.])-model._anchor[:2, None])/model.get_scaling[:2, None, :3]
            original_positions = (model.get_anchor[:, None]+model._offset*model.get_scaling[:, None, :3])[:25, 0].clone()
            gradients = torch.zeros((49, 4), device='cuda')
            gradients[:25, 0] = .00021
            gradients[:25, 1] = .00035
            model.offset_denom[:] = 100
            model.offset_gradient_accum[:] = gradients.reshape(-1, 1)*100
            model.adjust_anchor(2000, update_ratio=.2)
        self.assertGreater(len(model._anchor), 49)
        self.assertEqual(set(model._level[49:].flatten().tolist()), {0., 1.})
        for anchor, level, scores in zip(model._anchor[49:], model._level[49:], model._anchor_mask_score_base[49:]):
            size = model.voxel_size/float(model.fork)**int(level)
            grid = torch.round(original_positions/size).int()
            parents = (grid == torch.round(anchor/size).int()).all(-1).nonzero().flatten()
            self.assertGreater(len(parents), 0)
            torch.testing.assert_close(scores, original_scores[parents.max()])
        self.assertEqual(model.weights_max_scaled.shape[0], len(model._anchor)*4)
        self.assertEqual(model.offset_denom.shape[0], len(model._anchor)*4)
        self.assertEqual(model.geometry.data['valid'].shape[0], len(model._anchor))
        self.assertEqual(float(model.anchor_demon_grad[49:].sum()), 0.)

    def test_late_prune_optimizer_resume_and_mask_free_export(self):
        from scene.gaussian_model import GaussianModel
        from plyfile import PlyData
        model = self.model()
        model.anchor_demon_grad[:] = 11
        package = self.package(model, retain_grad=True)
        (package['render'].square().mean()+model.cap_loss(self.opt)).backward()
        model.update_cap_statistics(package)
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)
        # Match the real trainer's densification-stop cleanup.
        for name in ('opacity_accum', 'offset_gradient_accum', 'offset_denom'):
            delattr(model, name)
        package = self.package(model, retain_grad=True)
        package['render'].square().mean().backward()
        model.update_cap_statistics(package)
        with torch.no_grad():
            model._anchor_mask_score_base[:] = model._anchor.new_tensor([20., -20.])
            model._anchor_mask_score_base[0] = model._anchor.new_tensor([-20., 20.])
        self.assertEqual(model.prune_with_gs_mask(), 1)
        self.assertEqual(len(model.get_anchor), 48)
        self.assertEqual(model.weights_max_scaled.shape, (48*4, 1))
        self.assertEqual(len(model.geometry.data['valid']), 48)
        group = next(group for group in model.optimizer.param_groups if group['name'] == 'mask_score')
        self.assertIs(group['params'][0], model._anchor_mask_score_base)
        self.assertEqual(model.optimizer.state[group['params'][0]]['exp_avg'].shape, (48, 2))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            torch.save(model.capture(), path/'checkpoint.pth')
            expected_mask = model.get_view_mask(model._anchor_mask_score_base)
            restored = self.model()
            restored.restore(torch.load(path/'checkpoint.pth', weights_only=False), self.opt)
            self.assertTrue(torch.equal(restored.get_view_mask(restored._anchor_mask_score_base), expected_mask))
            self.assertFalse(hasattr(restored, 'offset_denom'))
            torch.testing.assert_close(restored.weights_max_scaled, model.weights_max_scaled)
            model.save_ply(str(path/'point_cloud.ply'))
            model.save_mlp_checkpoints(str(path))
            names = PlyData.read(path/'point_cloud.ply')['vertex'].data.dtype.names
            self.assertFalse(any('mask' in name or 'dog' in name.lower() for name in names))
            loaded = GaussianModel(n_offsets=4, appearance_dim=0, progressive=False)
            loaded.load_ply_sparse_gaussian(str(path/'point_cloud.ply'))
            loaded.load_mlp_checkpoints(str(path))
            loaded.configure_geometry(SimpleNamespace(), str(path/'point_cloud.ply'))
            loaded.configure_cap(SimpleNamespace(cap=True, raster_backend='urban'))
            model.eval()
            loaded.eval()
            with torch.no_grad():
                torch.testing.assert_close(self.package(loaded)['render'], self.package(model)['render'], rtol=1e-5, atol=1e-6)

    def test_disabled_cap_keeps_native_rng_and_empty_urban_render(self):
        from gaussian_renderer.urban import rasterize_urban
        model = self.helpers.make_model()
        model.configure_cap(SimpleNamespace(cap=False, raster_backend='native'))
        model.training_setup(self.opt)
        rng = torch.cuda.get_rng_state()
        self.package(model)
        self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state()))
        self.assertFalse(any(group['name'] == 'mask_score' for group in model.optimizer.param_groups))
        xyz = model._anchor.new_empty((0, 3), requires_grad=True)
        package = rasterize_urban(self.helpers.make_cameras()[0], xyz, xyz, xyz[:, :1], xyz,
                                  xyz.new_empty((0, 4)), xyz.new_empty(0), self.background, True, True)
        package['render'].sum().backward()
        self.assertEqual(package['viewspace_points'].grad.shape, (1, 0, 2))
        self.assertEqual(package['pixels_num'].numel(), 0)

    def test_export_retains_absolute_lod_after_coarse_level_removed(self):
        from scene.gaussian_model import GaussianModel
        model = self.model()
        model._level[:] = 2
        model.levels = 3
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory)/'point_cloud.ply')
            model.save_ply(path)
            loaded = GaussianModel(n_offsets=4, appearance_dim=0, progressive=False)
            loaded.load_ply_sparse_gaussian(path)
            loaded.configure_cap(SimpleNamespace(cap=True, raster_backend='urban'))
            self.assertEqual(loaded.levels, 3)

    def test_checkpoint_rejects_different_cap_schedule(self):
        model = self.model()
        payload = model.capture()
        restored = self.model()
        self.opt.cap_prune_interval += 1
        with self.assertRaisesRegex(ValueError, 'hyperparameters or training schedule'):
            restored.restore(payload, self.opt)

    def test_full_lod_sweep_includes_unopened_fine_levels(self):
        model = self.model()
        model.progressive = True
        model.levels = 3
        model.coarse_intervals = [1000, 2000]
        model._level[25:] = 2
        model.standard_dist = 100.
        camera = self.helpers.make_cameras()[0]
        model.train()
        model.set_anchor_mask(camera.camera_center, 100, 1.)
        self.assertFalse(model._anchor_mask[25:].any())
        model.set_anchor_mask_perlevel(camera.camera_center, 1., model.levels - 1)
        self.assertTrue(model._anchor_mask.all())
        self.assertTrue(model.get_color_mlp.training)
        model.reset_weight_max()
        with torch.no_grad():
            model.update_cap_statistics(self.package(model, cap_sample=True), with_grad=False)
        self.assertTrue((model.weights_max_scaled.reshape(49, 4)[25:].sum(-1) > 0).all())

    def test_renderer_only_control_and_camera_projection(self):
        from gaussian_renderer.urban import rasterize_urban
        model = self.helpers.make_model()
        model.configure_cap(SimpleNamespace(cap=False, raster_backend='urban'))
        model.training_setup(self.opt)
        rng = torch.cuda.get_rng_state()
        control = self.package(model)
        self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state()))
        self.assertFalse(any(group['name'] == 'mask_score' for group in model.optimizer.param_groups))
        model.configure_cap(SimpleNamespace(cap=True, raster_backend='urban'))
        torch.testing.assert_close(control['render'], self.package(model, cap_sample=False)['render'], rtol=0, atol=0)
        camera = self.helpers.make_cameras()[0]
        xyz = model._anchor.new_tensor([[.1, -.15, 2.]])
        package = rasterize_urban(camera, xyz, torch.ones_like(xyz), xyz.new_tensor([[.5]]),
                                  torch.full_like(xyz, .15), xyz.new_tensor([[1., 0., 0., 0.]]),
                                  xyz.new_ones(1), self.background)
        clip = torch.cat((xyz, xyz.new_ones((1, 1))), -1) @ camera.full_proj_transform
        # Native ndc2Pix uses integer pixel centers; gsplat samples at pixel+.5.
        expected = (clip[:, :2]/clip[:, 3:] + 1)*xyz.new_tensor([camera.image_width/2, camera.image_height/2])
        torch.testing.assert_close(package['viewspace_points'][0], expected, rtol=1e-5, atol=1e-5)

    def test_cap_stop_boundary_disables_sampling_but_keeps_reconstruction_learning(self):
        self.opt.cap_stop = 35000
        model = self.model()
        model.anchor_demon_grad[:] = 11
        # Initialize Adam state before freezing; stale mask momentum must not update logits.
        (self.package(model)['render'].square().mean()+model.cap_loss(self.opt)).backward()
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)
        rng = torch.cuda.get_rng_state()
        self.assertFalse(model.update_cap_phase(35000))
        self.assertFalse(model.cap_frozen)
        self.assertTrue(model.update_cap_phase(35001))
        self.assertFalse(model.update_cap_phase(35002))
        self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state()))
        before_logits = model._anchor_mask_score_base.detach().clone()
        before_features = model._anchor_feat.detach().clone()
        before_weights = model.weights_max_scaled.clone()
        with patch.object(model, 'get_view_mask', side_effect=AssertionError('Frozen CAP sampled a mask')):
            package = self.package(model, cap_sample=True)
            self.assertTrue((package['gs_view_mask'] == 1).all())
            package['render'].square().mean().backward()
        self.assertIsNone(model._anchor_mask_score_base.grad)
        self.assertFalse(model._anchor_mask_score_base.requires_grad)
        self.assertGreater(float(model._anchor_feat.grad.abs().sum()), 0)
        model.optimizer.step()
        self.assertFalse(torch.equal(model._anchor_feat, before_features))
        torch.testing.assert_close(model._anchor_mask_score_base, before_logits, rtol=0, atol=0)
        torch.testing.assert_close(model.weights_max_scaled, before_weights, rtol=0, atol=0)
        self.assertEqual(model.cap_frozen_anchor_count, len(model.get_anchor))
        with self.assertRaisesRegex(RuntimeError, 'CAP loss is disabled'):
            model.cap_loss(self.opt)
        with self.assertRaisesRegex(RuntimeError, 'deletion is disabled'):
            model.prune_anchor(torch.zeros(len(model.get_anchor), dtype=torch.bool, device='cuda'))
        with self.assertRaisesRegex(RuntimeError, 'growth is disabled'):
            model.anchor_growing(36000, None, None, None, None, None, None)

    def test_refinement_checkpoint_restores_frozen_state(self):
        self.opt.cap_stop = 35000
        model = self.model()
        model.update_cap_phase(35001)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'checkpoint.pth'
            torch.save(model.capture(), path)
            restored = self.model()
            restored.restore(torch.load(path, weights_only=False), self.opt)
        self.assertTrue(restored.cap_frozen)
        self.assertFalse(restored._anchor_mask_score_base.requires_grad)
        self.assertEqual(restored.cap_frozen_anchor_count, len(model.get_anchor))
        self.assertFalse(restored.update_cap_phase(37000))
        rng = torch.cuda.get_rng_state()
        with patch.object(restored, 'get_view_mask', side_effect=AssertionError('Unexpected sampling')):
            self.package(restored)
        self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state()))

    def test_default_schedule_and_previous_cap_checkpoints_remain_supported(self):
        model = self.model()
        self.assertFalse(model.update_cap_phase(35001))
        self.assertFalse(model.update_cap_phase(40000))
        self.assertFalse(model.cap_frozen)
        payload = model.capture()
        payload['cap_config'] = {k: v for k, v in payload['cap_config'].items() if k != 'cap_stop'}
        payload.pop('cap_frozen')
        restored = self.model()
        restored.restore(payload, self.opt)
        self.assertFalse(restored.cap_frozen)

    def test_refinement_requires_growth_to_end_and_remaining_iterations(self):
        for stop in (-1, 2900, 24999, 40000):
            self.opt.cap_stop = stop
            with self.subTest(stop=stop), self.assertRaisesRegex(ValueError, 'cap_stop'):
                self.model()
        self.opt.cap_stop = 35000
        model = self.helpers.make_model()
        with self.assertRaisesRegex(ValueError, 'requires CAP'):
            model.training_setup(self.opt)


if __name__ == '__main__':
    unittest.main()
