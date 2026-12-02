import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from utils.geometry_adaptive import GeometryConfig, GeometryState
from utils.shape_allocation import restrict_direction, sad_raster_statistics
from utils import sadgs_source


SOURCE = Path(__file__).resolve().parents[2] / 'github_repository/SADGS'


class SourceTests(unittest.TestCase):
    def test_all_selected_source_functions_are_unmodified(self):
        import json
        manifest = json.loads(Path(sadgs_source.__file__).with_suffix('.json').read_text())
        ours = {n.name: n for n in ast.parse(Path(sadgs_source.__file__).read_text()).body
                if isinstance(n, ast.FunctionDef)}
        for relative, record in manifest['files'].items():
            original = {n.name: n for n in ast.parse((SOURCE / relative).read_text()).body
                        if isinstance(n, ast.FunctionDef)}
            for name in record['functions']:
                self.assertEqual(ast.dump(ours[name]), ast.dump(original[name]), name)

    def test_exact_directional_bounds_and_finite_gradients(self):
        scales = torch.tensor([[.3, .2, .1], [.02, .03, .01]], dtype=torch.double, requires_grad=True)
        rotation = torch.eye(3, dtype=torch.double).expand(2, -1, -1)
        direction = torch.tensor([[0., 0., 1.], [1., 1., 1.]], dtype=torch.double)
        direction /= direction.norm(dim=-1, keepdim=True)
        width = torch.tensor([.03, .02], dtype=torch.double, requires_grad=True)
        result = restrict_direction(scales, rotation, direction, width)
        extent = 3 * ((result * direction).square().sum(-1)).sqrt()
        self.assertTrue((extent <= width * 1.000001).all())
        torch.testing.assert_close(result[0, :2], scales[0, :2], rtol=0, atol=0)
        result.sum().backward()
        self.assertTrue(torch.isfinite(scales.grad).all())
        self.assertTrue(torch.isfinite(width.grad).all())
        unconstrained = restrict_direction(scales.detach(), rotation, direction, torch.ones(2))
        torch.testing.assert_close(unconstrained, scales.detach(), rtol=0, atol=0)
        thin = torch.tensor([[100., 100., .0101]], dtype=torch.double)
        fitted = restrict_direction(thin, rotation[:1], direction[:1], torch.tensor([.03], dtype=torch.double))
        self.assertGreater(float(fitted[0, 2]), .00999)

    def test_flat_cache_growth_prune_and_compact_excludes_training_targets(self):
        anchor = torch.zeros(3, 3)
        state = GeometryState(GeometryConfig(enabled=True, flat=True), anchor, 10)
        state.data['scale_target'][1] = 2
        state.grow(2)
        self.assertEqual(state.data['scale_target'].shape, (5, 10, 3))
        state.prune(torch.tensor([False, True, False, True, True]))
        restored = GeometryState.from_payload(state.payload(anchor), anchor, 10)
        torch.testing.assert_close(restored.data['scale_target'][0], torch.full((10, 3), 2.))
        compact = state.inference_payload(anchor)
        self.assertNotIn('scale_target', compact['data'])
        self.assertNotIn('scale_weight', compact['data'])
        GeometryState.from_payload(compact, anchor, 10)


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class ShapeCudaTests(unittest.TestCase):
    def test_conservative_support_keeps_visible_decoded_gaussians(self):
        from test_geometry_adaptive import GeometryCudaTests
        from gaussian_renderer import generate_neural_gaussians
        from gaussian_renderer.urban import rasterize_urban
        from utils.shape_allocation import conservative_anchor_mask
        model = GeometryCudaTests().make_model()
        camera = GeometryCudaTests().make_cameras()[0]
        model.eval()
        with torch.no_grad():
            model._offset[:, :, 0] = torch.linspace(-6, 6, len(model._anchor), device='cuda')[:, None]
            model._anchor[-5:, 2] = -2
            decoded = generate_neural_gaussians(camera, model, return_aux=True)
            xyz, color, opacity, scales, rotations, _, selection = decoded
            package = rasterize_urban(camera, xyz, color, opacity, scales, rotations,
                opacity.new_ones(len(opacity)), opacity.new_zeros(3), False, False)
            parent = torch.arange(len(model._anchor), device='cuda').repeat_interleave(model.n_offsets)[selection]
            expected = parent[package['radii'] > 0].unique()
            actual = conservative_anchor_mask(camera, model)
            self.assertTrue(actual[expected].all())
            self.assertFalse(actual[-5:].any())

    def test_boundary_render_constraints_unknown_fallback_and_export(self):
        from test_geometry_adaptive import GeometryCudaTests
        from gaussian_renderer import generate_neural_gaussians, render
        model = GeometryCudaTests().make_model()
        camera = GeometryCudaTests().make_cameras()[0]
        pipe = SimpleNamespace(debug=False, compute_cov3D_python=False)
        visible = torch.ones(len(model._anchor), device='cuda', dtype=torch.bool)
        original = generate_neural_gaussians(camera, model, visible, return_aux=True)
        model.geometry.cfg.boundary = True
        unknown = generate_neural_gaussians(camera, model, visible, return_aux=True)
        for x, y in zip(original, unknown):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        state = model.geometry
        state.last_update = 40000
        d = state.data
        d['valid'][:] = True; d['views'][:] = 4; d['edge'][:] = 1
        d['radius'][:] = .2
        d['view_weight'][:, 0] = 1
        d['direction'][:, 0, 2] = 1
        d['bounds'][:, 0] = torch.tensor([-.03, .03], device='cuda')
        limited = generate_neural_gaussians(camera, model, visible, return_aux=True)
        self.assertTrue((limited[3][:, 2] <= .010001).all())
        self.assertGreater(model._shape_metrics['contracted'], 0)
        image = render(camera, model, pipe, torch.zeros(3, device='cuda'))['render']
        image.mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.mlp_cov.parameters() if p.grad is not None))
        model.eval()
        with torch.no_grad():
            before = generate_neural_gaussians(camera, model, visible, return_aux=True)
            model.geometry = GeometryState.from_payload(state.inference_payload(model.get_anchor), model.get_anchor, model.n_offsets)
            after = generate_neural_gaussians(camera, model, visible, return_aux=True)
            for x, y in zip(before, after):
                torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_real_upstream_covariance_transmittance_and_stats(self):
        from test_geometry_adaptive import GeometryCudaTests
        from gaussian_renderer import generate_neural_gaussians
        model = GeometryCudaTests().make_model()
        camera = GeometryCudaTests().make_cameras()[0]
        model.eval()
        decoded = generate_neural_gaussians(camera, model, return_aux=True)
        tensor = sadgs_source.get_multiscale_structure_tensor_v2(torch.rand(1, 3, 48, 48, device='cuda'), levels=4)
        torch.manual_seed(41)
        state = torch.cuda.get_rng_state()
        stats, covariance = sad_raster_statistics(camera, decoded, tensor)
        self.assertEqual(covariance.shape, (len(decoded[0]), 7))
        self.assertTrue(torch.isfinite(covariance).all())
        self.assertTrue((covariance[:, 6] > 0).any())
        reference = SimpleNamespace(**{k: v.detach().clone() for k, v in vars(stats).items()})
        for name in vars(reference):
            if not name.startswith('get_'):
                getattr(reference, name).zero_()
        source = (SOURCE/'utils/freq_utils.py').read_text()
        nodes = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
                 and n.name in ('compute_projected_axes_subset', 'update_freq_stats_online')]
        namespace = dict(torch=torch, F=torch.nn.functional, build_rotation=sadgs_source.build_rotation)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), '<SADGS reference>', 'exec'), namespace)
        import math
        camera.focal_x = camera.image_width / (2 * math.tan(camera.FoVx / 2))
        camera.focal_y = camera.image_height / (2 * math.tan(camera.FoVy / 2))
        torch.cuda.set_rng_state(state)
        namespace['update_freq_stats_online'](camera, reference, covariance, covariance[:, 5] > 0,
            {camera.image_name: tensor}, opacity_threshold=.05, eta_compute_mode='wavelength')
        torch.testing.assert_close(stats.max_eta_3ch, reference.max_eta_3ch, rtol=0, atol=0)
        self.assertGreater(float(stats.accum_view_count.sum()), 0)

    def test_flat_target_loss_receives_covariance_gradients(self):
        from test_geometry_adaptive import GeometryCudaTests
        from gaussian_renderer import generate_neural_gaussians
        model = GeometryCudaTests().make_model()
        cfg = GeometryConfig(enabled=True, flat=True)
        model.geometry = GeometryState(cfg, model.get_anchor, model.n_offsets)
        state = model.geometry
        state.last_update = 40000
        state.data['valid'][:] = True; state.data['views'][:] = 4
        state.data['radius'][:] = 1; state.data['normal'][:, 2] = 1
        state.data['scale_target'][:] = .15; state.data['scale_weight'][:] = 1
        generate_neural_gaussians(GeometryCudaTests().make_cameras()[0], model)
        self.assertGreater(model._shape_metrics['flat_candidates'], 0)
        model._shape_loss.backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.mlp_cov.parameters() if p.grad is not None), 0)

    def test_multiview_targets_activate_and_preserve_training_rng(self):
        from test_geometry_adaptive import GeometryCudaTests
        from utils.shape_allocation import update_scale_targets
        model = GeometryCudaTests().make_model()
        cfg = GeometryConfig(enabled=True, flat=True)
        model.geometry = GeometryState(cfg, model.get_anchor, model.n_offsets)
        d = model.geometry.data
        d['valid'][:] = True; d['fit_valid'][:] = True; d['views'][:] = 4
        d['radius'][:] = 1; d['normal'][:, 2] = 1
        cameras = GeometryCudaTests().make_cameras()
        scene = SimpleNamespace(gaussians=model)
        before = torch.get_rng_state(), torch.cuda.get_rng_state()
        result = update_scale_targets(scene, SimpleNamespace(debug=False, compute_cov3D_python=False),
            torch.zeros(3, device='cuda'), 10000, torch.arange(len(model._anchor), device='cuda'), cameras)
        self.assertGreater(result['flat_target_slots'], 0)
        self.assertTrue(torch.equal(before[0], torch.get_rng_state()))
        self.assertTrue(torch.equal(before[1], torch.cuda.get_rng_state()))
        self.assertTrue(torch.isfinite(d['scale_target']).all())


if __name__ == '__main__':
    unittest.main()
