from argparse import ArgumentParser
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from scene.gaussian_model import GaussianModel
from utils.geometry_adaptive import GeometryConfig, GeometryState
import test_geometry_adaptive as helpers


def configure_fixture(model):
    d = model.geometry.data
    for value in d.values():
        value.zero_()
    d['valid'][:] = True
    d['views'][:] = 2
    d['fit_valid'][:] = True
    d['curvature'][:8] = .8
    d['photo'][:8] = .8
    d['curvature'][1] = 0
    d['edge'][1] = .8
    d['photo'][2] = .1
    d['views'][3] = 1
    d['fit_valid'][4] = False
    d['curvature'][5] = 0
    model.anchor_demon_grad[:] = 11
    model.anchor_demon_grad[6] = 10
    model.weights_max_scaled[:] = 1
    model.weights_max_scaled[7*model.n_offsets:8*model.n_offsets] = 0


class QualityMathTests(unittest.TestCase):
    def model(self):
        anchor = torch.zeros(9, 3)
        model = SimpleNamespace(_anchor=anchor, n_offsets=4, cap_quality_enabled=True,
            cap_frozen=False, cap_quality_audit={}, cap_config={'cap_quality_curvature': .5, 'cap_quality_photo': .5},
            geometry=GeometryState(GeometryConfig(enabled=True), anchor, 4),
            anchor_demon_grad=torch.zeros(9, 1), weights_max_scaled=torch.ones(36, 1),
            weights_max_scaled_pixles=torch.ones(36, 1),
            _anchor_mask_score_base=torch.nn.Parameter(torch.zeros(9, 2)))
        for name in ('cap_quality_mask', 'filter_cap_prune', 'protect_cap_samples', 'get_view_mask', 'cap_loss'):
            setattr(model, name, MethodType(getattr(GaussianModel, name), model))
        configure_fixture(model)
        return model

    def test_reliable_geometry_error_and_observation_gates(self):
        model = self.model()
        mask = model.cap_quality_mask()
        self.assertEqual(mask.shape, (9,))
        self.assertEqual(mask.nonzero().flatten().tolist(), [0, 1, 7])
        kept = model.filter_cap_prune(torch.ones(9, dtype=torch.bool), 'near_zero')
        self.assertEqual((~kept).nonzero().flatten().tolist(), [0, 1])
        self.assertEqual(model.cap_quality_audit['near_zero_blocked'], 2)
        self.assertTrue(kept[7], 'Zero contributors must remain deletable')

    def test_mask_protection_and_zero_penalty_gradient(self):
        model = self.model()
        visible = torch.ones(9, dtype=torch.bool)
        sampled = torch.zeros(9, 1, requires_grad=True)
        masked = model.protect_cap_samples(sampled, visible)
        self.assertEqual(masked[:, 0].nonzero().flatten().tolist(), [0, 1, 7])
        masked.sum().backward()
        self.assertTrue((sampled.grad[[0, 1, 7]] == 0).all())
        model.cap_loss(SimpleNamespace(weights_scale=3.)).backward()
        self.assertTrue((model._anchor_mask_score_base.grad[[0, 1, 7]] == 0).all())
        self.assertGreater(float(model._anchor_mask_score_base.grad[2:6].abs().sum()), 0)

    def test_disabled_and_refinement_paths_do_not_protect(self):
        model = self.model()
        model.cap_frozen = True
        self.assertFalse(model.cap_quality_mask().any())
        model.cap_quality_enabled = False
        sampled = torch.zeros(9, 1)
        self.assertIs(model.protect_cap_samples(sampled, torch.ones(9, dtype=torch.bool)), sampled)
        mask = torch.ones(9, dtype=torch.bool)
        self.assertIs(model.filter_cap_prune(mask, 'mask'), mask)

    def test_protection_tracks_current_error_and_visible_subset(self):
        model = self.model()
        visible = torch.zeros(9, dtype=torch.bool)
        visible[[0, 2, 7]] = True
        samples = torch.zeros(3, 1)
        torch.testing.assert_close(model.protect_cap_samples(samples, visible),
                                   torch.tensor([[1.], [0.], [1.]]))
        model.geometry.data['photo'][0] = .1
        torch.testing.assert_close(model.protect_cap_samples(samples, visible),
                                   torch.tensor([[0.], [0.], [1.]]))
        self.assertTrue(model.filter_cap_prune(torch.ones(9, dtype=torch.bool), 'mask')[0])


@unittest.skipUnless(torch.cuda.is_available(), 'Quality CAP integration requires CUDA')
class QualityCudaTests(unittest.TestCase):
    def model(self):
        from arguments import OptimizationParams
        model = helpers.GeometryCudaTests().make_model()
        model.configure_cap(SimpleNamespace(cap=True))
        opt = OptimizationParams(ArgumentParser())
        opt.cap_quality = True
        model.training_setup(opt)
        configure_fixture(model)
        return model, opt

    def test_renderer_mask_prune_and_native_prune_are_protected(self):
        from gaussian_renderer import render
        model, opt = self.model()
        with torch.no_grad():
            model._anchor_mask_score_base[:, 0] = -100
            model._anchor_mask_score_base[:, 1] = 100
        package = render(helpers.GeometryCudaTests().make_cameras()[0], model,
                         SimpleNamespace(debug=False, compute_cov3D_python=False), torch.zeros(3, device='cuda'))
        expected = model.cap_quality_mask()[package['slot_ids'] // model.n_offsets]
        torch.testing.assert_close(package['gs_view_mask'], expected.to(package['gs_view_mask'].dtype))
        self.assertGreater(int(expected.sum()), 0)
        with patch.object(model, 'prune_anchor') as prune:
            count = model.prune_with_gs_mask()
            self.assertFalse(prune.call_args.args[0][0])
            self.assertFalse(prune.call_args.args[0][1])
            self.assertTrue(prune.call_args.args[0][7])
            self.assertEqual(count, len(model._anchor)-2)
        model.opacity_accum[:] = 0
        model.anchor_demon[:] = 100
        with patch.object(model, 'anchor_growing'), patch.object(model, 'prune_anchor') as prune:
            model.adjust_anchor(2000)
            self.assertFalse(prune.call_args.args[0][0])
            self.assertTrue(prune.call_args.args[0][2])
        payload = model.capture()
        restored, _ = self.model()
        restored.restore(payload, opt)
        self.assertEqual(restored.cap_quality_audit, model.cap_quality_audit)
        self.assertTrue(restored.cap_quality_enabled)

    def test_resume_rejects_a_changed_quality_rule(self):
        model, opt = self.model()
        payload = model.capture()
        restored, _ = self.model()
        opt.cap_quality_photo = .6
        with self.assertRaisesRegex(ValueError, 'hyperparameters'):
            restored.restore(payload, opt)


if __name__ == '__main__':
    unittest.main()
