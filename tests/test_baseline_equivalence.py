"""Compare disabled HiCo paths to the recorded pre-HiCo CAP implementation."""
from argparse import ArgumentParser
import copy
from pathlib import Path
import subprocess
from types import SimpleNamespace
import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class HistoricalControlTests(unittest.TestCase):
    def test_pre_hico_generation_cap_and_rng(self):
        from test_geometry_adaptive import GeometryCudaTests
        from arguments import OptimizationParams
        from gaussian_renderer import render
        from scene.gaussian_model import GaussianModel

        root = Path(__file__).resolve().parents[1]

        def historical(path):
            source = subprocess.check_output(
                ['git', 'show', 'abe052b:' + path], cwd=root, text=True)
            namespace = {'__file__': str(root / path), '__name__': '_historical_cap'}
            exec(compile(source, '<abe052b:' + path + '>', 'exec'), namespace)
            return namespace

        old_class = historical('scene/gaussian_model.py')['GaussianModel']
        old_render = historical('gaussian_renderer/__init__.py')['render']
        torch.manual_seed(17)
        before = torch.get_rng_state(), torch.cuda.get_rng_state()
        old_constructor = old_class(n_offsets=4, appearance_dim=0, progressive=False)
        after = torch.get_rng_state(), torch.cuda.get_rng_state()
        torch.set_rng_state(before[0]); torch.cuda.set_rng_state(before[1])
        new_constructor = GaussianModel(n_offsets=4, appearance_dim=0, progressive=False)
        new_constructor.configure_clca(SimpleNamespace(clca=False))
        self.assertTrue(torch.equal(after[0], torch.get_rng_state()))
        self.assertTrue(torch.equal(after[1], torch.cuda.get_rng_state()))
        for name in ('mlp_color', 'mlp_cov', 'mlp_opacity'):
            for old, new in zip(getattr(old_constructor, name).parameters(),
                                getattr(new_constructor, name).parameters()):
                torch.testing.assert_close(old, new, rtol=0, atol=0)

        current = GeometryCudaTests().make_model()
        current.configure_cap(SimpleNamespace(cap=True))
        old = copy.deepcopy(current)
        old.__class__ = old_class
        opt = OptimizationParams(ArgumentParser())
        opt.cap_stop = 35000
        opt.cap_quality = True
        current.training_setup(opt)
        old.training_setup(opt)
        self.assertEqual(current.cap_config, old.cap_config)
        camera = GeometryCudaTests().make_cameras()[0]
        pipe = SimpleNamespace(debug=False, compute_cov3D_python=False)
        background = torch.zeros(3, device='cuda')
        for model in (old, current):
            model.geometry.data['valid'][:] = True
            model.geometry.data['views'][:] = 4
            model.geometry.data['fit_valid'][:] = True
            model.geometry.data['radius'][:] = .1
            model.geometry.data['normal'][:, 2] = 1
        torch.manual_seed(29)
        rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        expected = old_render(camera, old, pipe, background, retain_grad=True)
        after = torch.get_rng_state(), torch.cuda.get_rng_state()
        torch.set_rng_state(rng[0]); torch.cuda.set_rng_state(rng[1])
        actual = render(camera, current, pipe, background, retain_grad=True)
        self.assertTrue(torch.equal(after[0], torch.get_rng_state()))
        self.assertTrue(torch.equal(after[1], torch.cuda.get_rng_state()))
        for key in ('render', 'scaling', 'neural_opacity', 'selection_mask', 'gs_view_mask'):
            torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)
        expected_loss = expected['render'].square().mean() + old.cap_loss(opt)
        actual_loss = actual['render'].square().mean() + current.cap_loss(opt)
        torch.testing.assert_close(expected_loss, actual_loss, rtol=0, atol=0)
        expected_loss.backward(); actual_loss.backward()
        for name in ('mlp_color', 'mlp_cov', 'mlp_opacity'):
            for x, y in zip(getattr(old, name).parameters(), getattr(current, name).parameters()):
                torch.testing.assert_close(x.grad, y.grad, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(old._anchor_mask_score_base.grad,
                                   current._anchor_mask_score_base.grad, rtol=1e-5, atol=1e-6)


if __name__ == '__main__':
    unittest.main()

