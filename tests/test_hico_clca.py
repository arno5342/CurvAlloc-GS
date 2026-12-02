import ast
from argparse import ArgumentParser
import copy
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from utils.hico_clca import _apply_cross_level_context


UPSTREAM = Path(os.environ.get('HICO_SOURCE', Path(__file__).resolve().parents[2] / 'github_repository/HiCo-GS'))


class SourceTests(unittest.TestCase):
    def test_original_function_ast_and_gradients(self):
        source = (UPSTREAM/'gaussian_renderer/__init__.py').read_text()
        node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
                    and n.name == '_apply_cross_level_context')
        copied = ast.parse((Path(__file__).resolve().parents[1]/'utils/hico_clca.py').read_text())
        our_node = next(n for n in copied.body if isinstance(n, ast.FunctionDef))
        reference_ast, local_ast = copy.deepcopy(node), copy.deepcopy(our_node)
        reference_ast.body = reference_ast.body[1:]
        local_ast.body = local_ast.body[1:]
        self.assertEqual(ast.dump(reference_ast), ast.dump(local_ast))
        namespace = {'torch': torch}
        exec(compile(ast.Module(body=[node], type_ignores=[]), '<official CLCA>', 'exec'), namespace)
        for ids in ([0, 0, 0], [0, 1, 2, 2], [0, 2, 5], []):
            model = SimpleNamespace(feat_dim=4, mlp_context=torch.nn.Sequential(
                torch.nn.Linear(12, 4), torch.nn.ReLU(True), torch.nn.Linear(4, 4)))
            original = copy.deepcopy(model)
            features = torch.randn(len(ids), 4, requires_grad=True)
            reference = features.detach().clone().requires_grad_(True)
            levels = torch.tensor(ids).reshape(-1, 1)
            a = _apply_cross_level_context(model, features, levels)
            b = namespace['_apply_cross_level_context'](original, reference, levels)
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            a.sum().backward(); b.sum().backward()
            torch.testing.assert_close(features.grad, reference.grad, rtol=0, atol=0)
            for x, y in zip(model.mlp_context.parameters(), original.mlp_context.parameters()):
                torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0, equal_nan=True)


@unittest.skipUnless(torch.cuda.is_available(), 'CLCA integration requires CUDA')
class CudaTests(unittest.TestCase):
    def model(self, enabled=True):
        from test_geometry_adaptive import GeometryCudaTests
        model = GeometryCudaTests().make_model()
        model.configure_clca(SimpleNamespace(clca=enabled))
        model.configure_cap(SimpleNamespace(cap=True))
        from arguments import OptimizationParams
        opt = OptimizationParams(ArgumentParser())
        model.training_setup(opt)
        return model, opt

    def test_disabled_configuration_preserves_rng(self):
        model, _ = self.model(False)
        state = torch.cuda.get_rng_state()
        model.configure_clca(SimpleNamespace(clca=False))
        self.assertTrue(torch.equal(torch.cuda.get_rng_state(), state))
        self.assertIsNone(model.mlp_context)
        self.assertNotIn('mlp_context', [g['name'] for g in model.optimizer.param_groups])

    def test_render_gradients_optimizer_prune_restore_export(self):
        from test_geometry_adaptive import GeometryCudaTests
        from gaussian_renderer import render
        model, opt = self.model()
        camera = GeometryCudaTests().make_cameras()[0]
        pipe = SimpleNamespace(debug=False, compute_cov3D_python=False)
        bg = torch.zeros(3, device='cuda')
        before = {k: v.clone() for k, v in model.mlp_context.state_dict().items()}
        result = render(camera, model, pipe, bg, retain_grad=True)
        result['render'].sum().backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.mlp_context.parameters()), 0)
        model.update_learning_rate(120)
        groups = {g['name']: g for g in model.optimizer.param_groups}
        self.assertEqual(groups['mlp_context']['lr'], groups['mlp_color']['lr'])
        model.optimizer.step(); model.optimizer.zero_grad(set_to_none=True)
        self.assertTrue(any(not torch.equal(v, model.mlp_context.state_dict()[k]) for k, v in before.items()))
        prune = torch.zeros(len(model._anchor), dtype=torch.bool, device='cuda'); prune[0] = True
        with torch.no_grad():
            model.prune_anchor(prune)
        self.assertEqual(model.clca_audit['removed_visible'], 1)
        self.assertEqual(len(model._clca_visible), len(model._anchor))
        restored, _ = self.model()
        restored.restore(model.capture(), opt)
        self.assertEqual(restored.clca_audit, model.clca_audit)
        with tempfile.TemporaryDirectory() as tmp:
            model.save_mlp_checkpoints(tmp)
            restored.load_mlp_checkpoints(tmp)
            self.assertTrue((Path(tmp)/'context_mlp.pt').is_file())
            model.eval(); restored.eval()
            with torch.no_grad():
                torch.testing.assert_close(render(camera, model, pipe, bg)['render'],
                                           render(camera, restored, pipe, bg)['render'], rtol=0, atol=0)
        disabled, _ = self.model(False)
        with self.assertRaisesRegex(ValueError, 'CLCA'):
            disabled.restore(model.capture(), opt)


if __name__ == '__main__':
    unittest.main()
