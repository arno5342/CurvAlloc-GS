"""Complete-state branching after densification; independent DTU experiment."""
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch


class ResidualColor(torch.nn.Module):
    def __init__(self, head, residual):
        super().__init__()
        self.head = head
        self.residual = residual

    def forward(self, features):
        return self.head(features) + 0.1 * torch.tanh(self.residual(features[..., :self.residual.in_features]))


def equal_tree(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_tree(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(equal_tree(x, y) for x, y in zip(a, b))
    return a == b


class Runtime:
    def __init__(self, model, opt, scene):
        from neural_experiments import AppearanceModel
        import gaussian_renderer
        self.model, self.opt, self.scene = model, opt, scene
        self.mode = os.environ.get('DTU_MULTIRATE_MODE', 'prefix')
        assert self.mode in ('prefix', 'full', 'multirate')
        self.iteration = 0
        self.first_iter = 0
        self.appearance = False
        self.audit_count = 0
        self.full_count = self.appearance_count = 0
        self.stack_ids = None
        self.prefix_seconds = 0.0
        self.output = Path(scene.model_path)
        self.appearance_model_class = AppearanceModel
        self.residual = torch.nn.Linear(model.feat_dim, model.n_offsets * 3, device='cuda')
        torch.nn.init.zeros_(self.residual.weight)
        torch.nn.init.zeros_(self.residual.bias)
        checkpoint = os.environ.get('DTU_MULTIRATE_RESUME')
        saved = None
        if checkpoint:
            saved = torch.load(checkpoint, weights_only=False)
            assert saved['iteration'] == opt.update_until
            for name, value in saved['attributes'].items():
                setattr(model, name, value)
            for name, values in saved['modules'].items():
                getattr(model, name).load_state_dict(values)
            model.training_setup(opt)
            # training_setup creates statistics; at this boundary they are no longer needed.
            for name, value in saved['attributes'].items():
                setattr(model, name, value)
            self.residual.load_state_dict(saved['residual'])
            self.first_iter = saved['iteration']
            self.stack_ids = saved['remaining_cameras']
            self.prefix_seconds = saved['prefix_loop_seconds']
        color_lr = next(g['lr'] for g in model.optimizer.param_groups if g['name'] == 'mlp_color')
        model.optimizer.add_param_group(dict(params=list(self.residual.parameters()), lr=color_lr, name='mlp_appearance_residual'))
        if saved:
            model.optimizer.load_state_dict(saved['optimizer'])
            assert equal_tree(model.optimizer.state_dict(), saved['optimizer']), 'Adam state restoration failed'
            assert all(torch.equal(getattr(model, k), v) for k, v in saved['attributes'].items() if isinstance(v, torch.Tensor))
            assert all(equal_tree(getattr(model, k).state_dict(), v) for k, v in saved['modules'].items())
            random.setstate(saved['rng_python'])
            np.random.set_state(saved['rng_numpy'])
            torch.set_rng_state(saved['rng_torch'].cpu())
            torch.cuda.set_rng_state_all([x.cpu() for x in saved['rng_cuda']])
            restored = dict(iteration=self.first_iter, optimizer_exact=True, parameters_exact=True,
                            modules_exact=True, remaining_cameras=self.stack_ids,
                            source_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
                            optimizer_steps={g['name']: [float(model.optimizer.state[p]['step'])
                                             for p in g['params'] if 'step' in model.optimizer.state[p]]
                                             for g in model.optimizer.param_groups})
            (self.output / 'restore_audit.json').write_text(json.dumps(restored, indent=2))
        self.reference = gaussian_renderer.generate_neural_gaussians
        def decode(camera, pc, visible_mask=None, is_training=False, ape_code=-1):
            if pc is not model or self.iteration <= opt.update_until:
                return self.reference(camera, pc, visible_mask, is_training, ape_code)
            if is_training and self.appearance:
                view = self.appearance_model_class(pc, self.residual)
            else:
                view = copy.copy(pc)
                view.mlp_color = ResidualColor(pc.mlp_color, self.residual)
            return self.reference(camera, view, visible_mask, is_training, ape_code)
        gaussian_renderer.generate_neural_gaussians = decode
        original_save = model.save_mlp_checkpoints
        def save(path, mode='split'):
            head = model.mlp_color
            model.mlp_color = ResidualColor(head, self.residual)
            try:
                return original_save(path, mode)
            finally:
                model.mlp_color = head
        model.save_mlp_checkpoints = save

    def remaining(self):
        if self.stack_ids is None:
            return None
        cameras = {c.image_name: c for c in self.scene.getTrainCameras()}
        return [cameras[k] for k in self.stack_ids]

    def before(self, iteration):
        self.iteration = iteration
        self.appearance = self.mode == 'multirate' and iteration > self.opt.update_until and (iteration-self.opt.update_until-1) % 3 != 0
        os.environ['DTU_COLOR_ONLY_BACKWARD'] = '1' if self.appearance else '0'
        color_lr = next(g['lr'] for g in self.model.optimizer.param_groups if g['name'] == 'mlp_color')
        next(g for g in self.model.optimizer.param_groups if g['name'] == 'mlp_appearance_residual')['lr'] = color_lr
        if iteration > self.opt.update_until:
            if self.appearance:
                self.appearance_count += 1
            else:
                self.full_count += 1
        self.snapshots = None
        if self.appearance and self.audit_count < 3:
            self.snapshots = [(p, p.detach().clone(), self.model.optimizer.state.get(p, {}).get('step', torch.tensor(0)).clone())
                              for g in self.model.optimizer.param_groups
                              if g['name'] not in ('mlp_color', 'mlp_appearance_residual') for p in g['params']]

    def before_step(self):
        if self.appearance:
            assert all(p.grad is None for g in self.model.optimizer.param_groups
                       if g['name'] not in ('mlp_color', 'mlp_appearance_residual') for p in g['params']), 'Geometry gradient leaked'

    def after_step(self, iteration, stack, elapsed_beg):
        if self.snapshots is not None:
            assert all(torch.equal(p, value) for p, value, _ in self.snapshots), 'Geometry moved on appearance step'
            assert all(torch.equal(self.model.optimizer.state.get(p, {}).get('step', torch.tensor(0)), step)
                       for p, _, step in self.snapshots), 'Frozen Adam state advanced'
            self.audit_count += 1
            self.snapshots = None
        if self.mode == 'prefix' and iteration == self.opt.update_until:
            torch.cuda.synchronize()
            model = self.model
            attrs = {}
            modules = {}
            for k, v in vars(model).items():
                if isinstance(v, torch.nn.Module):
                    modules[k] = v.state_dict()
                elif isinstance(v, (torch.Tensor, int, float, str, bool, list, tuple, type(None))):
                    attrs[k] = v
            # Full parameter objects and optimizer moments are persisted, not a PLY surrogate.
            payload = dict(iteration=iteration, attributes=attrs, modules=modules,
                           optimizer=model.optimizer.state_dict(), residual=self.residual.state_dict(),
                           remaining_cameras=[c.image_name for c in (stack or [])],
                           rng_python=random.getstate(), rng_numpy=np.random.get_state(),
                           rng_torch=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all(),
                           prefix_loop_seconds=time.perf_counter()-elapsed_beg)
            target = self.output / 'densification_complete.pt'
            torch.save(payload, target.with_suffix('.tmp'))
            target.with_suffix('.tmp').replace(target)
            print('COMPLETE_DENSIFICATION_STATE', iteration, len(model.get_anchor), flush=True)
            raise SystemExit(0)
        if iteration == self.opt.iterations:
            (self.output / 'multirate_audit.json').write_text(json.dumps(dict(
                iteration=iteration, mode=self.mode, first_iter=self.first_iter,
                full_steps=self.full_count, appearance_steps=self.appearance_count,
                appearance_parameter_and_adam_audits=self.audit_count,
                prefix_loop_seconds=self.prefix_seconds,
                optimizer_steps={g['name']: [float(self.model.optimizer.state[p]['step'])
                                 for p in g['params'] if 'step' in self.model.optimizer.state[p]]
                                 for g in self.model.optimizer.param_groups}), indent=2))


def patch(code):
    def replace(old, new):
        nonlocal code
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    replace('    if checkpoint:\n        (model_params, first_iter) = torch.load(checkpoint)\n        gaussians.restore(model_params, opt)',
            '    runtime = multirate_runtime.Runtime(gaussians, opt, scene)\n    first_iter = runtime.first_iter')
    replace('    viewpoint_stack = None', '    viewpoint_stack = runtime.remaining()')
    replace('        gaussians.update_learning_rate(iteration)',
            '        gaussians.update_learning_rate(iteration)\n        runtime.before(iteration)')
    replace('                gaussians.optimizer.step()', '                runtime.before_step()\n                gaussians.optimizer.step()')
    replace('            mark(prof, "optimizer")',
            '            mark(prof, "optimizer")\n            runtime.after_step(iteration, viewpoint_stack, elapsed_beg)')
    return code

