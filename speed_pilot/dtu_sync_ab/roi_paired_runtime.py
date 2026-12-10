"""Paired full-resolution ROI experiment with exact shared Adam snapshots."""
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from region_budget_runtime import RegionBudget, masked_losses, tile_block


class PairedRun:
    def __init__(self, model, opt, scene):
        self.model, self.opt, self.scene = model, opt, scene
        self.out = Path(scene.model_path)
        self.mode = os.environ.get("DTU_PAIRED_MODE","prefix")
        assert self.mode in {"prefix","F","U","R","RC"}
        self.seed = int(os.environ.get("DTU_PAIRED_SEED","0"))
        self.first = 0
        self.budget = RegionBudget("region",0,0,opt.update_until)
        self.patch_rng = random.Random(4200+self.seed)
        self.camera_rng = random.Random(26000+self.seed)
        self.records, self.gradients = [], []
        self.risk_seconds = 0.
        self.gradient_samples = []
        self.timeline = []
        self.save_seconds = 0.
        self.finish = 27000
        if self.mode != "prefix":
            path = Path(os.environ["DTU_PAIRED_CHECKPOINT"])
            state = torch.load(path,weights_only=False)
            assert state["iteration"] == opt.update_until == 25000
            for name,value in state["attributes"].items():
                setattr(model,name,value)
            for name,weights in state["modules"].items():
                getattr(model,name).load_state_dict(weights)
            model.training_setup(opt)
            model.anchor_demon = state["attributes"]["anchor_demon"]
            for name in ("opacity_accum","offset_gradient_accum","offset_denom"):
                delattr(model,name)
            model.optimizer.load_state_dict(state["optimizer"])
            from multirate_runtime import equal_tree
            assert equal_tree(model.optimizer.state_dict(),state["optimizer"])
            assert all(equal_tree(getattr(model,name).state_dict(),weights) for name,weights in state["modules"].items())
            mismatches = [k for k,v in state["attributes"].items() if isinstance(v,torch.Tensor) and not torch.equal(getattr(model,k),v)]
            assert not mismatches, mismatches
            random.setstate(state["python_rng"]);np.random.set_state(state["numpy_rng"])
            torch.set_rng_state(state["torch_rng"].cpu())
            torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda_rng"]])
            self.first = state["iteration"]
            self.out.joinpath("restore_audit.json").write_text(json.dumps(dict(
                source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),optimizer_exact=True,
                module_exact=True,parameter_exact=True,anchor_count=len(model.get_anchor),
                iteration=self.first,seed=self.seed,mode=self.mode),indent=2))

    def save_prefix(self, iteration, elapsed):
        model = self.model
        attributes,modules = {},{}
        for name,value in vars(model).items():
            if isinstance(value,torch.nn.Module):
                modules[name] = value.state_dict()
            elif isinstance(value,(torch.Tensor,int,float,str,bool,list,tuple,type(None))):
                attributes[name] = value
        state = dict(iteration=iteration,attributes=attributes,modules=modules,
                     optimizer=model.optimizer.state_dict(),python_rng=random.getstate(),
                     numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all(),prefix_seconds=elapsed)
        target = self.out/"complete_25000.pt"
        torch.save(state,target.with_suffix(".tmp"))
        target.with_suffix(".tmp").replace(target)

    def pick(self, camera, step):
        self.probe = self.mode != "prefix" and step%2==0
        self.quad = None; self.weight = 1.
        if self.mode == "prefix":
            return
        start = time.perf_counter()
        probability = np.full(4,.25)
        if self.mode in ("R","RC") and camera.uid in self.budget.cameras:
            risk = []
            for keys,_ in self.budget.cameras[camera.uid]:
                values = [self.budget.regions[key][1] for key in keys if key in self.budget.regions]
                risk.append(float(np.mean(values)) if values else 0.)
            risk = np.asarray(risk)
            if np.isfinite(risk).all() and risk.sum()>0 and np.ptp(risk)>0:
                probability = .125+.5*risk/risk.sum()
        if step%2==1 and self.mode != "F":
            draw = self.patch_rng.random()
            self.quad = min(int(np.searchsorted(np.cumsum(probability),draw,side="right")),3)
            (l,t,r,b),_,tiles = tile_block(camera,self.quad)
            pixels = (r-l)*(b-t)
            if self.mode in ("U","RC"):
                self.weight = pixels/(camera.image_width*camera.image_height*probability[self.quad])
            self.tiles = tiles
        self.records.append(dict(iteration=step,camera=camera.image_name,quadrant=self.quad,
                                 probability=probability.tolist(),weight=self.weight))
        self.risk_seconds += time.perf_counter()-start

    def observe(self,camera,package,target):
        if self.probe:
            start = time.perf_counter()
            self.budget.update(camera,package,target)
            self.risk_seconds += time.perf_counter()-start

    def note_gradient(self, step):
        if self.mode == "prefix" or step%31:
            return
        variables = [p.grad for g in self.model.optimizer.param_groups for p in g["params"] if p.grad is not None]
        self.gradient_samples.append((step,torch.stack([x.detach().norm().square() for x in variables]).sum().sqrt()))

    def finish_record(self, began):
        torch.cuda.synchronize()
        self.out.joinpath("paired_audit.json").write_text(json.dumps(dict(
            mode=self.mode, seed=self.seed, first=self.first, final=self.finish,
            anchors=len(self.model.get_anchor), elapsed_loop_seconds=time.perf_counter()-began-self.save_seconds,
            checkpoint_seconds=self.save_seconds, peak_bytes=torch.cuda.max_memory_allocated(), timeline=self.timeline,
            risk_seconds=self.risk_seconds, regions=len(self.budget.regions),
            risk_refreshes=self.budget.stats["observations"],
            samples=self.records, gradient_norms=[(step,float(g)) for step,g in self.gradient_samples]),indent=2))


def patch(code):
    def replace(old,new):
        nonlocal code
        assert code.count(old)==1,old
        code=code.replace(old,new)
    replace("    viewpoint_stack = None",'''    paired = roi_experiment.PairedRun(gaussians,opt,scene)
    first_iter = paired.first
    viewpoint_stack = None''')
    key="        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))"
    replace(key,'''        camera_index = randint(0, len(viewpoint_stack)-1) if paired.mode=="prefix" else paired.camera_rng.randrange(len(viewpoint_stack))
        viewpoint_cam = viewpoint_stack.pop(camera_index)
        paired.pick(viewpoint_cam,iteration)''')
    key="        render_pkg = render(viewpoint_cam, gaussians, pipe, background, visible_mask=voxel_visible_mask, retain_grad=retain_grad)"
    replace(key,'''        if paired.quad is not None:
            os.environ["DTU_ACTIVE_TILE_RECT"] = ",".join(map(str,paired.tiles))
        try:
            render_pkg = render(viewpoint_cam, gaussians, pipe, background,visible_mask=voxel_visible_mask,
                                retain_grad=retain_grad,render_depth=paired.probe,detach_depth=True)
        finally:
            os.environ.pop("DTU_ACTIVE_TILE_RECT",None)''')
    replace("        ssim_loss = (1.0 - training_ssim(image, gt_image))",'''        if paired.quad is None:
            ssim_loss = (1.0 - training_ssim(image, gt_image))
        else:
            Ll1,ssim_loss = roi_experiment.masked_losses(image,gt_image,viewpoint_cam,paired.quad)
            Ll1,ssim_loss = paired.weight*Ll1,paired.weight*ssim_loss
        paired.observe(viewpoint_cam,render_pkg,gt_image)''')
    replace("        loss.backward()","        loss.backward()\n        paired.note_gradient(iteration)")
    replace('            if (iteration in saving_iterations):',
            '            if (iteration in saving_iterations) and paired.mode=="prefix" and iteration!=opt.update_until:')
    replace('            mark(prof, "optimizer")','''            mark(prof, "optimizer")
            if paired.mode=="prefix" and iteration==opt.update_until:
                torch.cuda.synchronize()
                scene.save(iteration)
                paired.save_prefix(iteration,time.perf_counter()-elapsed_beg)
                raise SystemExit(0)
            if paired.mode!="prefix" and iteration%500==0:
                torch.cuda.synchronize()
                paired.timeline.append((iteration,time.perf_counter()-elapsed_beg-paired.save_seconds))
            if paired.mode!="prefix" and iteration in (25500,26000,26500,27000):
                saving = time.perf_counter()
                scene.save(iteration)
                torch.cuda.synchronize()
                paired.save_seconds += time.perf_counter()-saving
            if paired.mode!="prefix" and iteration==paired.finish:
                paired.finish_record(elapsed_beg)
                raise SystemExit(0)''')
    return code
