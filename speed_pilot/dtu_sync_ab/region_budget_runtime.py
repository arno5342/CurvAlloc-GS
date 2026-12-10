"""Independent region-budget schedule with full-coordinate native ROI rendering."""
from collections import Counter
import copy
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F


def tile_block(camera, quadrant):
    w,h = camera.image_width,camera.image_height
    mx,my = w//2,h//2
    x0,x1 = (0,mx) if quadrant%2==0 else (mx,w)
    y0,y1 = (0,my) if quadrant<2 else (my,h)
    left,top = max(0,x0-5),max(0,y0-5)
    right,bottom = min(w,x1+5),min(h,y1+5)
    tiles = left//16,top//16,(right+15)//16,(bottom+15)//16
    return (x0,y0,x1,y1),(left,top,right,bottom),tiles


def masked_losses(image, target, camera, quadrant):
    from speed_pilot.dtu_sync_ab.tile_crop import weighted_loss
    core, box, _ = tile_block(camera,quadrant)
    x0,y0,x1,y1 = core
    l,t,r,b = box
    weights = image.new_zeros((b-t,r-l))
    weights[y0-t:y1-t,x0-l:x1-l] = 1
    return weighted_loss(image[:,t:b,l:r],target[:,t:b,l:r],weights,(x1-x0)*(y1-y0))


class RegionBudget:
    def __init__(self, mode, coarse_steps, refinement_start, update_until):
        self.mode = mode
        self.coarse_steps = coarse_steps
        self.refinement_start = refinement_start
        self.update_until = update_until
        self.rng = random.Random(0)
        self.half = {}
        self.regions = {}
        self.cameras = {}
        self.sample_cache = {}
        self.stats = Counter()
        self.protected_choices = 0
        self.probe_seconds = 0.

    def half_camera(self, camera):
        if camera.uid not in self.half:
            small = copy.copy(camera)
            small.image_height = camera.image_height//2
            small.image_width = camera.image_width//2
            small.original_image = F.interpolate(camera.original_image[None].cuda(),
                size=(small.image_height,small.image_width),mode="area")[0]
            self.half[camera.uid] = small
        return self.half[camera.uid]

    def choose(self, camera, step):
        if self.mode == "full":
            return camera, None, False
        if step <= self.coarse_steps:
            # One full-resolution TRAINING iteration every four steps.
            # Extra probes use the current training camera, no test image.
            if step%4:
                return self.half_camera(camera), None, step%31==1
            return camera,None,True
        if self.mode not in {"region","uniform"} or step <= max(self.refinement_start,self.update_until):
            return camera,None,step%23==0
        if step%4==0:
            return camera,None,True
        if self.mode == "uniform" or self.rng.random()<.25 or camera.uid not in self.cameras:
            return camera,self.rng.randrange(4),False
        quads = self.cameras[camera.uid]
        scores = []
        for keys, cost in quads:
            values = [self.regions[k] for k in keys if k in self.regions]
            if not values:
                scores.append((False,0.))
                continue
            risk = np.mean([v[1] for v in values])
            # Fixed guardrail gives a protected patch priority over RGB demand.
            scores.append((risk>.18,np.mean([v[0] for v in values])/max(cost,.05)))
        if max(scores)[0]:
            self.protected_choices += 1
        return camera,max(range(4),key=lambda i:scores[i]),False

    @torch.no_grad()
    def update(self, camera, package, target):
        k = camera.uid
        if k not in self.sample_cache:
            h,w = target.shape[-2:]
            y = ((torch.arange(16,device="cuda")+.5)*h/16).long()
            x = ((torch.arange(20,device="cuda")+.5)*w/20).long()
            yy,xx = torch.meshgrid(y,x,indexing="ij")
            rays = torch.stack((((2*xx+1)/w-1)*math.tan(camera.FoVx/2),
                                ((2*yy+1)/h-1)*math.tan(camera.FoVy/2),torch.ones_like(xx)),dim=-1)
            self.sample_cache[k] = yy,xx,rays,torch.linalg.inv(camera.world_view_transform)
        yy,xx,rays,inverse = self.sample_cache[k]
        alpha = package["alpha"].detach()[0,yy,xx]
        median = package["median_depth"].detach()[0,yy,xx]
        expected = package["depth"].detach()[0,yy,xx]
        error = (package["render"].detach()[:,yy,xx]-target[:,yy,xx]).abs().mean(dim=0)
        shift = (median-expected).abs()/median.clamp_min(1e-5)
        # Depth-distribution disagreement is a risk proxy, not a connection label.
        risk = ((shift > .02) | (alpha < .8)).float()
        world = torch.cat((rays*median[...,None],torch.ones_like(median[...,None])),dim=-1) @ inverse
        rows = torch.cat((world[:,:,:3],error[...,None],risk[...,None],alpha[...,None],median[...,None]),dim=-1).cpu().numpy()
        quads = [[set(), .0] for _ in range(4)]
        for iy, row in enumerate(rows):
            for ix, (wx,wy,wz,err,r,a,z) in enumerate(row):
                if not np.isfinite(z) or z<=0 or a<=.1:
                    continue
                # One fixed world-space octree scale, so different views share IDs.
                region = (math.floor(wx/.0625),math.floor(wy/.0625),math.floor(wz/.0625))
                old = self.regions.get(region,(float(err),float(r)))
                self.regions[region] = (.9*old[0]+.1*float(err),.9*old[1]+.1*float(r))
                q = (2 if iy>=8 else 0)+(1 if ix>=10 else 0)
                quads[q][0].add(region)
                quads[q][1] += float(a)/80
        self.cameras[k] = quads
        self.stats["observations"] += 1

    def report(self,path):
        data = dict(counts=dict(self.stats), regions=len(self.regions),
                    protected_choices=self.protected_choices,extra_probe_seconds=self.probe_seconds)
        Path(path).write_text(json.dumps(data,indent=2))


def patch(code):
    def replace(old,new):
        nonlocal code
        assert code.count(old)==1,old
        code=code.replace(old,new)

    replace("    viewpoint_stack = None",'''    budget = region_budget.RegionBudget(
        os.environ.get("DTU_REGION_MODE","full"), int(os.environ.get("DTU_REGION_COARSE","4000")),
        int(os.environ.get("DTU_REGION_REFINE","25000")), opt.update_until)
    viewpoint_stack = None''')
    key = "        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))"
    replace(key,key+'''
        full_camera = viewpoint_cam
        viewpoint_cam, quadrant, observe = budget.choose(full_camera, iteration)
        budget.stats["roi" if quadrant is not None else "half" if viewpoint_cam is not full_camera else "full"] += 1''')
    key = "        render_pkg = render(viewpoint_cam, gaussians, pipe, background, visible_mask=voxel_visible_mask, retain_grad=retain_grad)"
    replace(key,'''        if quadrant is not None:
            roi = region_budget.tile_block(viewpoint_cam, quadrant)[2]
            os.environ["DTU_ACTIVE_TILE_RECT"] = ",".join(map(str, roi))
        try:
            render_pkg = render(viewpoint_cam, gaussians, pipe, background, visible_mask=voxel_visible_mask,
                                retain_grad=retain_grad, render_depth=observe and viewpoint_cam is full_camera, detach_depth=True)
        finally:
            os.environ.pop("DTU_ACTIVE_TILE_RECT",None)''')
    replace("        ssim_loss = (1.0 - training_ssim(image, gt_image))",'''        if quadrant is not None:
            Ll1, ssim_loss = region_budget.masked_losses(image,gt_image,viewpoint_cam,quadrant)
        else:
            ssim_loss = (1.0 - training_ssim(image, gt_image))
        if observe:
            with torch.no_grad():
                if viewpoint_cam is full_camera:
                    budget.update(full_camera,render_pkg,gt_image)
                else:
                    _probe_started = time.perf_counter()
                    mask = prefilter_voxel(full_camera,gaussians,pipe,background)
                    full_probe = render(full_camera,gaussians,pipe,background,visible_mask=mask,
                                        render_depth=True,detach_depth=True)
                    budget.update(full_camera,full_probe,full_camera.original_image.cuda())
                    del full_probe
                    budget.stats["extra_full_probe"] += 1
                    budget.probe_seconds += time.perf_counter()-_probe_started''')
    replace('        if iteration % 500 == 0 or iteration == opt.iterations:',
            '''        if iteration % 500 == 0 or iteration == opt.iterations:
            budget.report(os.path.join(dataset.model_path,"region_budget_audit.json"))''')
    return code
