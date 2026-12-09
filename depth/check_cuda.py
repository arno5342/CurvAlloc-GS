"""Exercise the loss channel and its explicit CUDA gradient at a center pixel."""
import json
import math
import os
from pathlib import Path
import sys

import torch

root = Path(__file__).resolve().parent
sys.path[:0] = [str(root/"rasterizer"), str(root.parent)]
from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from utils.graphics_utils import getProjectionMatrix

device = "cuda"
P = getProjectionMatrix(znear=.2,zfar=100.,fovX=math.pi/2,fovY=math.pi/2).to(device).T.contiguous()
setting = GaussianRasterizationSettings(
    17,17,1.,1.,torch.zeros(3,device=device),1.,torch.eye(4,device=device),P,
    0,torch.zeros(3,device=device),False,False)
raster = GaussianRasterizer(setting)

def render(threshold, depths, opacity):
    os.environ["DTU_CONVERGENCE_THRESHOLD"] = str(threshold)
    xyz=torch.tensor([[0.,0.,z] for z in depths],device=device,requires_grad=True)
    view=torch.zeros_like(xyz,requires_grad=True)
    op=torch.tensor(opacity,device=device,requires_grad=True).reshape(-1,1)
    scales=torch.full((len(depths),2),.15,device=device,requires_grad=True)
    rot=torch.tensor([[1.,0.,0.,0.]]*len(depths),device=device,requires_grad=True)
    colors=torch.ones_like(xyz,requires_grad=True)
    rgb, radii, aux = raster(xyz,view,op,colors_precomp=colors,scales=scales,rotations=rot)
    loss=aux[6,8,8]
    gradients=torch.autograd.grad(loss,(xyz,op))
    assert all(torch.isfinite(t).all() for t in gradients)
    return rgb.detach(), aux[:6].detach(), float(loss.detach()), [g.detach().cpu().tolist() for g in gradients]

normal=render(0.,[1.,1.1],[.3,.3])
conv=render(.25,[1.,1.1],[.3,.3])
assert torch.equal(normal[0],conv[0]) and torch.equal(normal[1],conv[1])
assert abs(conv[2]-.01)<1e-6,conv[2]
assert all(abs(a-b)<1e-6 for a,b in zip([x[2] for x in conv[3][0]],[-.2,.25])),conv[3]
assert all(v[0]==0 for v in conv[3][1]),conv[3]
assert render(.05,[1.,1.1],[.3,.3])[2]==0
assert render(.25,[1.,1.1],[.95,.3])[2]==0
report={"color_and_standard_aux_equal":True,"convergence_value":conv[2],
        "depth_gradients":[x[2] for x in conv[3][0]],"opacity_gradients":conv[3][1],
        "large_gap_rejected":True,"behind_transmittance_gate_rejected":True}
Path(sys.argv[1]).parent.mkdir(parents=True,exist_ok=True)
Path(sys.argv[1]).write_text(json.dumps(report,indent=2))
print(report)
