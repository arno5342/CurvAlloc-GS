"""Bounded detached plane teacher correction from training-image NCC.

Classical plane-sweep photometric matching; this module makes no novelty claim.
"""
import math
import torch
import torch.nn.functional as F

def sample(camera,points):
    matrix=camera.world_view_transform.to(points)
    c=points@matrix[:3,:3]+matrix[3,:3]
    h,w=camera.image_height,camera.image_width
    fx=w/(2*math.tan(camera.FoVx/2));fy=h/(2*math.tan(camera.FoVy/2))
    z=c[...,2];u=fx*c[...,0]/z.clamp_min(1e-8)+(w-1)/2;v=fy*c[...,1]/z.clamp_min(1e-8)+(h-1)/2
    valid=(z>0)&(u>=0)&(u<=w-1)&(v>=0)&(v<=h-1)
    grid=torch.stack((2*u/(w-1)-1,2*v/(h-1)-1),-1)
    shape=points.shape[:-1]
    grid=grid.reshape(1,-1,shape[-1],2)
    image=camera.original_image[:3].to(points).mean(0,keepdim=True)[None]
    value=F.grid_sample(image,grid,align_corners=True,padding_mode='zeros')[0,0].reshape(shape)
    return value,valid

@torch.no_grad()
def refine(patches,reference,neighbors,trusted=True):
    corners=patches['corners'];p=len(corners)
    if not p or len(neighbors)<2:return patches,dict(patches=p,accepted=0,reason='insufficient patches or neighbors')
    t=torch.linspace(0,1,7,device=corners.device,dtype=corners.dtype)
    a,b=torch.meshgrid(t,t,indexing='ij');a=a.flatten()[None,:,None];b=b.flatten()[None,:,None]
    points=corners[:,0,None]+a*(corners[:,1,None]-corners[:,0,None])+b*(corners[:,3,None]-corners[:,0,None])
    src,src_valid=sample(reference,points)
    centered=src-src.mean(-1,keepdim=True);variance=centered.square().mean(-1)
    scales=torch.linspace(.95,1.05,17,device=corners.device,dtype=corners.dtype)
    center=reference.camera_center.to(corners)
    world=center+(points[:,None]-center)*scales[None,:,None,None]
    scores=[];valids=[]
    for camera in neighbors:
        target,valid=sample(camera,world)
        common=valid&src_valid[:,None]
        count=common.sum(-1).clamp_min(1)
        first=src[:,None].expand_as(target)
        first=(first-(first*common).sum(-1,keepdim=True)/count[...,None])*common
        second=(target-(target*common).sum(-1,keepdim=True)/count[...,None])*common
        energy1=first.square().sum(-1);energy2=second.square().sum(-1)
        ncc=(first*second).sum(-1)/(energy1*energy2).sqrt().clamp_min(1e-8)
        good=(count>=45)&(energy1/count>1e-4)&(energy2/count>1e-4)
        scores.append((1-ncc.clamp(-1,1)).masked_fill(~good,2.))
        valids.append(good)
    # Require two independently valid target views, aggregate by median.
    costs=torch.stack(scores).median(0).values
    enough=torch.stack(valids).sum(0)>=2
    costs=costs.masked_fill(~enough,2.)
    best,index=costs.min(1);baseline=costs[:,8]
    accepted=(best<2)&(variance>1e-4)&(baseline<2)
    if trusted:accepted &= (index>0)&(index<16)&(best<.4)&((baseline-best)>.03)
    scale=torch.where(accepted,scales[index],torch.ones_like(best))
    result=dict(patches)
    result['corners']=center+(corners-center)*scale[:,None,None]
    result['offset']=scale*patches['offset']+(scale-1)*(patches['normal']*center).sum(1)
    return result,dict(patches=p,accepted=int(accepted.sum()),moved=int((accepted&(index!=8)).sum()),mean_abs_scale_change=float((scale-1).abs().mean()),
        mean_ncc_improvement=float((baseline-best)[accepted].mean()) if accepted.any() else 0.,
        boundary_minima=int(((index==0)|(index==16)).sum()),texture_eligible=int((variance>1e-4).sum()))
