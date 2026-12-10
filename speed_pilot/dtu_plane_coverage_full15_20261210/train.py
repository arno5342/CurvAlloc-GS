"""From-scratch 40k training; finite-patch intervention only after densification.

Independent runtime wrapper. The production entry and renderer are not edited.
"""
import os,sys,json,time,random
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
folder=Path(__file__).resolve().parent
sys.path[:0]=[str(folder/'source'),str(folder.parent/'dtu_sync_ab')]
import roi_paired_runtime as runtime
from variants import Constraint,METHOD
assert METHOD=='coverage_photo_strong'
Base=runtime.PairedRun;original_patch=runtime.patch

class Run(Base):
    def __init__(self,model,opt,scene):
        super().__init__(model,opt,scene)
        self.mode='prefix'  # all steps are native full-image steps; no ROI scheduling
        self.finish=int(os.environ.get('DTU_FULL_FINISH','40000'))
        if not os.environ.get('DTU_FULL_SMOKE'):assert self.first==0 and self.finish==40000
        self.constraint=Constraint(SimpleNamespace(lambda_plane=.01,lambda_plane_normal=.001,
          plane_loss_interval=5,plane_distance_interval=5,plane_normal_interval=5,
          plane_refresh_interval=200,plane_max_patches=512,plane_cache_views=4,
          plane_sample_stride=16,plane_loss_start=25001,plane_loss_window=15))
        self.constraint.cameras=scene.getTrainCameras()
        self.fit_seconds=0.;self.plane_seconds=0.;self.logs=[]
        self.out.joinpath('full_initialization.json').write_text(json.dumps(dict(
          from_scratch=self.first==0,first=self.first,finish=self.finish,seed=self.seed,
          method=METHOD,plane_first_active=25005,roi=False,geometry_frequency_skipping=False,
          initial_anchors=len(model.get_anchor),smoke=bool(os.environ.get('DTU_FULL_SMOKE'))),indent=2))

    def pick(self,camera,step):
        self.quad=None;self.weight=1.;self.probe=self.constraint.needs_depth(step)
        self.records.append(dict(iteration=step,camera=camera.image_name,quadrant=None))

    def observe(self,camera,package,target):
        if self.probe:
            t=time.perf_counter();self.constraint.update(package,camera,self.records[-1]['iteration'])
            self.fit_seconds+=time.perf_counter()-t

    def geometry_loss(self,package,model,visible,step):
        a,b=self.constraint.scheduled_losses(step)
        if not(a or b):return package['render'].new_zeros(())
        t=time.perf_counter();d,n,stats=self.constraint.loss_components(package,model,visible,distance_due=a,normal_due=b)
        self.plane_seconds+=time.perf_counter()-t
        self.logs.append(dict(iteration=step,distance=float(d.detach()),normal=float(n.detach()),**stats))
        return .01*d+.001*n

    def save_prefix(self,iteration,elapsed):
        attributes={};modules={}
        for name,value in vars(self.model).items():
            if isinstance(value,torch.nn.Module):modules[name]=value.state_dict()
            elif isinstance(value,(torch.Tensor,int,float,str,bool,list,tuple,type(None))):attributes[name]=value
        state=dict(iteration=iteration,attributes=attributes,modules=modules,
          optimizer=self.model.optimizer.state_dict(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),
          torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
          camera_stack_names=self.camera_stack_names,plane_cache=self.constraint.cache,
          plane_last_refresh=self.constraint.last_refresh,elapsed_seconds=elapsed,seed=self.seed)
        target=self.out/f'complete_{iteration}.pt';tmp=target.with_suffix('.tmp')
        torch.save(state,tmp);tmp.replace(target)

    def finish_record(self,began):
        super().finish_record(began)
        self.out.joinpath('plane_audit.json').write_text(json.dumps(dict(method=METHOD,
          first=self.first,final=self.finish,fit_seconds=self.fit_seconds,plane_seconds=self.plane_seconds,
          steps=self.logs,assignment=self.constraint.steps,photo=self.constraint.photo_logs,
          coverage=self.constraint.coverage_logs),indent=2,allow_nan=False))
        wall=time.perf_counter()-began
        self.out.joinpath('full_training_audit.json').write_text(json.dumps(dict(
          from_scratch=self.first==0,first=self.first,final=self.finish,samples=len(self.records),
          plane_steps=len(self.logs),plane_first=self.logs[0]['iteration'] if self.logs else None,
          training_loop_wall_including_checkpoints_seconds=wall,
          training_loop_excluding_checkpoint_seconds=wall-self.save_seconds,
          checkpoint_seconds=self.save_seconds,anchors=len(self.model.get_anchor),
          peak_bytes=torch.cuda.max_memory_allocated()),indent=2))

def patch(code):
    code=original_patch(code).replace("        saveRuntimeCode(os.path.join(args.model_path, 'backup'))","        pass")
    stop='''            if paired.mode=="prefix" and iteration==opt.update_until:
                torch.cuda.synchronize()
                scene.save(iteration)
                paired.save_prefix(iteration,time.perf_counter()-elapsed_beg)
                raise SystemExit(0)
'''
    assert code.count(stop)==1;code=code.replace(stop,'')
    # Only the independent checkpoint branch below writes models.
    save='if (iteration in saving_iterations) and paired.mode=="prefix" and iteration!=opt.update_until:'
    assert code.count(save)==1;code=code.replace(save,'if False:')
    key='        loss.backward()';assert code.count(key)==1
    code=code.replace(key,'        loss = loss + paired.geometry_loss(render_pkg,gaussians,voxel_visible_mask,iteration)\n'+key)
    mark='            mark(prof, "optimizer")';assert code.count(mark)==1
    return code.replace(mark,mark+'''
            if iteration in (10000,20000,25000,paired.finish):
                torch.cuda.synchronize()
                saving=time.perf_counter()
                if iteration in (25000,paired.finish):scene.save(iteration)
                paired.camera_stack_names=[camera.image_name for camera in viewpoint_stack] if viewpoint_stack else []
                paired.save_prefix(iteration,time.perf_counter()-elapsed_beg)
                torch.cuda.synchronize()
                paired.save_seconds+=time.perf_counter()-saving
            if iteration%1000==0:
                torch.cuda.synchronize()
                paired.timeline.append((iteration,time.perf_counter()-elapsed_beg-paired.save_seconds))
                paired.out.joinpath('progress.json').write_text(json.dumps(dict(iteration=iteration,target=paired.finish,
                    elapsed_seconds=time.perf_counter()-elapsed_beg,anchors=len(gaussians.get_anchor))))
            if iteration==paired.finish:
                paired.finish_record(elapsed_beg)
                raise SystemExit(0)
''')

runtime.PairedRun=Run;runtime.patch=patch
entry=folder.parent/'dtu_sync_ab/train_roi_paired.py'
exec(compile(entry.read_text(),str(entry),'exec'),dict(__name__='__main__',__file__=str(entry)))
