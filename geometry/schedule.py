"""Geometry supervision and checkpoint schedule for the R+L protocol."""

import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from .second_order_constraint import Constraint
from utils.surfel_regularization import DIST_START, NORMAL_START

MODE = "depth_plane"


class Pilot:
    def __init__(self, model, opt, scene):
        self.model, self.opt, self.scene = model, opt, scene
        self.out = Path(scene.model_path)
        self.finish = opt.iterations
        self.first = 0
        self.stack_names = []

        self.cameras = []
        self.plane_steps = []
        self.began = time.perf_counter()
        self.save_seconds = 0.0

        assert not os.getenv("HISTORY_CHECKPOINT") and not model.optimizer.state
        assert opt.update_until == 25000
        self.constraint = Constraint(opt)
        interval = opt.plane_loss_interval
        start = self.constraint.opt.plane_loss_start
        self.first_plane_step = ((start + interval - 1) // interval) * interval
        self.constraint.cameras = scene.getTrainCameras()
        self.constraint.output_directory = self.out
        self.geometry = dict(
            method="2dgs",
            distortion_first=DIST_START if opt.lambda_dist else None,
            normal_first=NORMAL_START if opt.lambda_normal else None,
            lambda_dist=opt.lambda_dist,
            lambda_normal=opt.lambda_normal,
            depth_ratio=opt.depth_ratio,
        )
        self.out.joinpath("restore_audit.json").write_text(
            json.dumps(
                dict(
                    first=0,
                    target=self.finish,
                    from_scratch=True,
                    loaded_checkpoint=False,
                    initial_anchors=len(model.get_anchor),
                    optimizer_states=len(model.optimizer.state),
                    densify_until=opt.update_until,
                )
            )
        )
        from utils.log_radius_bridge import install

        install(model)
        self.out.joinpath("schedule_config.json").write_text(
            json.dumps(
                dict(
                    from_scratch=True,
                    geometry=self.geometry,
                    plane_start=self.first_plane_step,
                    plane_loss_interval=interval,
                    lambda_plane=opt.lambda_plane,
                    lambda_plane_normal=opt.lambda_plane_normal,
                    veto_start=30001,
                    center_only_after=35000,
                    cover=[0.01, 0.005],
                    target=self.finish,
                )
            )
        )

    def remaining(self):
        by_name = {c.image_name: c for c in self.scene.getTrainCameras()}
        return [by_name[n] for n in self.stack_names] or None

    def observe_and_loss(self, camera, package, visible, step):
        assert step == len(self.cameras) + 1
        os.environ["LATE_ARM"] = "RL" if step > 35000 else "BASE"
        self.cameras.append((step, camera.image_name))
        self.constraint.current_step = step
        if self.constraint.needs_depth(step):
            aux = package["detail"]
            a = package["alpha"].detach()
            if len(aux) == 4:
                good = aux[0:1] > 0.2 * a.clamp_min(1e-6)
                depth = torch.where(
                    good, aux[1:2] / aux[:1].clamp_min(1e-8), torch.zeros_like(a)
                )
                assert torch.isfinite(depth).all()
                package = dict(package, depth=depth)
                with (self.out / "geo.jsonl").open("a") as log:
                    print(
                        json.dumps(
                            dict(
                                step=step,
                                camera=camera.image_name,
                                low=float(aux[2].sum() / a.sum().clamp_min(1)),
                                trusted=float(aux[0].sum() / a.sum().clamp_min(1)),
                                valid=int(good.sum()),
                            )
                        ),
                        file=log,
                    )
            else:
                assert not a.any()
            os.environ["PHOTO_ARM"] = "veto" if step > 30000 else "fixed"
            self.constraint.update(package, camera, step)

            if (
                self.constraint.photo_logs
                and self.constraint.photo_logs[-1]["iteration"] == step
            ):
                with (self.out / "photo.jsonl").open("a") as log:
                    print(
                        json.dumps(
                            dict(
                                arm=os.environ["PHOTO_ARM"],
                                **self.constraint.photo_logs[-1],
                            )
                        ),
                        file=log,
                    )
        a, b = self.constraint.scheduled_losses(step)
        if not (a or b):
            return package["render"].new_zeros(())
        d, n, stats = self.constraint.loss_components(
            package, self.model, visible, distance_due=a, normal_due=b
        )
        self.plane_steps.append(
            dict(
                iteration=step,
                distance=float(d.detach()),
                normal=float(n.detach()),
                **stats,
            )
        )
        return self.opt.lambda_plane * d + self.opt.lambda_plane_normal * n

    def check_gradients(self, step, screen, loss):
        # Abort on nonfinite values; never clip or silently replace an update.
        values = [
            p.grad
            for g in self.model.optimizer.param_groups
            for p in g["params"]
            if p.grad is not None
        ]
        if (screen.is_leaf or screen.retains_grad) and screen.grad is not None:
            values.append(screen.grad)
        found = loss.new_zeros((1,))
        if values:
            torch._amp_foreach_non_finite_check_and_unscale_(
                values, found, loss.new_ones((1,))
            )
        if bool(found.item()) or not bool(torch.isfinite(loss.detach())):
            self.out.joinpath("nonfinite_pilot.json").write_text(
                json.dumps(dict(iteration=step, mode=MODE))
            )
            raise FloatingPointError(f"Nonfinite gradient at {step}; pilot aborted")

    def checkpoint(self, step, stack):
        attributes = {}
        modules = {}
        for k, v in vars(self.model).items():
            if isinstance(v, torch.nn.Module):
                modules[k] = v.state_dict()
            elif isinstance(
                v, (torch.Tensor, int, float, str, bool, list, tuple, type(None))
            ):
                attributes[k] = v
        state = dict(
            iteration=step,
            attributes=attributes,
            modules=modules,
            optimizer=self.model.optimizer.state_dict(),
            python_rng=random.getstate(),
            numpy_rng=np.random.get_state(),
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all(),
            camera_stack_names=[c.image_name for c in stack] if stack else [],
            history=self.geometry,
            plane_cache=self.constraint.cache,
            plane_last_refresh=self.constraint.last_refresh,
        )
        path = self.out / f"complete_{step}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(path)

    def after_step(self, step, stack):
        if step % 1000 == 0 or step == self.finish:
            torch.cuda.synchronize()
            self.out.joinpath("progress.json").write_text(
                json.dumps(
                    dict(
                        iteration=step,
                        target=self.finish,
                        elapsed_seconds=time.perf_counter() - self.began,
                        anchors=len(self.model.get_anchor),
                    )
                )
            )
        if step != self.finish and step in (20000, 25000, 30000, 35000):
            torch.cuda.synchronize()
            saving = time.perf_counter()
            self.checkpoint(step, stack)
            self.scene.save(step)
            torch.cuda.synchronize()
            self.save_seconds += time.perf_counter() - saving
        if step != self.finish:
            return
        torch.cuda.synchronize()
        began = time.perf_counter()
        self.scene.save(step)
        self.checkpoint(step, stack)
        torch.cuda.synchronize()
        self.save_seconds += time.perf_counter() - began
        self.out.joinpath("pilot_audit.json").write_text(
            json.dumps(
                dict(
                    mode=MODE,
                    geometry=self.geometry,
                    first=self.first,
                    final=step,
                    camera_order=self.cameras,
                    plane_steps=self.plane_steps,
                    coverage=self.constraint.coverage_logs,
                    plane_first=self.plane_steps[0]["iteration"]
                    if self.plane_steps
                    else None,
                    anchors=len(self.model.get_anchor),
                    elapsed_seconds=time.perf_counter() - self.began,
                    checkpoint_seconds=self.save_seconds,
                    peak_bytes=torch.cuda.max_memory_allocated(),
                ),
                indent=2,
                allow_nan=False,
            )
        )
        self.out.joinpath("mls_audit.json").write_text(
            json.dumps(
                dict(
                    weight=0.01,
                    nominal_first=self.first_plane_step,
                    interval=self.opt.plane_loss_interval,
                    max_queries=1024,
                    first_evaluated=self.constraint.mls_logs[0]["iteration"]
                    if self.constraint.mls_logs
                    else None,
                    first_supported=next(
                        (
                            x["iteration"]
                            for x in self.constraint.mls_logs
                            if x.get("mls_supported", 0) > 0
                        ),
                        None,
                    ),
                    evaluations=len(self.constraint.mls_logs),
                    records=self.constraint.mls_logs,
                ),
                indent=2,
                allow_nan=False,
            )
        )
        self.out.joinpath("second_order_audit.json").write_text(
            json.dumps(
                dict(weight=0.001, records=self.constraint.second_order_logs), indent=2
            )
        )
        raise SystemExit(0)
