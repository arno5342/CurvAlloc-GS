"""Geometry supervision and checkpoint schedule for the R+L protocol."""

import json
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

folder = Path(__file__).resolve().parent
root = folder.parents[1]
sys.path[:0] = [str(folder / "source")]
os.environ["DTU_PLANE_METHOD"] = "coverage_photo_strong"
from second_order_constraint import Constraint

MODE = "depth_plane"
FINISH = 40000


class Pilot:
    def __init__(self, model, opt, scene):
        self.model, self.opt, self.scene = model, opt, scene
        self.out = Path(scene.model_path)
        self.first = 0
        self.stack_names = []

        self.cameras = []
        self.depth_steps = []
        self.plane_steps = []
        self.began = time.perf_counter()
        self.save_seconds = 0.0

        assert not os.getenv("HISTORY_CHECKPOINT") and not model.optimizer.state
        assert opt.update_until == 25000
        self.constraint = Constraint(
            SimpleNamespace(
                lambda_plane=0.03,
                lambda_plane_normal=0.001,
                plane_loss_interval=5,
                plane_distance_interval=5,
                plane_normal_interval=5,
                plane_refresh_interval=200,
                plane_max_patches=512,
                plane_cache_views=4,
                plane_sample_stride=16,
                plane_loss_start=20001,
                plane_loss_window=15,
            )
        )
        self.constraint.cameras = scene.getTrainCameras()
        self.constraint.output_directory = self.out
        self.exp = "RL"
        self.depth_arm = "fixed"
        self.save_seconds = 0.0
        self.out.joinpath("restore_audit.json").write_text(
            json.dumps(
                dict(
                    first=0,
                    target=FINISH,
                    from_scratch=True,
                    loaded_checkpoint=False,
                    initial_anchors=len(model.get_anchor),
                    optimizer_states=len(model.optimizer.state),
                    densify_until=opt.update_until,
                )
            )
        )
        from log_radius_bridge import install

        install(model)
        self.out.joinpath("schedule_config.json").write_text(
            json.dumps(
                dict(
                    from_scratch=True,
                    depth_start=20001,
                    plane_start=20005,
                    gate=25000,
                    veto_start=30001,
                    center_only_after=35000,
                    cover=[0.01, 0.005],
                    target=40000,
                )
            )
        )

    def weights(self, t):
        f = 0.0
        wd = 1000 * (f if self.depth_arm in ("dist", "both") else 1)
        wa = 7 * (f if self.depth_arm in ("adj", "both") else 1)
        if t in (20001, 25001, 30001, 35001) or t % 500 == 0:
            with (self.out / "weights.jsonl").open("a") as log:
                print(json.dumps([t, wd, wa]), file=log)
        return wd, wa

    def remaining(self):
        by_name = {c.image_name: c for c in self.scene.getTrainCameras()}
        return [by_name[n] for n in self.stack_names] or None

    def observe_and_loss(self, camera, package, visible, step):
        assert step == len(self.cameras) + 1
        os.environ["LATE_ARM"] = "RL" if step > 35000 else "BASE"
        self.cameras.append((step, camera.image_name))
        self.constraint.current_step = step
        if MODE != "depth_plane":
            return package["render"].new_zeros(())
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
        return 0.03 * d + 0.001 * n

    def check_gradients(self, step, screen, loss):
        if step == 20001:
            import inspect

            frame = inspect.currentframe().f_back
            details = dict(
                iteration=step,
                standard=float(frame.f_locals["distortion_loss"].detach()),
                adjacent=float(frame.f_locals["convergence_loss"].detach()),
                standard_requires_grad=bool(
                    frame.f_locals["distortion_loss"].requires_grad
                ),
                adjacent_requires_grad=bool(
                    frame.f_locals["convergence_loss"].requires_grad
                ),
            )
            del frame
            self.out.joinpath("depth_activation_audit.json").write_text(
                json.dumps(details)
            )
        # Abort on nonfinite values; never clip or silently replace an update.
        values = [
            p.grad
            for g in self.model.optimizer.param_groups
            for p in g["params"]
            if p.grad is not None
        ]
        if screen.grad is not None:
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
            history={"distortion_first": 20001, "convergence_first": 20001},
            plane_cache=self.constraint.cache,
            plane_last_refresh=self.constraint.last_refresh,
            depth_arm=self.depth_arm,
        )
        path = self.out / f"complete_{step}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(path)

    def after_step(self, step, stack):
        if step % 1000 == 0 or step == FINISH:
            torch.cuda.synchronize()
            self.out.joinpath("progress.json").write_text(
                json.dumps(
                    dict(
                        iteration=step,
                        target=FINISH,
                        elapsed_seconds=time.perf_counter() - self.began,
                        anchors=len(self.model.get_anchor),
                    )
                )
            )
        if step == 25000:
            from binary_gate import gate

            decision = gate(
                self.model._level.float().mean().item(),
                self.plane_steps,
                self.constraint.coverage_logs,
                self.constraint.mls_logs,
            )
            self.depth_arm = "fixed" if decision["adjacent_weight"] == 7 else "adj"
            decision["arm"] = self.depth_arm
            (self.out / "gate.json").write_text(json.dumps(decision))
        if step in (20000, 25000, 30000, 35000):
            torch.cuda.synchronize()
            saving = time.perf_counter()
            self.checkpoint(step, stack)
            self.scene.save(step)
            torch.cuda.synchronize()
            self.save_seconds += time.perf_counter() - saving
        if step != FINISH:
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
                    nominal_first=20005,
                    interval=5,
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
