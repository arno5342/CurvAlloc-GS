"""Finite-patch second-order normal target on top of depth, coverage and MLS."""

import torch
from .mls_constraint import Constraint as BaseConstraint
from .normal_helpers import axes, fit_field, field_target


class Constraint(BaseConstraint):
    def __init__(self, opt):
        super().__init__(opt)
        self.field = None
        self.second_order_logs = []

    @torch.no_grad()
    def update(self, package, camera, iteration):
        super().update(package, camera, iteration)
        patches = {
            key: torch.cat([value[key] for value in self.cache.values()], 0)
            for key in ("corners", "normal", "view")
        }
        self.field = fit_field(patches) if len(patches["normal"]) else None

    def loss_components(
        self, package, pc, visible_mask, *, distance_due=True, normal_due=True
    ):
        distance, normal, stats = super().loss_components(
            package, pc, visible_mask, distance_due=distance_due, normal_due=normal_due
        )
        if (
            not distance_due
            or self.field is None
            or not hasattr(self, "last_assignment")
        ):
            return distance, normal, stats
        patches, gaussian_anchor_ids, selected, size = self.last_assignment
        xyz = package["gaussian_xyz"]
        valid = selected[gaussian_anchor_ids] >= 0
        if not valid.any():
            return distance, normal, stats
        patch_ids = selected[gaussian_anchor_ids[valid]]
        if len(self.field[0]) != len(patches["normal"]):
            raise RuntimeError("Second-order patch field differs from assignment cache")
        target = field_target(xyz[valid], patch_ids, self.field).detach()
        disk_normal = axes(package["rotation"][valid])
        penalty = (1 - (disk_normal * target).sum(-1).square()).mean()
        self.second_order_logs.append(
            dict(
                iteration=self.current_step,
                raw_loss=float(penalty.detach()),
                matched_disks=int(valid.sum()),
                coefficient=0.001,
            )
        )
        # Cancel the outer distance weight so this term stays at 0.001.
        return distance + (0.001 / self.opt.lambda_plane) * penalty, normal, stats
