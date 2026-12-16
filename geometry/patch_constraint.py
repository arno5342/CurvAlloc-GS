"""Refine cached patches across views and supervise finite surface coverage."""
import os
import torch
from . import patch_assignment as parent
from .photo_refine import refine
from .plane_coverage_loss import loss as coverage_loss


class Constraint(parent.Constraint):
    def __init__(self, opt):
        super().__init__(opt)
        self.photo_logs = []
        self.coverage_logs = []

    @torch.no_grad()
    def update(self, package, camera, iteration):
        super().update(package, camera, iteration)
        axis = camera.world_view_transform[:3, 2]
        options = []
        for other in self.cameras:
            if other.uid == camera.uid:
                continue
            cosine = float((axis * other.world_view_transform[:3, 2]).sum())
            distance = float((other.camera_center - camera.camera_center).norm())
            if cosine > 0.5 and distance > 1e-4:
                options.append((distance, other))
        options.sort(key=lambda x: x[0])
        neighbors = [x[1] for x in options[:3]]
        key = (camera.uid, camera.image_width, camera.image_height)
        patches, stats = refine(self.cache[key], camera, neighbors, trusted=True)
        self.cache[key] = patches
        self.photo_logs.append(
            dict(
                iteration=iteration,
                camera=camera.image_name,
                neighbors=[x.image_name for x in neighbors],
                **stats,
            )
        )

    def loss_components(
        self, package, pc, visible_mask, *, distance_due=True, normal_due=True
    ):
        distance, normal, stats = super().loss_components(
            package, pc, visible_mask, distance_due=distance_due, normal_due=normal_due
        )
        if distance_due and hasattr(self, "last_assignment"):
            patches, gi, selected, size = self.last_assignment
            opacity = package["neural_opacity"][package["selection_mask"]]
            cover, record = coverage_loss(
                package["gaussian_xyz"],
                package["rotation"],
                package["scaling"],
                opacity,
                gi,
                selected,
                size,
                patches,
            )
            coefficient = 0.005 if os.environ["LATE_ARM"] == "RL" else 0.01
            distance = distance + (coefficient / self.opt.lambda_plane) * cover
            self.coverage_logs.append(
                dict(loss=float(cover.detach()), coefficient=coefficient, **record)
            )
        return distance, normal, stats
