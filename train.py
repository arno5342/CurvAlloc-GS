#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import numpy as np

import subprocess
from argparse import ArgumentParser, Namespace

# Select the CUDA device and backward mode before importing the renderer.
import sys
from pathlib import Path

for key, value in {
    "DTU_SYNC_MODE": "indices", "DTU_ALPHA_FORWARD": "1", "DTU_ALPHA_BACKWARD": "1",
    "DTU_PARTIAL_GRAD": "4", "DTU_RADIUS_OPACITY_BACKWARD": "0",
    "DTU_COLOR_ONLY_BACKWARD": "0", "DTU_FORWARD_PROFILE_EVERY": "0",
    "DTU_SYNC_TRACE": "0", "DTU_FINITE_DIAG": "1", "DTU_USE_WARP_GRAD": "1",
    "DTU_RGB_BACKWARD": "1",
}.items():
    os.environ[key] = value
for key in ("DTU_CONVERGENCE_THRESHOLD", "DTU_ACTIVE_TILE_RECT", "HISTORY_CHECKPOINT"):
    os.environ.pop(key, None)

gpu_parser = ArgumentParser(add_help=False, allow_abbrev=False)
gpu_parser.add_argument("--gpu", default="-1")
gpu_parser.add_argument("-s", "--source_path", default="")
gpu_parser.add_argument("--run", choices=["1", "2"], default="1")
early = gpu_parser.parse_known_args()[0]
requested_gpu = early.gpu
os.environ["RL_SCAN"] = Path(early.source_path).name.removeprefix("scan")
os.environ["RL_RUN"] = early.run
if requested_gpu != "-1":
    os.environ["CUDA_VISIBLE_DEVICES"] = requested_gpu
elif "CUDA_VISIBLE_DEVICES" not in os.environ and not {"-h", "--help"}.intersection(sys.argv):
    memory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    os.environ["CUDA_VISIBLE_DEVICES"] = str(
        np.argmin([int(x) for x in memory.splitlines()])
    )

import torch
import json
import time
from random import randint
from utils.loss_utils import l1_loss

from training_renderer import prefilter_voxel, render
from geometry.schedule import Pilot
from utils.fused_training_ssim import training_ssim

from scene import Scene, GaussianModel
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from utils.surfel_regularization import (
    geometry_active, geometry_losses, log_geometry, validate_geometry,
)
from arguments import ModelParams, PipelineParams, OptimizationParams

# torch.set_num_threads(32)

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_FOUND = True
    print("found tf board")
except ImportError:
    TENSORBOARD_FOUND = False
    print("not found tf board")


def training(
    dataset,
    opt,
    pipe,
    dataset_name,
    testing_iterations,
    saving_iterations,
    checkpoint_iterations,
    checkpoint,
    debug_from,
    wandb=None,
    logger=None,
    ply_path=None,
):
    first_iter = 0
    windows = {500, 2000, 10000, 20000, 25000, 30000, 39000}
    timings = []
    elapsed_beg = None
    last_report = 0

    def mark(events, name):
        if events is not None:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            events.append((name, event))

    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(
        dataset.feat_dim,
        dataset.n_offsets,
        dataset.fork,
        dataset.use_feat_bank,
        dataset.appearance_dim,
        dataset.add_opacity_dist,
        dataset.add_cov_dist,
        dataset.add_color_dist,
        dataset.add_level,
        dataset.visible_threshold,
        dataset.dist2level,
        dataset.base_layer,
        dataset.progressive,
        dataset.extend,
    )
    scene = Scene(
        dataset,
        gaussians,
        ply_path=ply_path,
        shuffle=False,
        logger=logger,
        resolution_scales=dataset.resolution_scales,
    )
    logger.info("2DGS lambda_dist=%g lambda_normal=%g depth_ratio=%g",
                opt.lambda_dist, opt.lambda_normal, opt.depth_ratio)
    gaussians.training_setup(opt)
    gaussians.set_coarse_interval(opt.coarse_iter, opt.coarse_factor)
    assert not checkpoint and not ply_path
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    pilot = Pilot(gaussians, opt, scene)
    first_iter = pilot.first
    viewpoint_stack = pilot.remaining()
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    torch.cuda.reset_peak_memory_stats()
    elapsed_beg = time.perf_counter()
    for iteration in range(first_iter, opt.iterations + 1):
        prof = [] if any(k <= iteration < k + 25 for k in windows) else None
        mark(prof, "start")
        iter_start.record()

        gaussians.update_learning_rate(iteration)

        if dataset.random_background:
            bg_color = [np.random.random(), np.random.random(), np.random.random()]
        elif dataset.white_background:
            bg_color = [1.0, 1.0, 1.0]
        else:
            bg_color = [0.0, 0.0, 0.0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        if iteration == 1 and os.environ["RL_RUN"] == "2":
            import random

            random.seed(1)
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        mark(prof, "setup")
        gaussians.set_anchor_mask(
            viewpoint_cam.camera_center, iteration, viewpoint_cam.resolution_scale
        )
        voxel_visible_mask = prefilter_voxel(viewpoint_cam, gaussians, pipe, background)
        mark(prof, "visibility")
        retain_grad = iteration < opt.update_until and iteration >= 0
        need_geometry = geometry_active(opt, iteration)
        render_pkg = render(
            viewpoint_cam,
            gaussians,
            pipe,
            background,
            visible_mask=voxel_visible_mask,
            retain_grad=retain_grad,
            render_depth=need_geometry or pilot.constraint.needs_depth(iteration),
            detach_depth=not need_geometry,
        )

        (
            image,
            viewspace_point_tensor,
            visibility_filter,
            offset_selection_mask,
            radii,
            scaling,
            opacity,
        ) = (
            render_pkg["render"],
            render_pkg["viewspace_points"],
            render_pkg["visibility_filter"],
            render_pkg["selection_mask"],
            render_pkg["radii"],
            render_pkg["scaling"],
            render_pkg["neural_opacity"],
        )

        mark(prof, "renderer")
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)

        mark(prof, "l1")
        ssim_loss = 1.0 - training_ssim(image, gt_image)
        mark(prof, "ssim")
        if scaling.shape[0] > 0:
            scaling_reg = scaling.prod(dim=1).mean()
        else:
            scaling_reg = torch.tensor(0.0, device="cuda")
        loss = (
            (1.0 - opt.lambda_dssim) * Ll1
            + opt.lambda_dssim * ssim_loss
            + 0.01 * scaling_reg
        )

        mark(prof, "regularizers")
        loss = loss + pilot.observe_and_loss(
            viewpoint_cam, render_pkg, voxel_visible_mask, iteration
        )
        dist_loss, normal_loss = geometry_losses(viewpoint_cam, render_pkg, opt, iteration)
        loss = loss + dist_loss + normal_loss
        loss.backward()
        log_geometry(logger, tb_writer, iteration, dist_loss, normal_loss)
        pilot.check_gradients(iteration, viewspace_point_tensor, loss)

        mark(prof, "backward")
        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log

            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            training_report(
                tb_writer,
                dataset_name,
                iteration,
                Ll1,
                loss,
                l1_loss,
                iter_start.elapsed_time(iter_end),
                testing_iterations,
                scene,
                render,
                (pipe, background),
                wandb,
                logger,
            )
            # densification
            if iteration < opt.update_until and iteration > opt.start_stat:
                # add statis
                gaussians.training_statis(
                    viewspace_point_tensor,
                    opacity,
                    visibility_filter,
                    offset_selection_mask,
                    voxel_visible_mask,
                )

                # densification
                if (
                    opt.update_anchor
                    and iteration > opt.update_from
                    and iteration % opt.update_interval == 0
                ):
                    gaussians.adjust_anchor(
                        iteration=iteration,
                        check_interval=opt.update_interval,
                        success_threshold=opt.success_threshold,
                        grad_threshold=opt.densify_grad_threshold,
                        update_ratio=dataset.update_ratio,
                        extra_ratio=dataset.extra_ratio,
                        extra_up=dataset.extra_up,
                        min_opacity=opt.min_opacity,
                    )
            elif iteration == opt.update_until:
                del gaussians.opacity_accum
                del gaussians.offset_gradient_accum
                del gaussians.offset_denom
                torch.cuda.empty_cache()

            mark(prof, "anchor_update")
            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
            mark(prof, "optimizer")
            pilot.after_step(iteration, viewpoint_stack)
            if iteration in checkpoint_iterations:
                logger.info("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save(
                    (gaussians.capture(), iteration),
                    scene.model_path + "/chkpnt" + str(iteration) + ".pth",
                )

        if prof:
            prof[-1][1].synchronize()
            timings.append(
                dict(
                    iteration=iteration,
                    **{
                        name: prev.elapsed_time(curr)
                        for (_, prev), (name, curr) in zip(prof, prof[1:])
                    },
                )
            )
        if iteration % 10 == 0 and os.environ.get("DTU_FINITE_DIAG") == "1":
            flags = [
                torch.isfinite(t).all()
                for t in (gaussians.get_anchor, gaussians._scaling, gaussians._offset)
            ]
            status = torch.stack(flags).tolist()
            if not all(status):
                failed_fields = [
                    name
                    for name, ok in zip(("anchor", "scaling", "offset"), status)
                    if not ok
                ]
                diagnostic_path = os.path.join(
                    dataset.model_path, "nonfinite_diagnostic.json"
                )
                with open(diagnostic_path, "w") as f:
                    json.dump(
                        {
                            "iteration": iteration,
                            "camera": viewpoint_cam.image_name,
                            "fields": failed_fields,
                        },
                        f,
                    )
                raise FloatingPointError(
                    f"First nonfinite check at {iteration}: {failed_fields}; camera={viewpoint_cam.image_name}"
                )
        if iteration % 500 == 0 or iteration == opt.iterations:
            torch.cuda.synchronize()
            with open(
                os.path.join(dataset.model_path, "training_profile.json"), "w"
            ) as f:
                json.dump(
                    dict(
                        iteration=iteration,
                        seconds=time.perf_counter() - elapsed_beg,
                        peak_bytes=torch.cuda.max_memory_allocated(),
                        anchor_count=len(gaussians.get_anchor),
                        timings=timings,
                    ),
                    f,
                )


def prepare_output_and_logger(args):
    if not args.model_path:
        if os.getenv("OAR_JOB_ID"):
            unique_str = os.getenv("OAR_JOB_ID")
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])

    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), "w") as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer


def training_report(
    tb_writer,
    dataset_name,
    iteration,
    Ll1,
    loss,
    l1_loss,
    elapsed,
    testing_iterations,
    scene: Scene,
    renderFunc,
    renderArgs,
    wandb=None,
    logger=None,
):
    if tb_writer:
        tb_writer.add_scalar(
            f"{dataset_name}/train_loss_patches/l1_loss", Ll1.item(), iteration
        )
        tb_writer.add_scalar(
            f"{dataset_name}/train_loss_patches/total_loss", loss.item(), iteration
        )
        tb_writer.add_scalar(f"{dataset_name}/iter_time", elapsed, iteration)

    if wandb is not None:
        wandb.log(
            {
                "train_l1_loss": Ll1,
                "train_total_loss": loss,
            }
        )

    # Report test and samples of training set
    if iteration in testing_iterations:
        scene.gaussians.eval()
        torch.cuda.empty_cache()

        validation_configs = (
            {"name": "test", "cameras": scene.getTestCameras()},
            {
                "name": "train",
                "cameras": [
                    scene.getTrainCameras()[idx % len(scene.getTrainCameras())]
                    for idx in range(5, 30, 5)
                ],
            },
        )

        for config in validation_configs:
            if config["cameras"] and len(config["cameras"]) > 0:
                l1_test = 0.0
                psnr_test = 0.0

                if wandb is not None:
                    gt_image_list = []
                    render_image_list = []
                    errormap_list = []

                for idx, viewpoint in enumerate(config["cameras"]):
                    scene.gaussians.set_anchor_mask(
                        viewpoint.camera_center, iteration, viewpoint.resolution_scale
                    )
                    voxel_visible_mask = prefilter_voxel(
                        viewpoint, scene.gaussians, *renderArgs
                    )
                    image = torch.clamp(
                        renderFunc(
                            viewpoint,
                            scene.gaussians,
                            *renderArgs,
                            visible_mask=voxel_visible_mask,
                        )["render"],
                        0.0,
                        1.0,
                    )
                    gt_image = torch.clamp(
                        viewpoint.original_image.to("cuda"), 0.0, 1.0
                    )
                    if tb_writer and (idx < 30):
                        tb_writer.add_images(
                            f"{dataset_name}/"
                            + config["name"]
                            + "_view_{}/render".format(viewpoint.image_name),
                            image[None],
                            global_step=iteration,
                        )
                        tb_writer.add_images(
                            f"{dataset_name}/"
                            + config["name"]
                            + "_view_{}/errormap".format(viewpoint.image_name),
                            (gt_image[None] - image[None]).abs(),
                            global_step=iteration,
                        )

                        if wandb:
                            render_image_list.append(image[None])
                            errormap_list.append((gt_image[None] - image[None]).abs())

                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(
                                f"{dataset_name}/"
                                + config["name"]
                                + "_view_{}/ground_truth".format(viewpoint.image_name),
                                gt_image[None],
                                global_step=iteration,
                            )
                            if wandb:
                                gt_image_list.append(gt_image[None])

                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()

                psnr_test /= len(config["cameras"])
                l1_test /= len(config["cameras"])
                logger.info(
                    "\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(
                        iteration, config["name"], l1_test, psnr_test
                    )
                )

                if tb_writer:
                    tb_writer.add_scalar(
                        f"{dataset_name}/"
                        + config["name"]
                        + "/loss_viewpoint - l1_loss",
                        l1_test,
                        iteration,
                    )
                    tb_writer.add_scalar(
                        f"{dataset_name}/" + config["name"] + "/loss_viewpoint - psnr",
                        psnr_test,
                        iteration,
                    )
                if wandb is not None:
                    wandb.log(
                        {
                            f"{config['name']}_loss_viewpoint_l1_loss": l1_test,
                            f"{config['name']}_PSNR": psnr_test,
                        }
                    )

        if tb_writer:
            # tb_writer.add_histogram(f'{dataset_name}/'+"scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar(
                f"{dataset_name}/" + "total_points",
                scene.gaussians.get_anchor.shape[0],
                iteration,
            )
        torch.cuda.empty_cache()

        scene.gaussians.train()


def get_logger(path):
    import logging

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    fileinfo = logging.FileHandler(os.path.join(path, "outputs.log"))
    fileinfo.setLevel(logging.INFO)
    controlshow = logging.StreamHandler()
    controlshow.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s: %(message)s")
    fileinfo.setFormatter(formatter)
    controlshow.setFormatter(formatter)

    logger.addHandler(fileinfo)
    logger.addHandler(controlshow)

    return logger


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.set_defaults(plane_loss_interval=5, eval=True, progressive=True, resolution=-1,
                        appearance_dim=0, base_layer=10, visible_threshold=-1.0)
    parser.add_argument("--run", choices=["1", "2"], default="1")
    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6009)
    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--warmup", action="store_true", default=False)
    parser.add_argument("--use_wandb", action="store_true", default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[-1])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[-1])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    parser.add_argument("--gpu", type=str, default="-1")
    args = parser.parse_args(sys.argv[1:])
    validate_geometry(parser, args)
    if not args.source_path or not args.model_path:
        parser.error("Supply -s SCENE and -m MODEL")
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    if args.start_checkpoint:
        parser.error("Patch-RL starts from scratch. Resume is not supported.")
    if args.plane_loss_interval < 1:
        parser.error("--plane_loss_interval must be positive")

    # enable logging
    model_path = args.model_path
    if Path(model_path, "cfg_args").exists() or Path(model_path, "point_cloud").exists():
        parser.error(f"Refusing to overwrite existing training output: {model_path}")
    os.makedirs(model_path, exist_ok=True)

    logger = get_logger(model_path)

    logger.info(f"args: {args}")

    if args.test_iterations[0] == -1:
        args.test_iterations = [i for i in range(10000, args.iterations + 1, 10000)]
    if len(args.test_iterations) == 0 or args.test_iterations[-1] != args.iterations:
        args.test_iterations.append(args.iterations)
    print(args.test_iterations)

    if args.save_iterations[0] == -1:
        args.save_iterations = [i for i in range(10000, args.iterations + 1, 10000)]
    if len(args.save_iterations) == 0 or args.save_iterations[-1] != args.iterations:
        args.save_iterations.append(args.iterations)
    print(args.save_iterations)

    if args.gpu != "-1":
        logger.info(f"using GPU {args.gpu}")

    dataset = args.source_path.split("/")[-1]
    exp_name = Path(args.model_path).parent.name

    if args.use_wandb:
        import wandb
        wandb.login()
        run = wandb.init(
            # Set the project where this run will be logged
            project=f"Octree-GS-{dataset}",
            name=exp_name,
            # Track hyperparameters and run metadata
            settings=wandb.Settings(start_method="fork"),
            config=vars(args),
        )
    else:
        wandb = None

    logger.info("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    # training
    training(
        lp.extract(args),
        op.extract(args),
        pp.extract(args),
        dataset,
        args.test_iterations,
        args.save_iterations,
        args.checkpoint_iterations,
        args.start_checkpoint,
        args.debug_from,
        wandb,
        logger,
    )
