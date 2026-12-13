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

# CUDA is initialized while importing the LPIPS model, before the full CLI is parsed.
gpu_parser = ArgumentParser(add_help=False, allow_abbrev=False)
gpu_parser.add_argument("--gpu", default="-1")
requested_gpu = gpu_parser.parse_known_args()[0].gpu
if requested_gpu != "-1":
    os.environ["CUDA_VISIBLE_DEVICES"] = requested_gpu
elif "CUDA_VISIBLE_DEVICES" not in os.environ:
    memory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    os.environ["CUDA_VISIBLE_DEVICES"] = str(
        np.argmin([int(x) for x in memory.splitlines()])
    )

import torch
import json
import wandb
import time
import lpips
from random import randint
from utils.loss_utils import l1_loss

from rl_renderer import prefilter_voxel, render
from schedule import Pilot
from speed_pilot.fused_training_ssim import training_ssim

combined_dist_start = combined_conv_start = 20000
combined_dist_weight = 1000
combined_convergence_weight = 7
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from arguments import ModelParams, PipelineParams, OptimizationParams

# torch.set_num_threads(32)
lpips_fn = lpips.LPIPS(net="vgg").to("cuda")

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
    convergence_threshold = float(scene.cameras_extent) / 4
    assert convergence_threshold > 0
    logger.info(
        "Combined schedule: distortion %g after %d, convergence %g after %d, depth gap %g",
        combined_dist_weight,
        combined_dist_start,
        combined_convergence_weight,
        combined_conv_start,
        convergence_threshold,
    )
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
        use_distortion = iteration > combined_dist_start
        use_convergence = iteration > combined_conv_start
        render_pkg = render(
            viewpoint_cam,
            gaussians,
            pipe,
            background,
            visible_mask=voxel_visible_mask,
            retain_grad=retain_grad,
            render_depth=use_distortion,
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
        if use_distortion:
            distortion_loss = render_pkg["ray_regularizer"].mean()
            wd, wa = pilot.weights(iteration)
            loss = loss + wd * distortion_loss
        loss.backward()
        if use_convergence:
            os.environ["DTU_CONVERGENCE_THRESHOLD"] = str(convergence_threshold)
            try:
                convergence_pkg = render(
                    viewpoint_cam,
                    gaussians,
                    pipe,
                    background,
                    visible_mask=voxel_visible_mask,
                    retain_grad=retain_grad,
                    render_depth=True,
                    detach_depth=False,
                )
                convergence_loss = convergence_pkg["ray_regularizer"].mean()
                if convergence_loss.requires_grad:
                    (wa * convergence_loss).backward()
                else:
                    assert convergence_pkg["gaussian_xyz"].numel() == 0, (
                        "Nonempty convergence result lost autograd"
                    )
                    assert convergence_loss.detach().item() == 0.0, (
                        "Detached nonzero convergence loss"
                    )
                    logger.warning(
                        "Empty convergence ray set at step %d, camera %s; zero auxiliary gradient",
                        iteration,
                        viewpoint_cam.image_name,
                    )
                if retain_grad:
                    convergence_screen = convergence_pkg["viewspace_points"]
                    if iteration == combined_conv_start + 1:
                        assert torch.equal(
                            convergence_pkg["selection_mask"],
                            render_pkg["selection_mask"],
                        )
                    assert convergence_screen.shape == viewspace_point_tensor.shape
                    if convergence_screen.grad is not None:
                        assert viewspace_point_tensor.grad is not None
                        viewspace_point_tensor.grad.add_(convergence_screen.grad)
                loss = loss.detach() + wa * convergence_loss.detach()
            finally:
                os.environ.pop("DTU_CONVERGENCE_THRESHOLD", None)
        pilot.check_gradients(iteration, viewspace_point_tensor, loss)
        if use_distortion and iteration % 500 == 0:
            logger.info(
                "Ray losses at step %d: distortion %.8g, convergence %.8g",
                iteration,
                distortion_loss.detach().item(),
                convergence_loss.detach().item() if use_convergence else 0.0,
            )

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

    # enable logging
    model_path = args.model_path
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
    exp_name = args.model_path.split("/")[-2]

    if args.use_wandb:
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
