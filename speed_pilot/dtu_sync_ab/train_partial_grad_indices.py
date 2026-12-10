"""A/B launcher for the scan110 host-side training reporting experiment."""
import os
from pathlib import Path
import sys

suite = Path(__file__).resolve().parent
root = suite.parents[1]
mode = os.environ.get("DTU_SYNC_MODE", "control")
if mode not in {"control", "batch", "pooled", "indices", "product", "compact", "coarse", "tiles"}:
    raise ValueError("DTU_SYNC_MODE must be control, batch, pooled, indices, product, compact, coarse, or tiles")

extension = root / "speed_pilot/dtu_contiguous_warp_grad/rasterizer"
sys.path[:0] = [str(extension), str(root)]
os.environ["DTU_RGB_BACKWARD"] = "1"
import diff_surfel_rasterization as raster
from speed_pilot.fused_training_ssim import training_ssim

if mode in {"indices", "product", "compact", "coarse", "tiles"}:
    import gaussian_renderer

    renderer = root / "gaussian_renderer/__init__.py"
    code_renderer = renderer.read_text()
    start = code_renderer.index("def generate_neural_gaussians(")
    end = code_renderer.index("\ndef render(", start)
    decoder = code_renderer[start:end]
    for old, new in (
        ("    anchor = pc.get_anchor[visible_mask]",
         "    visible_indices = visible_mask.nonzero(as_tuple=True)[0]\n"
         "    anchor = pc.get_anchor.index_select(0, visible_indices)"),
        ("pc.get_anchor_feat[visible_mask]", "pc.get_anchor_feat.index_select(0, visible_indices)"),
        ("pc.get_level[visible_mask]", "pc.get_level.index_select(0, visible_indices)"),
        ("pc._offset[visible_mask]", "pc._offset.index_select(0, visible_indices)"),
        ("pc.get_scaling[visible_mask]", "pc.get_scaling.index_select(0, visible_indices)"),
        ("    opacity = neural_opacity[mask]",
         "    offset_indices = mask.nonzero(as_tuple=True)[0]\n"
         "    opacity = neural_opacity.index_select(0, offset_indices)"),
        ("concatenated_all[mask]", "concatenated_all.index_select(0, offset_indices)"),
    ):
        if decoder.count(old) != 1:
            raise RuntimeError(f"Unexpected decoder source at {old}")
        decoder = decoder.replace(old, new)
    if mode == "compact":
        start = decoder.index("    # combine for parallel masking")
        end = decoder.index("    # post-process cov", start)
        decoder = decoder[:start] + """    # Gather each parent only for its surviving offsets.
    parent_indices = torch.div(offset_indices, pc.n_offsets, rounding_mode="floor")
    parent_data = torch.cat((grid_scaling, anchor), dim=-1).index_select(0, parent_indices)
    scaling_repeat, repeat_anchor = parent_data.split((5, 3), dim=-1)
    offset_data = torch.cat((color, scale_rot, offsets), dim=-1).index_select(0, offset_indices)
    color, scale_rot, offsets = offset_data.split((3, 6, 3), dim=-1)

""" + decoder[end:]
    exec(compile(decoder, str(renderer), "exec"), vars(gaussian_renderer))

if not Path(raster._C.__file__).resolve().is_relative_to(extension) or not raster.RGB_BACKWARD:
    raise RuntimeError("Expected the gradient-reduced RGB rasterizer")

entry = "train_profile_seeded.py" if os.environ.get("DTU_SSIM_SEEDED_ENTRY") == "1" else "train_profile.py"
source = root / entry
code = source.read_text()


def replace(old, new):
    global code
    if code.count(old) != 1:
        raise RuntimeError(f"Training source differs at {old}")
    code = code.replace(old, new)


replace("ssim_loss = (1.0 - ssim(image, gt_image))",
        "ssim_loss = (1.0 - training_ssim(image, gt_image))")

if mode == "product":
    replace("            scaling_reg = scaling.prod(dim=1).mean()",
            "            scaling_reg = (scaling[:, 0] * scaling[:, 1]).mean()")

if mode in {"coarse", "tiles"}:
    coarse_until = int(os.environ.get("DTU_COARSE_UNTIL", "4000"))
    if coarse_until < 0:
        raise ValueError("DTU_COARSE_UNTIL must be non-negative")
    print(f"Half-resolution training through step {coarse_until}", flush=True)
    replace("    viewpoint_stack = None", """    import copy
    coarse_cameras = {}
    viewpoint_stack = None""")
    key = "        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))"
    replace(key, key + f"""
        if iteration <= {coarse_until}:
            uid = viewpoint_cam.uid
            if uid not in coarse_cameras:
                coarse = copy.copy(viewpoint_cam)
                coarse.image_height = max(1, round(coarse.image_height * 0.5))
                coarse.image_width = max(1, round(coarse.image_width * 0.5))
                coarse.original_image = torch.nn.functional.interpolate(
                    viewpoint_cam.original_image.unsqueeze(0),
                    size=(coarse.image_height, coarse.image_width),
                    mode="area",
                ).squeeze(0)
                coarse_cameras[uid] = coarse
            viewpoint_cam = coarse_cameras[uid]
""".rstrip())

if mode == "tiles":
    from random import Random
    from speed_pilot.dtu_sync_ab.tile_crop import crops_for, weighted_loss

    replace("    coarse_cameras = {}", """    coarse_cameras = {}
    tile_camera_cache = {}
    tile_sampler = Random(7401)""")
    render_call = "        render_pkg = render(viewpoint_cam, gaussians, pipe, background, visible_mask=voxel_visible_mask, retain_grad=retain_grad)"
    replace(render_call, """        crop = None
        if iteration > opt.update_until and iteration > """ + str(coarse_until) + """:
            uid = viewpoint_cam.uid
            if uid not in tile_camera_cache:
                tile_camera_cache[uid] = crops_for(viewpoint_cam)
            crop = tile_camera_cache[uid][tile_sampler.randrange(4)]
        render_camera = crop.camera if crop is not None else viewpoint_cam
        render_pkg = render(render_camera, gaussians, pipe, background, visible_mask=voxel_visible_mask, retain_grad=retain_grad)""")
    replace("        gt_image = viewpoint_cam.original_image.cuda()\n        Ll1 = l1_loss(image, gt_image)", """        gt_image = render_camera.original_image.cuda()
        if crop is None:
            Ll1 = l1_loss(image, gt_image)
            crop_ssim_loss = None
        else:
            Ll1, crop_ssim_loss = weighted_loss(image, gt_image, crop.weights, crop.pixel_count)""")
    replace("        ssim_loss = (1.0 - training_ssim(image, gt_image))",
            "        ssim_loss = (1.0 - training_ssim(image, gt_image)) if crop is None else crop_ssim_loss")


if mode in {"batch", "pooled"}:
    replace("    viewpoint_stack = None", "    pending_reports = []\n    viewpoint_stack = None")
    replace("        iter_start.record()",
            """        if wandb is None and tb_writer:
            iter_start = torch.cuda.Event(enable_timing=True)
            iter_end = torch.cuda.Event(enable_timing=True)
        iter_start.record()""")
    if mode == "pooled":
        replace("    pending_reports = []",
                """    pending_reports = []
    report_events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(10)
    ] if wandb is None and tb_writer else []""")
        replace("""        if wandb is None and tb_writer:
            iter_start = torch.cuda.Event(enable_timing=True)
            iter_end = torch.cuda.Event(enable_timing=True)""",
                """        if report_events:
            iter_start, iter_end = report_events[len(pending_reports)]""")
    replace("            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log",
            """            if wandb is not None:
                ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            else:
                pending_reports.append((iteration, loss.detach(), Ll1.detach(), iter_start, iter_end))
                if iteration % 10 == 0 or iteration == opt.iterations or iteration in testing_iterations:
                    report_values = torch.stack([
                        value for _, total, l1, _, _ in pending_reports for value in (total, l1)
                    ]).tolist()
                    for idx, (step, _, _, begin, end) in enumerate(pending_reports):
                        total_value, l1_value = report_values[2 * idx:2 * idx + 2]
                        ema_loss_for_log = 0.4 * total_value + 0.6 * ema_loss_for_log
                        if tb_writer:
                            tb_writer.add_scalar(f'{dataset_name}/train_loss_patches/l1_loss', l1_value, step)
                            tb_writer.add_scalar(f'{dataset_name}/train_loss_patches/total_loss', total_value, step)
                            tb_writer.add_scalar(f'{dataset_name}/iter_time', begin.elapsed_time(end), step)
                    pending_reports.clear()""")
    replace("            training_report(tb_writer, dataset_name, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background), wandb, logger)",
            """            if wandb is not None:
                training_report(tb_writer, dataset_name, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background), wandb, logger)
            elif iteration in testing_iterations:
                training_report(tb_writer, dataset_name, iteration, Ll1, loss, l1_loss, 0.0, testing_iterations, scene, render, (pipe, background), wandb, logger, log_scalars=False)""")
    replace("renderFunc, renderArgs, wandb=None, logger=None):",
            "renderFunc, renderArgs, wandb=None, logger=None, log_scalars=True):")
    replace("    if tb_writer:\n        tb_writer.add_scalar(f'{dataset_name}/train_loss_patches/l1_loss'",
            "    if tb_writer and log_scalars:\n        tb_writer.add_scalar(f'{dataset_name}/train_loss_patches/l1_loss'")

if os.environ.get("DTU_SYNC_TRACE") == "1":
    replace("    for iteration in range(first_iter, opt.iterations + 1):",
            """    trace = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
    for iteration in range(first_iter, opt.iterations + 1):""")
    replace("        mark(prof, \"start\")", """        if iteration == 700:
            trace.start()
        if iteration == 725:
            trace.stop()
            trace.export_chrome_trace(os.path.join(dataset.model_path, "sync_trace.json"))
        mark(prof, "start")""")
    replace("        render_pkg = render(viewpoint_cam, gaussians, pipe, background, visible_mask=voxel_visible_mask, retain_grad=retain_grad)",
            """        with torch.profiler.record_function("dtu_render"):
            render_pkg = render(viewpoint_cam, gaussians, pipe, background, visible_mask=voxel_visible_mask, retain_grad=retain_grad)""")
    replace("        with torch.no_grad():\n            # Progress bar",
            "        with torch.no_grad(), torch.profiler.record_function('dtu_host_report_and_update'):\n            # Progress bar")

sys.argv[0] = str(source)
namespace = {"__name__": "__main__", "__file__": str(source), "training_ssim": training_ssim}
if mode == "tiles":
    namespace.update(crops_for=crops_for, weighted_loss=weighted_loss, Random=Random)
exec(compile(code, str(source), "exec"), namespace)
