"""Synchronized, warmed-up inference timing on a single otherwise-idle GPU."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel, prefilter_voxel, render
from scene import Scene


def gpu_snapshot():
    device = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not device or ',' in device:
        raise ValueError('Set CUDA_VISIBLE_DEVICES to exactly one physical GPU')
    rows = subprocess.check_output(['nvidia-smi', '-i', device,
        '--query-compute-apps=pid,process_name,used_gpu_memory', '--format=csv,noheader'], text=True)
    others = [row for row in rows.splitlines() if int(row.split(',')[0]) != os.getpid()]
    if others:
        raise RuntimeError('Benchmark GPU is shared: ' + '; '.join(others))
    return subprocess.check_output(['nvidia-smi', '-i', device,
        '--query-gpu=uuid,name,driver_version,memory.used,temperature.gpu,clocks.sm,power.draw',
        '--format=csv'], text=True)


@torch.no_grad()
def benchmark(dataset, pipe, iteration, warmup, repeats, output):
    if warmup < 1 or repeats < 1 or dataset.random_background:
        raise ValueError('Require warmup/repeats >= 1 and deterministic background')
    if output.exists():
        raise FileExistsError(output)
    before = gpu_snapshot()
    model = GaussianModel(dataset.feat_dim, dataset.n_offsets, dataset.fork, dataset.use_feat_bank,
        dataset.appearance_dim, dataset.add_opacity_dist, dataset.add_cov_dist, dataset.add_color_dist,
        dataset.add_level, dataset.visible_threshold, dataset.dist2level, dataset.base_layer,
        dataset.progressive, dataset.extend)
    scene = Scene(dataset, model, load_iteration=iteration, shuffle=False,
                  resolution_scales=dataset.resolution_scales)
    model.eval()
    views = scene.getTestCameras()
    if not views:
        raise ValueError('No evaluation cameras')
    background = torch.full((3,), float(dataset.white_background), device='cuda')
    measurements, snapshots = [], [before]
    for repeat in range(warmup + repeats):
        snapshots.append(gpu_snapshot())
        durations = []
        for camera in views:
            torch.cuda.synchronize()
            start = time.perf_counter()
            model.set_anchor_mask(camera.camera_center, scene.loaded_iter, camera.resolution_scale)
            visible = prefilter_voxel(camera, model, pipe, background)
            package = render(camera, model, pipe, background, visible_mask=visible)
            torch.cuda.synchronize()
            durations.append(time.perf_counter() - start)
            if not torch.isfinite(package['render']).all():
                raise RuntimeError('Nonfinite rendering')
            del package
        if repeat >= warmup:
            measurements.append(durations)
    snapshots.append(gpu_snapshot())
    flat = [value for batch in measurements for value in batch]
    result = dict(model_path=dataset.model_path, iteration=scene.loaded_iter,
        pid=os.getpid(), gpu=os.environ['CUDA_VISIBLE_DEVICES'], torch=torch.__version__,
        views=len(views), warmup_passes=warmup, measured_passes=repeats,
        dimensions=[[c.image_width, c.image_height] for c in views],
        mean_ms=statistics.mean(flat)*1000, fps=1/statistics.mean(flat),
        pass_fps=[len(batch)/sum(batch) for batch in measurements],
        per_view_seconds=measurements, gpu_snapshots=snapshots,
        scope='CPU wall time with CUDA synchronization: LOD + prefilter + MLP/geometry + rasterization; excludes file IO, loading, loss, and image checks.',
        caveat='GPU process list checked at pass boundaries; other GPUs may be occupied.')
    output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: result[k] for k in ('model_path','views','mean_ms','fps')}), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    params = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument('--iteration', type=int, default=40000)
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--output', type=Path, required=True)
    args = get_combined_args(parser)
    benchmark(params.extract(args), pipeline.extract(args), args.iteration,
              args.warmup, args.repeats, args.output)
