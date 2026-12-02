"""Lossless inference export; original training artifacts are never overwritten."""
from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image
import torch

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel, render, prefilter_voxel
from scene import Scene
from utils.geometry_adaptive import GeometryState


@torch.no_grad()
def export(dataset, pipe, iteration, destination):
    source = Path(dataset.model_path)
    destination = destination or source / 'deployment'
    if destination.exists():
        raise FileExistsError('Do not overwrite an existing deployment: ' + str(destination))
    model = GaussianModel(dataset.feat_dim, dataset.n_offsets, dataset.fork, dataset.use_feat_bank,
                          dataset.appearance_dim, dataset.add_opacity_dist, dataset.add_cov_dist,
                          dataset.add_color_dist, dataset.add_level, dataset.visible_threshold,
                          dataset.dist2level, dataset.base_layer, dataset.progressive, dataset.extend)
    scene = Scene(dataset, model, load_iteration=iteration, shuffle=False, resolution_scales=dataset.resolution_scales)
    model.eval()
    if dataset.random_background:
        raise ValueError('Deterministic export audit does not support random backgrounds')
    full = model.geometry
    if full is None or full.inference_only:
        raise ValueError('Expected a full training geometry cache')
    iteration = scene.loaded_iter
    original = source / f'point_cloud/iteration_{iteration}'
    target = destination / f'point_cloud/iteration_{iteration}'
    target.mkdir(parents=True)
    names = ['point_cloud.ply', 'opacity_mlp.pt', 'cov_mlp.pt', 'color_mlp.pt']
    if model.clca_enabled:
        names.append('context_mlp.pt')
    if dataset.use_feat_bank:
        names.append('feature_bank_mlp.pt')
    if dataset.appearance_dim > 0:
        names.append('embedding_appearance.pt')
    for name in names:
        os.link(original / name, target / name)
    os.link(source / 'cfg_args', destination / 'cfg_args')
    cache = target / 'point_cloud.geometry.pt'
    torch.save(full.inference_payload(model.get_anchor), cache)
    compact = GeometryState.load(cache, model.get_anchor, model.n_offsets)
    background = torch.full((3,), float(dataset.white_background), device='cuda')
    views = scene.getTestCameras()
    if not views:
        raise ValueError('No held-out test views available for export audit')
    differences = []
    for index, camera in enumerate(views):
        model.set_anchor_mask(camera.camera_center, iteration, camera.resolution_scale)
        visible = prefilter_voxel(camera, model, pipe, background)
        model.geometry = full
        before = render(camera, model, pipe, background, visible_mask=visible)
        model.geometry = compact
        after = render(camera, model, pipe, background, visible_mask=visible)
        for key in ('render', 'selection_mask', 'visibility_filter', 'scaling', 'neural_opacity'):
            if key in before and not torch.equal(before[key], after[key]):
                raise AssertionError(f'Compact export changed {key} in view {index}')
        pixels = (after['render'].clamp(0, 1).mul(255).add(.5).clamp(0, 255)
                  .permute(1, 2, 0).to(device='cpu', dtype=torch.uint8).numpy())
        reference = source / f'test/ours_{iteration}/renders/{index:05d}.png'
        if not np.array_equal(pixels, np.asarray(Image.open(reference).convert('RGB'))):
            raise AssertionError(f'Reloaded rendering differs from recorded result: {reference}')
        differences.append(float((before['render']-after['render']).abs().max()))
    model.geometry = full
    ply_bytes = (target/'point_cloud.ply').stat().st_size
    network_bytes = sum((target/n).stat().st_size for n in names if n != 'point_cloud.ply')
    record = dict(source=str(source), iteration=iteration, views=len(views),
                  anchor_count=len(model.get_anchor), raw_float_max_difference=max(differences),
                  recorded_pngs_identical=True, ply_MB=ply_bytes/1e6, MLP_MB=network_bytes/1e6,
                  full_geometry_MB=(original/'point_cloud.geometry.pt').stat().st_size/1e6,
                  compact_geometry_MB=cache.stat().st_size/1e6,
                  deployment_MB=(ply_bytes+network_bytes+cache.stat().st_size)/1e6,
                  metadata_MB=(destination/'cfg_args').stat().st_size/1e6,
                  exporter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  note='PLY/MLP/config are hard links; full training model retained; no quantization.')
    (destination/'export_audit.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record), flush=True)
    return record


if __name__ == '__main__':
    parser = ArgumentParser()
    params = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument('--iteration', type=int, default=40000)
    parser.add_argument('--destination', type=Path)
    args = get_combined_args(parser)
    export(params.extract(args), pipeline.extract(args), args.iteration, getattr(args, 'destination', None))
