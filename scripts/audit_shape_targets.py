"""Read-only training-view diagnosis; never selects thresholds using test images."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
from scene import Scene
from utils.shape_allocation import update_scale_targets


def main():
    parser = argparse.ArgumentParser()
    params = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    args = get_combined_args(parser)
    dataset = params.extract(args)
    model = GaussianModel(dataset.feat_dim, dataset.n_offsets, dataset.fork, dataset.use_feat_bank,
        dataset.appearance_dim, dataset.add_opacity_dist, dataset.add_cov_dist, dataset.add_color_dist,
        dataset.add_level, dataset.visible_threshold, dataset.dist2level, dataset.base_layer,
        dataset.progressive, dataset.extend)
    scene = Scene(dataset, model, load_iteration=-1, shuffle=False, resolution_scales=dataset.resolution_scales)
    model.eval()
    state = model.geometry
    state.cfg.flat = True
    for key, value in state.empty(len(model._anchor), model._anchor.device).items():
        state.data.setdefault(key, value)
    ids = torch.arange(len(model._anchor), device='cuda')
    cameras = scene.getTrainCameras()
    for view_start in (0, len(cameras)//3):
        selected = cameras[view_start:view_start+4]
        report = update_scale_targets(scene, pipeline.extract(args), torch.zeros(3, device='cuda'),
            max(scene.loaded_iter, 10000), ids, selected)
        print('TARGET_DIAGNOSTIC', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
