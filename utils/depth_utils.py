"""Save raw scene-unit depth separately from per-view visualization."""
import os
import numpy as np
from PIL import Image


def save_depth_outputs(package, output_dir, stem):
    depth = package['depth'].detach().squeeze(0).cpu().numpy().astype(np.float32)
    alpha = package['alpha'].detach().squeeze(0).cpu().numpy().astype(np.float32)
    mask = package['depth_mask'].detach().squeeze(0).cpu().numpy()
    for folder in ('depth', 'depth_vis', 'alpha'):
        os.makedirs(os.path.join(output_dir, folder), exist_ok=True)
    np.save(os.path.join(output_dir, 'depth', stem + '.npy'), depth)
    np.save(os.path.join(output_dir, 'alpha', stem + '.npy'), alpha)
    preview = np.zeros(depth.shape, dtype=np.uint8)
    valid = mask & np.isfinite(depth) & (depth > 0)
    if valid.any():
        low, high = np.percentile(depth[valid], [2, 98])
        if high > low:
            preview[valid] = (1 + 254 * (1 - np.clip(
                (depth[valid] - low) / (high - low), 0, 1))).astype(np.uint8)
        else:
            preview[valid] = 255
    Image.fromarray(preview).save(os.path.join(output_dir, 'depth_vis', stem + '.png'))
