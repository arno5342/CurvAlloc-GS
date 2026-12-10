"""Extract a colored triangle mesh from a plainoctree2dgs checkpoint (bounded 2DGS TSDF)."""
import argparse
import ast
import math
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image
import torch
from tqdm import tqdm

from gaussian_renderer import render, prefilter_voxel
from scene import Scene, GaussianModel


def checkpoint(path, iteration):
    path = path.resolve()
    if path.is_file():
        match = re.fullmatch(r"iteration_([1-9][0-9]*)", path.parent.name)
        if path.name != "point_cloud.ply" or not match or path.parent.parent.name != "point_cloud":
            raise ValueError("Expected MODEL/point_cloud/iteration_N/point_cloud.ply")
        n = int(match.group(1))
        if iteration is not None and n != iteration:
            raise ValueError("PLY path and --iteration refer to different checkpoints")
        return path.parents[2], n
    if not (path / "cfg_args").is_file():
        raise ValueError(f"Model directory or checkpoint PLY not found: {path}")
    if iteration is None:
        candidates = [int(p.parent.name[10:]) for p in (path / "point_cloud").glob("iteration_*/point_cloud.ply")
                      if re.fullmatch(r"iteration_[1-9][0-9]*", p.parent.name)]
        if not candidates:
            raise ValueError(f"No saved checkpoints in {path}")
        iteration = max(candidates)
    return path, iteration


def load_scene(folder, n):
    call = ast.parse((folder / "cfg_args").read_text().strip(), mode="eval").body
    cfg = argparse.Namespace(**{kw.arg: ast.literal_eval(kw.value) for kw in call.keywords})
    cfg.model_path, cfg.data_device = str(folder), "cpu"
    model = GaussianModel(cfg.feat_dim, cfg.n_offsets, cfg.fork, cfg.use_feat_bank,
                          cfg.appearance_dim, cfg.add_opacity_dist, cfg.add_cov_dist,
                          cfg.add_color_dist, cfg.add_level, cfg.visible_threshold,
                          cfg.dist2level, cfg.base_layer, cfg.progressive, cfg.extend)
    scene = Scene(cfg, model, load_iteration=n, shuffle=False, resolution_scales=cfg.resolution_scales)
    model.eval()
    return cfg, model, scene.train_cameras[cfg.resolution_scales[0]]


def bounding_radius(views):
    poses = np.stack([v.world_view_transform.T.inverse().cpu().numpy() for v in views])
    axes, origins = poses[:, :3, 2], poses[:, :3, 3]
    projectors = np.eye(3) - axes[:, :, None] * axes[:, None, :]
    focus = np.linalg.lstsq(projectors.reshape(-1, 3),
                            (projectors @ origins[:, :, None]).reshape(-1), rcond=None)[0]
    return np.linalg.norm(origins - focus, axis=1).min()


def write_mesh(mesh, path):
    if len(mesh.triangles) == 0:
        raise ValueError("Mesh has no triangles; check depth range, masks and voxel size")
    mesh.compute_vertex_normals()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".ply", delete=False) as f:
        temp = Path(f.name)
    try:
        if not o3d.io.write_triangle_mesh(str(temp), mesh):
            raise OSError(f"Could not write {path}")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    print(f"{path}: {len(mesh.vertices):,} vertices, {len(mesh.triangles):,} triangles", flush=True)


@torch.no_grad()
def extract(args):
    folder, n = checkpoint(args.model or args.ply, args.iteration)
    output = (args.output or folder / "mesh" / f"iteration_{n}" / "fuse_post.ply").resolve()
    raw = output.with_name("fuse.ply" if output.name == "fuse_post.ply" else output.stem + "_raw.ply")
    if output.suffix.lower() != ".ply" or (not args.overwrite and (raw.exists() or output.exists())):
        raise ValueError("Use a new .ply output path or --overwrite for existing mesh outputs")
    if (folder / "point_cloud").resolve() in output.parents:
        raise ValueError("Choose a mesh output outside the source checkpoint tree")
    cfg, model, views = load_scene(folder, n)
    if not views:
        raise ValueError("No training cameras in scene")
    centers = model.get_anchor
    finite_centers = torch.isfinite(centers).all(dim=1).sum().item()
    if not finite_centers or finite_centers != len(centers):
        raise ValueError(f"{folder}, iteration {n}: only {finite_centers}/{len(centers)} "
                         "anchor centers are finite. Select a valid saved iteration.")
    depth_max = args.depth_trunc or 2 * bounding_radius(views)
    voxel = args.voxel_size or depth_max / args.mesh_res
    trunc = args.sdf_trunc or 5 * voxel
    if not np.isfinite(depth_max) or depth_max <= 0:
        raise ValueError("Could not infer the scene bounds; specify --depth_trunc")
    print(f"Iteration {n}, {len(views)} views, depth_trunc={depth_max:g}, voxel={voxel:g}, sdf_trunc={trunc:g}", flush=True)
    tsdf = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel, trunc, o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    pipe = argparse.Namespace(debug=False, compute_cov3D_python=False)
    bg = torch.full((3,), float(cfg.white_background), device="cuda")
    masked = 0
    integrated = 0
    for cam in tqdm(views, desc="Fusing training views"):
        model.set_anchor_mask(cam.camera_center, n, cam.resolution_scale)
        visible = prefilter_voxel(cam, model, pipe, bg)
        pkg = render(cam, model, pipe, bg, visible_mask=visible, render_depth=True)
        depth = torch.lerp(pkg["depth"], pkg["median_depth"], args.depth_ratio)[0].cpu().numpy()
        valid = np.isfinite(depth) & (depth > 0) & (depth < depth_max)
        w, h = cam.image_width, cam.image_height
        # The DTU training bundle stores the foreground mask in the original RGBA PNG.
        png = Path(cfg.source_path) / cfg.images / (cam.image_name + ".png")
        if not args.no_mask and png.is_file():
            with Image.open(png) as image:
                if "A" in image.getbands():
                    alpha = image.getchannel("A").resize((w, h), Image.Resampling.NEAREST)
                    valid &= np.asarray(alpha) >= 128
                    masked += 1
        if not valid.any():
            continue
        rgb = pkg["render"].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).contiguous().cpu().numpy()
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb), o3d.geometry.Image(np.where(valid, depth, 0).astype(np.float32)),
            depth_scale=1., depth_trunc=depth_max, convert_rgb_to_intensity=False)
        intr = o3d.camera.PinholeCameraIntrinsic(w, h, w / (2 * math.tan(cam.FoVx / 2)),
                    h / (2 * math.tan(cam.FoVy / 2)), (w-1) / 2, (h-1) / 2)
        tsdf.integrate(rgbd, intr, cam.world_view_transform.T.contiguous().cpu().numpy())
        integrated += 1
    print(f"Integrated {integrated}/{len(views)} views; applied {masked} RGBA masks")
    if integrated == 0:
        raise ValueError(f"{folder}, iteration {n}: no views had positive finite depth inside "
                         f"the mask and depth range (0, {depth_max:g}); {masked} masks applied.")
    mesh = tsdf.extract_triangle_mesh()
    write_mesh(mesh, raw)
    labels, counts, _ = mesh.cluster_connected_triangles()
    counts = np.asarray(counts)
    threshold = max(args.min_cluster_size, np.sort(counts)[-min(args.num_cluster, len(counts))])
    mesh.remove_triangles_by_mask(counts[np.asarray(labels)] < threshold)
    mesh.remove_unreferenced_vertices()
    write_mesh(mesh, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ply", nargs="?", type=Path, help="Trained point_cloud.ply")
    parser.add_argument("-m", "--model", type=Path, help="Model directory (defaults to latest iteration)")
    parser.add_argument("-o", "--output", type=Path, help="Cleaned PLY destination; raw mesh saved alongside")
    parser.add_argument("--iteration", type=int)
    parser.add_argument("--depth_ratio", type=float, default=1., help="0 expected depth, 1 median depth (DTU default)")
    parser.add_argument("--depth_trunc", type=float)
    parser.add_argument("--voxel_size", type=float)
    parser.add_argument("--sdf_trunc", type=float)
    parser.add_argument("--mesh_res", type=int, default=1024)
    parser.add_argument("--num_cluster", type=int, default=50)
    parser.add_argument("--min_cluster_size", type=int, default=50)
    parser.add_argument("--no_mask", action="store_true", help="Include background outside input RGBA masks")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if bool(args.ply) == bool(args.model):
        parser.error("Supply either the checkpoint PLY or -m MODEL")
    if not 0 <= args.depth_ratio <= 1:
        parser.error("--depth_ratio must be between 0 and 1")
    for key in ("depth_trunc", "voxel_size", "sdf_trunc", "mesh_res", "num_cluster", "min_cluster_size", "iteration"):
        value = getattr(args, key)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"--{key} must be positive and finite")
    extract(args)
