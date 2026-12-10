"""DTU mesh distances in mm following hbb1/2d-gaussian-splatting/scripts/eval_dtu."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.io import loadmat
from scipy.spatial import cKDTree

SCANS = [24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122]
METRICS = ("mean_d2s", "mean_s2d", "overall")


def cull_mesh(path, scene):
    mesh = o3d.io.read_triangle_mesh(str(path))
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    if not len(faces) or not np.isfinite(vertices).all():
        raise ValueError(f"Invalid triangle mesh: {path}")
    mask_files = {int(p.stem): p for p in (scene / "mask").glob("*.png") if p.stem.isdecimal()}
    y, x = np.ogrid[-24:25, -24:25]
    disk = (x*x + y*y <= 24**2).astype(np.uint8)
    keep = np.ones(len(vertices), dtype=bool)
    with np.load(scene / "cameras.npz") as cams:
        ids = sorted(int(k[10:]) for k in cams.files if k.startswith("world_mat_") and k[10:].isdigit())
        if not ids or set(ids) != mask_files.keys():
            raise ValueError(f"Camera and mask indices differ in {scene}")
        scale = cams["scale_mat_0"]
        for i in ids:
            if not np.allclose(cams[f"scale_mat_{i}"], scale):
                raise ValueError(f"Inconsistent scene normalization in camera {i}")
            mask = cv2.imread(str(mask_files[i]), cv2.IMREAD_COLOR)
            if mask is None or not mask.any():
                raise ValueError(f"Empty DTU silhouette: {mask_files[i]}")
            mask = cv2.dilate((mask[:, :, 0] > 0).astype(np.uint8), disk)
            h, w = mask.shape
            proj = (cams[f"world_mat_{i}"] @ scale)[:3].astype(np.float64)
            proj /= np.linalg.norm(proj[2, :3])
            active = np.flatnonzero(keep)
            camera = vertices[active] @ proj[:, :3].T + proj[:, 3]
            with np.errstate(divide="ignore", invalid="ignore"):
                u, v = (camera[:, :2] / (camera[:, 2:] + 1e-6)).T
            inside = (u > 0) & (u < w-1) & (v > 0) & (v < h-1)
            keep[active[inside]] = mask[np.rint(v[inside]).astype(int), np.rint(u[inside]).astype(int)] > 0
    mesh.remove_vertices_by_mask(~keep)
    if not len(mesh.triangles):
        raise ValueError(f"No triangles survived silhouette culling: {path}")
    mesh.transform(scale.astype(np.float64))
    return mesh


def sample_surface(mesh, spacing):
    vertices = np.asarray(mesh.vertices)
    tri = vertices[np.asarray(mesh.triangles)]
    u, v = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    lu, lv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
    area = np.linalg.norm(np.cross(u, v), axis=1)
    valid = area > 0
    step = spacing * np.sqrt(lu[valid] * lv[valid] / area[valid])
    divisions = np.floor(np.column_stack((lu[valid], lv[valid])) / step[:, None]).astype(int)
    # Group equal triangle grids so the 2DGS half-cell samples can be generated in batches.
    shapes, groups = np.unique(divisions, axis=0, return_inverse=True)
    order = np.argsort(groups, kind="stable")
    ends = np.cumsum(np.bincount(groups))
    valid_ids = np.flatnonzero(valid)
    samples = [vertices]
    for (nx, ny), indices in zip(shapes, np.split(order, ends[:-1])):
        if nx == 0 or ny == 0:
            continue
        a, b = np.meshgrid((np.arange(nx) + .5)/nx, (np.arange(ny) + .5)/ny, indexing="ij")
        inside = a + b < 1
        a, b = a[inside, None], b[inside, None]
        if len(a):
            ids = valid_ids[indices]
            batch = max(1, 250000 // len(a))
            for start in range(0, len(ids), batch):
                idx = ids[start:start + batch]
                points = tri[idx, 0, None] + u[idx, None]*a + v[idx, None]*b
                samples.append(points.reshape(-1, 3))
    return np.concatenate(samples)


def thin(points, seed):
    np.random.default_rng(seed).shuffle(points, axis=0)
    tree = cKDTree(points)
    keep = np.ones(len(points), dtype=bool)
    for start in range(0, len(points), 16384):
        candidates = start + np.flatnonzero(keep[start:start+16384])
        neighbors = tree.query_ball_point(points[candidates], 0.2, workers=4)
        for idx, nearby in zip(candidates, neighbors):
            if keep[idx]:
                keep[nearby] = False
                keep[idx] = True
    return points[keep]


def distances(reference, query):
    if not len(reference) or not len(query):
        raise ValueError("Empty evaluation region; check coordinates and observation masks")
    d = cKDTree(reference).query(query, k=1, workers=4)[0]
    accepted = d[d < 20.]
    if not len(accepted):
        raise ValueError("All distances exceed the DTU 20 mm cutoff")
    return float(accepted.mean()), d


def error_cloud(path, points, indices, dist):
    colors = np.zeros_like(points, dtype=float)
    colors[:, 2] = 1
    shade = 1 - np.minimum(dist / 10, 1)
    colors[indices] = np.column_stack((np.ones_like(shade), shade, shade))
    colors[indices[dist >= 20]] = [0, 1, 0]
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud.colors = o3d.utility.Vector3dVector(colors)
    if not o3d.io.write_point_cloud(str(path), cloud):
        raise OSError(path)


def evaluate(scan, path, args, out):
    gt_file = args.gt / "Points/stl" / f"stl{scan:03}_total.ply"
    obs_file = args.gt / "ObsMask" / f"ObsMask{scan}_10.mat"
    plane_file = args.gt / "ObsMask" / f"Plane{scan}.mat"
    for src in (path, gt_file, obs_file, plane_file):
        if not src.is_file():
            raise FileNotFoundError(src)
    mesh = cull_mesh(path, args.data_root / f"scan{scan}")
    pred = thin(sample_surface(mesh, 0.2), args.seed)
    mat = loadmat(str(obs_file))
    box, obs = mat["BB"].astype(np.float32), mat["ObsMask"]
    in_box = np.flatnonzero(np.all((pred >= box[0]-60) & (pred < box[1]+120), axis=1))
    grid = np.rint((pred[in_box] - box[0])/mat["Res"]).astype(int)
    valid = np.all((grid >= 0) & (grid < obs.shape), axis=1)
    observed = in_box[valid][obs[tuple(grid[valid].T)].astype(bool)]
    ref_cloud = o3d.io.read_point_cloud(str(gt_file))
    ref = np.asarray(ref_cloud.points)
    plane = loadmat(str(plane_file))["P"].reshape(4)
    above = np.flatnonzero(ref @ plane[:3] + plane[3] > 0)
    acc, d2s = distances(ref, pred[observed])
    comp, s2d = distances(pred[in_box], ref[above])
    out.mkdir(parents=True, exist_ok=True)
    if args.visualize:
        if not o3d.io.write_triangle_mesh(str(out / "culled_mesh.ply"), mesh):
            raise OSError(out / "culled_mesh.ply")
        error_cloud(out / f"vis_{scan:03}_d2s.ply", pred, observed, d2s)
        error_cloud(out / f"vis_{scan:03}_s2d.ply", ref, above, s2d)
    result = dict(scan=scan, mesh=str(path.resolve()), seed=args.seed, unit="mm",
                  mean_d2s=acc, mean_s2d=comp, overall=(acc+comp)/2,
                  culled_triangles=len(mesh.triangles), d2s_evaluated=len(d2s),
                  d2s_under_20mm=int((d2s < 20).sum()), s2d_evaluated=len(s2d),
                  s2d_under_20mm=int((s2d < 20).sum()))

    result.update(
        d2s_p90_mm=float(np.quantile(d2s, 0.9)), s2d_p90_mm=float(np.quantile(s2d, 0.9)),
        d2s_over_20mm_fraction=float(np.mean(d2s >= 20)), s2d_over_20mm_fraction=float(np.mean(s2d >= 20)),
    )
    for threshold in (1, 2):
        precision = float(np.mean(d2s < threshold))
        recall = float(np.mean(s2d < threshold))
        result.update({
            f"precision_at_{threshold}mm": precision,
            f"recall_at_{threshold}mm": recall,
            f"f1_at_{threshold}mm": (2 * precision * recall / (precision + recall)) if precision + recall else 0.,
        })

    (out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def scan_id(value):
    number = int(value.removeprefix("scan"))
    if number < 1:
        raise argparse.ArgumentTypeError("scan must be positive")
    return number


def mesh_path(args, scan):
    if args.mesh:
        return args.mesh
    scene = args.model_root / f"scan{scan}"
    suffix = Path("mesh") / f"iteration_{args.iterations}" / "fuse_post.ply"
    if args.logdir == "baseline":
        runs = sorted((scene / "baseline").glob("????-??-??_??:??:??"), reverse=True)
        for run in runs:
            mesh = run / suffix
            if mesh.is_file() and mesh.stat().st_size > 0:
                return mesh
        raise FileNotFoundError(f"No exported {suffix} under {scene}/baseline/<timestamp>")
    return scene / args.logdir / suffix


def main():
    parser = argparse.ArgumentParser(description="Evaluate Octree-GS DTU meshes in millimetres using the 2DGS protocol")
    parser.add_argument("-d", "--scan", action="append", type=scan_id, help="Repeat to select scans (default: all 15)")
    parser.add_argument("-l", "--logdir", default="baseline",
                        help="Default: latest baseline run with an exported mesh per scan. Use baseline/<timestamp> to pin a run.")
    parser.add_argument("--iterations", "--iteration", type=int, default=40000)
    parser.add_argument("--model-root", type=Path, default=Path("outputs/DTU"), help="Root containing scan directories (default: outputs/DTU)")
    parser.add_argument("--data-root", type=Path, default=Path("data/DTU"))
    parser.add_argument("--gt", type=Path, help="Root containing Points/stl and ObsMask (default: data root)")
    parser.add_argument("--mesh", type=Path, help="Explicit normalized mesh for a single selected scan")
    parser.add_argument("--output", type=Path, help="Directory for per-scan JSON and summary.csv")
    parser.add_argument("--visualize", action="store_true", help="Save culled mesh and both distance-colored clouds")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    scans = list(dict.fromkeys(args.scan or SCANS))
    if args.mesh and len(scans) != 1:
        parser.error("--mesh requires one -d scan")
    args.gt = args.gt or args.data_root
    out = args.output or Path("mesh_eval") / args.logdir / f"iteration_{args.iterations}"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    failed = []
    for scan in scans:
        path = None
        try:
            path = mesh_path(args, scan)
            print(f"Evaluating scan{scan}: {path}", flush=True)
            result = evaluate(scan, path, args, out / f"scan{scan}")
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            print(f"scan{scan} failed: {exc}", flush=True)
            failed.append(scan)
            rows.append(dict(scan=scan, mesh=str(path) if path else "", status=str(exc)))
            continue
        print("  Accuracy {:.4f}, completeness {:.4f}, overall {:.4f} mm".format(*(result[k] for k in METRICS)), flush=True)
        rows.append(dict(scan=scan, mesh=result["mesh"], status="ok", **{k:result[k] for k in METRICS}))
    if not failed:
        rows.append(dict(scan="mean", status=f"{len(scans)} scans", **{k:np.mean([r[k] for r in rows]) for k in METRICS}))
    name = "summary.csv" if scans == SCANS else "summary_" + "_".join(map(str, scans)) + ".csv"
    with (out / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, ["scan", *METRICS, "mesh", "status"])
        writer.writeheader()
        writer.writerows(rows)
    print(out / name, flush=True)
    if failed:
        raise SystemExit(f"Failed scans: {failed}")


if __name__ == "__main__":
    main()
