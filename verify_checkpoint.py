"""Reject nonfinite parameters before rendering a saved DTU scan."""
from pathlib import Path
import sys

import numpy as np
from plyfile import PlyData
import torch

path = Path(sys.argv[1])
ply = PlyData.read(path / "point_cloud.ply")["vertex"].data
bad = [column for column in ply.dtype.names if not np.isfinite(ply[column]).all()]
for name in ("color_mlp.pt", "cov_mlp.pt", "opacity_mlp.pt"):
    for key, value in torch.jit.load(str(path / name), map_location="cpu").state_dict().items():
        if not torch.isfinite(value).all().item():
            bad.append(f"{name}:{key}")
if bad:
    raise SystemExit(f"Invalid {path}; nonfinite parameters: {', '.join(bad)}")
print(f"Finite {path}: {len(ply)} anchors")
