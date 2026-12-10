"""Standalone entrypoint for historical six optimizations and ROI hypotheses."""
import os
from pathlib import Path
import sys

suite = Path(__file__).resolve().parent
sys.path.insert(0,str(suite))
import roi_paired_runtime as roi_experiment

entry = suite/os.environ.get("DTU_SIX_ENTRY","train_partial_grad_indices.py")
source = entry.read_text().replace("speed_pilot/dtu_contiguous_warp_grad/rasterizer",
                                   "speed_pilot/dtu_region_budget/rasterizer")
marker = 'exec(compile(code, str(source), "exec"), namespace)'
assert source.count(marker)==1
source = source.replace(marker,'code = roi_experiment.patch(code)\nnamespace["roi_experiment"] = roi_experiment\n'+marker)
exec(compile(source,str(entry),"exec"),dict(__name__="__main__",__file__=str(entry),roi_experiment=roi_experiment))
