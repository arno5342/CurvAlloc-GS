"""Run the shared mesh exporter with the experiment rasterizer first on PYTHONPATH."""

import runpy

if __name__ == "__main__":
    runpy.run_module("mesh_dtu", run_name="__main__")
