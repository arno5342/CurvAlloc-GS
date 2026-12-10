# Octree2DGS 面片改进实验

本分支包含可信图像纠错与有限面片双向覆盖约束的完整源码、运行脚本及 DTU 15 场景结果。

**[方法说明、训练命令与评估表](speed_pilot/dtu_plane_coverage_full15_20261210/README.md)**

---

# plainoctree2dgs

Octree anchors generate oriented 2D Gaussian disks. Each anchor stores three offset scales and two base tangent scales. Each generated primitive has two radii and a quaternion. The training size penalty uses the product of the tangent radii. The plane orientation loss aligns the quaternion's local Z axis to the world-space PCA normal. Initialize new runs from the scene point cloud. Previous ellipsoid checkpoints use a different scale and MLP layout.

## DTU training acceleration

See [DTU training acceleration](speedup/README.md) for the CUDA changes, build instructions, and validation protocol.

## Train and render

```bash
cd /mnt/nvme1n1/zhutianchi/ACDoctree/plainoctree2dgs
bash train_test.sh -d db/drjohnson --gpu 1 --lambda_plane 0.01 --lambda_plane_normal 0.001
```

The launcher prints the model directory and writes the command and training log there. Omitting the scene selection uses drjohnson, bedroom and playroom. Training defaults to 40000 iterations with the plane losses active from iteration 1. To export test-view RGB, camera-Z expected depth, alpha, and PCA estimates from a completed model:

```bash
CUDA_VISIBLE_DEVICES=1 /mnt/nvme1n1/zhutianchi/miniconda/envs/octree-gs/bin/python render.py -m "$MODEL_DIR" --skip_train --render_depth --estimate_planes
```

Set MODEL_DIR to the printed directory. Expected depth divides the surfel rasterizer's accumulated camera-Z by accumulated alpha. Uncovered pixels receive zero. Geometry and color use the same rasterization pass.

## Server build

The verified environment is the server's octree-gs Python 3.10 environment, PyTorch 2.10.0+cu128, CUDA 12.8 and RTX 5090. The renderer is built in place. For a rebuild in that environment:

```bash
conda activate octree-gs
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
(cd submodules/diff-surfel-rasterization && TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=4 python setup.py build_ext --inplace)
```

The main package links to the extension inside the project. The server build uses the GLM headers bundled with the parent Octree implementation. The upstream environment.yml is a legacy dependency list.

Upstream: [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) and [surfel rasterizer e0ed020](https://github.com/hbb1/diff-surfel-rasterization/tree/e0ed0207b3e0669960cfad70852200a4a5847f61). See the project and submodule licenses.
