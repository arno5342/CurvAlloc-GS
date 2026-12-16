# Octree2DGS · 有限面片与曲率引导的法线约束

本项目用八叉树锚点解码二维高斯圆盘，在 DTU 多视角图像上训练并重建表面。根目录的 [train_DTU.sh](train_DTU.sh) 负责批量调度，直接调用根目录的 [train.py](train.py) 完成训练。也可以使用 `bash run.sh`，它与 `train_DTU.sh` 是同一入口。

## 1. 训练

在项目根目录运行。先预览命令，再启动单个场景或批量任务。下列示例分别使用不同的实验名，避免覆盖已有目录。

```bash
bash train_DTU.sh --gpu 2 -r 1 --plane_loss_interval 100 -l interval_100 --dry-run

# 训练 scan24，随后提取网格和评分
bash train_DTU.sh --gpu 2 -d scan24 -r 1 --plane_loss_interval 100 -l single_24 --mode both

# 后台依次训练 15 个场景
nohup bash train_DTU.sh -r 1 --gpu 2 --plane_loss_interval 100 -l interval_100 > train_100.log 2>&1 &
```

| 参数 | 默认值 | 用途 |
| --- | --- | --- |
| `--gpu` | 必填 | 使用一张指定的 GPU |
| `-d` | 全部 15 个场景 | 可多次指定，如 `-d scan24 -d scan37` |
| `-l` | 空 | 在输出根目录下增加一个实验目录 |
| `--run` | 1 | 可选 1、2，控制相机抽样轮次 |
| `-r` | -1 | 自动选择分辨率。1 为原始分辨率 |
| `--iterations` | 40000 | 最终训练步数及网格导出步数 |
| `--plane_loss_interval` | 5 | 面片、覆盖、MLS 和二阶法线损失共用步数间隔 |
| `--lambda_dist` / `--lambda_normal` | 1000 / 0.05 | 2DGS 深度畸变与法线一致性权重 |
| `--depth_ratio` | 1 | 训练时用于估算法线的深度，0 为期望深度，1 为中值深度 |
| `--mode` | train | train 仅训练，eval 从已有模型提取网格并评分，both 依次完成三步 |

旧位置参数格式 `bash train_DTU.sh 2 24 1 train` 依次指定 GPU、场景、轮次、模式。位置参数省略模式时默认 both。每次训练从头开始，已有场景目录会触发保护。变更实验名即可单独运行。复现间隔 1000 时须同时传入 `--plane_loss_interval 1000 -l interval_1000`，文件名不会改变训练设置。

## 2. 网格导出与 DTU 评分

```bash
bash mesh.sh --gpu 2 -l interval_100
bash mesh_eval.sh -l interval_100

# 查看单个场景的误差点云
bash mesh_eval.sh -l interval_100 -d scan24 --visualize
```

导出及评估沿用训练的 `-l`、`--run`、`--iterations` 和 `-d`。网格导出默认使用中值深度、训练图像掩码和分辨率为 1024 的 TSDF 融合，已有完整网格会被跳过。更改提取参数时应明确指定 `--overwrite`。评分使用后处理网格 `fuse_post.ply`，采样种子默认为 0。双向距离与其算术平均值均以毫米计，越低越好。

| 产物 | 示例路径 |
| --- | --- |
| 模型与训练日志 | `outputs/patch_rl/interval_100/run1/scan24/` |
| 最终高斯、MLP | `…/scan24/point_cloud/iteration_40000/` |
| 网格 | `…/scan24/mesh/iteration_40000/{fuse.ply,fuse_post.ply}` |
| 评分 | `mesh_eval/patch_rl/interval_100/run1/iteration_40000/scan24/results.json` |
| 全部场景汇总 | `mesh_eval/patch_rl/interval_100/run1/iteration_40000/summary.csv` |

单个或部分场景生成 `summary_24.csv` 等带场景编号的表格。未指定实验名时，路径中略去 `interval_100/`。如需指定现有模型的直接父目录，可用 `mesh.sh --output-root DIR` 或 `mesh_eval.sh --model-root DIR --output REPORT_DIR`，此时 DIR 直接包含各 scan 目录。

## 3. 方法与实现

- [训练调度](geometry/schedule.py) 在第 3001 步和 7001 步分别启用 [2DGS 深度畸变与法线一致性](utils/surfel_regularization.py)。启用后每步计算。
- 第 20000 步后，在步数为面片间隔整数倍时执行 [有限面片拟合](geometry/plane_base.py) 和 [锚点匹配](geometry/patch_assignment.py)。采用 15 × 15 窗口、16 像素采样步长、最多 512 个面片和 4 个缓存视角。面片刷新至少相隔 200 步。
- 中心距离与面片朝向权重分别为 0.03 和 0.001。[跨视角 MLS](geometry/mls_constraint.py) 权重为 0.01。[二阶法线约束](geometry/second_order_constraint.py) 权重为 0.001，根据邻近面片的法线变化估计局部曲率趋势，引导圆盘旋转。锚点增密使用梯度统计。
- 第 30000 步后增加光度校验。第 35000 步后，[覆盖项](geometry/plane_coverage_loss.py) 权重从 0.01 降至 0.005，其梯度仅更新圆盘中心。
- `schedule_config.json` 保存实际调度，`pilot_audit.json`、`mls_audit.json` 与 `second_order_audit.json` 分别记录面片匹配、MLS 和二阶法线计算情况。短于 20001 步的默认训练不会测试面片分支。

## 4. 环境和构建

已配置的服务器可直接使用训练脚本。其他机器需要 Linux、NVIDIA GPU、与 PyTorch 匹配的 CUDA 编译工具链及 C++ 编译器。环境文件按 Python 3.10、PyTorch 2.10 和 CUDA 12.8 配置。

```bash
git submodule update --init --recursive
conda env create -f environment.yml
conda activate plane-mieux-change
export PYTHON="$(command -v python)"
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
bash build.sh
```

[构建脚本](build.sh) 检查 Simple-KNN，编译融合 SSIM、训练专用光栅器及渲染和网格导出所需的标准光栅器。渲染及图像质量评估入口为 [render.py](render.py) 和 [metrics.py](metrics.py)。首次计算 LPIPS 需要对应的预训练权重。

| 环境变量 | 用途 |
| --- | --- |
| `PYTHON` | 指定训练与构建解释器。训练脚本优先使用本机已有的 `plainoctree2dgs-mesh` 环境，未找到时使用当前 Python |
| `MESH_PYTHON` | 单独指定网格提取与评估解释器，优先于 `PYTHON` |
| `DTU_DATA_ROOT` | 包含 scan24 等目录的数据集根目录，本机默认 `/mnt/nvme1n1/zhutianchi/AD/dataset/DTU` |
| `DTU_GT_ROOT` | 包含 Points/stl 和 ObsMask 的真值目录，默认同数据集根目录 |
| `DTU_OUTPUT_ROOT` | 包含各实验目录的模型根目录，默认 `outputs/patch_rl` |

## 5. 相关实现与许可

项目使用 [Octree-GS](https://github.com/city-super/Octree-GS)、[2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting)、[Surfel Rasterization](https://github.com/hbb1/diff-surfel-rasterization) 和 [Fused SSIM](https://github.com/rahul-goel/fused-ssim) 的相关实现。使用与分发须遵循 [项目许可](LICENSE.md)、[训练光栅器许可](rasterizer_log/LICENSE.md) 和 [Fused SSIM 许可](dependencies/fused-ssim/LICENSE)。
