# Octree2DGS DTU 训练加速

本分支从 `octree2dgs` 的 `678fcae` 提交移植三项训练优化。

| 优化 | 实现 |
| --- | --- |
| 梯度归约 | CUDA 反传中，完整 warp 内各线程更新同一地址时，先归约，再由一个线程做原子加。其余情况走原子加。 |
| 融合 SSIM | 训练损失使用 fused SSIM，采用原训练的 11×11 窗口和 `same` padding。训练目标图不参与求导，评估沿用原 SSIM。 |
| RGB 专用反传 | 光栅化辅助张量没有上游梯度时，调用 RGB 专用 CUDA 路径。有深度或其他辅助梯度时，使用完整反传。 |

## 构建并运行

在已有的 Linux CUDA 和 PyTorch 环境中，从仓库根目录运行。先按原项目要求安装
`simple-knn` 及 Python 依赖。构建脚本从原光栅化子模块创建独立构建副本，
保留子模块的 Git 版本，并固定 fused SSIM 源码版本为
[`a7c48d6`](https://github.com/rahul-goel/fused-ssim/tree/a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38)。

```bash
bash speedup/build.sh
CUDA_VISIBLE_DEVICES=0 python speedup/train.py --mode full -- --eval -s "$DTU_ROOT/scan110" \
  -m outputs/dtu-speedup/scan110 --iterations 40000 --gpu -1 \
  -r -1 --ratio 1 --appearance_dim 0 --fork 2 --base_layer 10 \
  --visible_threshold -1 --dist2level round --update_ratio 0.2 \
  --progressive --levels -1 --init_level -1 --dist_ratio 0.999 \
  --extra_ratio 0.25 --extra_up 0.01
```

使用 `--mode warp` 只开启梯度归约，使用 `--mode warp-ssim` 再开启融合 SSIM，
使用 `--mode full` 同时开启三项。直接用仓库原有的 `train.py`
即可运行基线。比较训练速度和网格质量时，应对两边传入相同的训练参数，并使用
相同的导网格与评分配置。上面使用服务器加速实验的 `-r -1`，仓库
`train_DTU.sh` 的默认分辨率参数为 `-r 2`。
