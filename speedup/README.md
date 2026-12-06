# Octree2DGS 在 DTU 上的训练加速

本分支基于 `octree2dgs` 的 `678fcae` 提交。三项改动分别作用于光栅化梯度累加、训练图像的 SSIM 损失以及光栅化反向传播。训练入口按模式启用这些改动，模型结构、增密策略和网格评估沿用基线实现。

## 实现

| 方法 | 启用条件与计算路径 |
| --- | --- |
| Warp 内梯度归约 | 当完整 warp 的线程均写入同一梯度地址时，先用 warp shuffle 求和，再由一个线程执行 `atomicAdd`。部分线程活跃或写入地址不同时，沿用逐线程原子加。归约改变浮点累加顺序，因此不要求梯度逐位一致。 |
| 融合 SSIM | 训练损失调用 fused SSIM，采用与基线一致的 11 × 11 高斯窗口和 `same` padding。梯度仅对预测图像计算。最终图像评估继续使用原有 SSIM 实现。 |
| RGB 专用反传 | 缺失的输出梯度以空值传递。当光栅化的辅助输出没有上游梯度时，选择 RGB 专用 CUDA 内核。若辅助输出收到梯度，则调用完整的反传内核，保留深度、法线等辅助量的梯度路径。 |

源码入口为 [梯度归约补丁](warp-gradient.patch)、[融合 SSIM 接口](loss.py)和 [RGB 反传补丁](rgb-backward.patch)。光栅化器以仓库锁定的 surfel 子模块为基础。构建脚本使用独立的源码副本，fused SSIM 固定在 [上游提交 `a7c48d6`](https://github.com/rahul-goel/fused-ssim/tree/a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38)。

## 构建与运行

在 Linux CUDA 环境中，先按[项目说明](../README.md)配置 PyTorch、`simple-knn` 和其他依赖。使用同一个 Python 环境构建扩展和运行训练。可用 `CUDA_HOME` 和 `TORCH_CUDA_ARCH_LIST` 指定工具链和目标 GPU 架构。

```bash
bash speedup/build.sh
```

以下命令从头训练 DTU `scan110` 至 40,000 轮，`DTU_ROOT` 指向包含 `scan110` 的数据目录。分辨率采用原加速实验的 `-r -1` 设置。仓库的 `train_DTU.sh` 默认传入 `-r 2`，配对比较时应显式对齐。

```bash
CUDA_VISIBLE_DEVICES=0 python speedup/train.py --mode full -- \
  --eval -s "$DTU_ROOT/scan110" -m outputs/dtu-speedup/scan110 \
  --iterations 40000 --gpu -1 -r -1 --ratio 1 --appearance_dim 0 \
  --fork 2 --base_layer 10 --visible_threshold -1 --dist2level round \
  --update_ratio 0.2 --progressive --levels -1 --init_level -1 \
  --dist_ratio 0.999 --extra_ratio 0.25 --extra_up 0.01
```

| 配置 | 入口 |
| --- | --- |
| 基线 | `python train.py` |
| 梯度归约 | `python speedup/train.py --mode warp --` |
| 梯度归约＋融合 SSIM | `python speedup/train.py --mode warp-ssim --` |
| 梯度归约＋融合 SSIM＋RGB 专用反传 | `python speedup/train.py --mode full --` |

比较基线与加速配置时，使用同一 GPU、相同随机种子、训练与测试划分、分辨率、训练参数和评估频率。单独记录训练、网格导出与 DTU 评分耗时。用同一轮检查点和同一套网格提取参数评分，并记录 Accuracy、Completeness、Overall（单位为 mm，越低越好）。Overall 为 Accuracy 与 Completeness 的算术平均。留出的测试视角报告 PSNR、SSIM 和 LPIPS。

## 移植验证

在一张 RTX 5090 上，复用与补丁源码一致的已编译扩展，对 `scan110` 分别运行了 `warp-ssim` 与 `full` 两组 20 轮检查。两组均完成训练、检查点保存和测试视角评估，日志中非有限损失或梯度的计数均为 0。该检查验证了移植分支的运行路径。独立全新编译以及该分支的 40,000 轮训练耗时和网格评分尚未验证。
