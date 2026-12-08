# Octree2DGS 在 DTU 上的训练加速

本分支基于 `octree2dgs` 的 `678fcae` 提交。基础三项改动分别作用于光栅化梯度累加、训练图像的 SSIM 损失以及光栅化反向传播。后续模式进一步优化锚点索引、透明度判定和梯度写回。训练入口按模式启用这些改动。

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

## 后续三阶段优化

新增三个可选模式均包含完整 warp 归约、融合 SSIM 和 RGB 专用反传。

| 模式 | 配置 |
| --- | --- |
| --mode indices | 整数索引复用 |
| --mode early-alpha | 整数索引复用与提前透明度筛选 |
| --mode partial-grad | 再加入连续线程梯度归约，最少连续线程数为 4 |

运行 bash speedup/build.sh 构建新模式共用的 extended 扩展。沿用上面的命令，替换 mode 即可。
后两个阶段的 scan37 额外使用紧凑解码，运行时添加 --compact-decoder。
其他场景使用默认整数索引解码。

### 整数索引复用

[decoder.py](decoder.py) 将可见锚点和保留 offset 的布尔掩码各转换成一次整数索引，
随后用 index_select 复用该索引读取位置、特征、层级、偏移和尺度。
渐进 LOD 也使用同一锚点索引。可选紧凑解码直接读取保留 offset 对应的父锚点数据。

### 提前透明度筛选

[early-alpha.patch](early-alpha.patch) 与 [early_alpha.cuh](early_alpha.cuh) 用屏幕距离
和齐次求交坐标判断贡献。当两个响应均明显低于原合成门槛时，跳过透视除法、深度和指数计算。
距离门槛保留 0.01 的数值余量，齐次分母过小或数值异常时继续使用完整路径。
前向和反传采用对应判定，保留辅助输出与完整辅助反传。

### 连续线程梯度归约

[partial-gradient.patch](partial-gradient.patch) 对同一 warp 中连续且更新同一圆盘的
至少 4 个线程先合并梯度，再由组内首线程原子写回。成员检查在多个梯度通道间复用。
线程不连续、参与数量不足或更新目标不同时沿用原子加。该操作改变浮点求和顺序。

### DTU 实验结果

[三阶段完整评估](results/dtu-three-stages.md)包含每阶段 15 个场景的结果。
所有实验训练 40,000 步，使用全分辨率和留出测试视角。scan63 使用 seed 2，运行入口添加 --seed 2，其他场景使用默认 seed 0。
训练时间单独计量，mesh 导出和评分耗时另计。

| 阶段 | 平均训练时间 | Accuracy (mm) | Completeness (mm) | Overall (mm) | PSNR (dB) | SSIM | LPIPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 整数索引复用 | 9 分 22.14 秒 | 2.0455 | 1.3315 | 1.6885 | 29.440 | 0.88296 | 0.28934 |
| 提前透明度筛选 | 9 分 12.00 秒 | 2.0935 | 1.3306 | 1.7121 | 29.322 | 0.88281 | 0.28950 |
| 连续线程梯度归约 | 9 分 4.28 秒 | 2.0462 | 1.3362 | 1.6912 | 29.365 | 0.88298 | 0.28927 |

阶段表汇总各轮实际实验，scan37 后两阶段额外叠加紧凑解码。
最后一阶段使用 scan37 同卡复跑结果，关闭和开启归约的耗时分别为 783.97 和 784.37 秒，
Overall 分别为 0.9779 和 1.0101 mm。完整配对控制组的平均耗时为 553.68 秒，
Overall 为 1.7110 mm，相邻阶段的均值含有这一实验批次差异。

CUDA 补丁从已评估的实验源码提取，Python 解码器整理成显式函数。
跨场景收益存在波动，部分场景的几何指标下降，需要进一步复跑确认。
移植后的验证结果与原实验目录的完整训练结果分别记录如下。

## 移植验证

新增 extended CUDA 扩展已在 RTX 5090、CUDA 12.8 环境中重新编译。
三个新增模式分别使用普通解码与紧凑解码，在 scan110 上各运行 20 步，共六组，
均完成训练、检查点保存和测试视角评估，日志中跳过非有限更新的次数均为 0。
另在 scan63 上验证了 partial-grad 与 seed 2 的 20 步训练入口。
整理后的两种解码函数在 scan37、scan63 的 40,000 步检查点上各抽查两个训练视角，
输出与实验实现逐值一致，梯度相对 L2 误差小于 1e-6。
这里的短训练用于检查仓库移植，表中的完整 40,000 步指标来自已完成的实验目录。

在一张 RTX 5090 上，复用与补丁源码一致的已编译扩展，对 `scan110` 分别运行了 `warp-ssim` 与 `full` 两组 20 轮检查。两组均完成训练、检查点保存和测试视角评估，日志中非有限损失或梯度的计数均为 0。该检查验证了移植分支的运行路径。独立全新编译以及该分支的 40,000 轮训练耗时和网格评分尚未验证。
