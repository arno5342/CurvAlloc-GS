# Octree2DGS：可信图像纠错与有限面片双向覆盖约束

本分支保存已完成的 DTU 面片改进实验。渲染基元仍是 Octree 锚点解码得到的二维高斯圆盘。新增部分以渲染深度拟合有限面片，用可信的多视角图像匹配修正其深度，并联合约束圆盘贴合与面片覆盖。

## 实验配置

15 个场景均从头训练 40,000 步，seed=0。保留原增密与裁剪流程，每锚点共享一个匹配面片；首次新增约束在第 25,005 步施加，此后每 5 步一次，共 3,000 次。距离、法线、覆盖项权重依次为 0.01、0.001、0.01。面片窗口 15×15，stride=16，每视角最多 512 片，缓存 4 个视角，每 200 步刷新。

图像纠错使用最多三个邻近训练视角，17 个 [0.95,1.05] 深度比例候选与 7×7 采样点；至少两个目标视角有效，并通过纹理、NCC 改善幅度与搜索边界检查。面片拟合及纠错不接收梯度。覆盖项使用匹配圆盘集合的占据代理，不是真实遮挡概率。

运行配置包含梯度归约、融合 SSIM、RGB 专用反传、整数索引复用、提前透明度筛选与连续线程梯度归约。它们是本实验沿用的运行基础，面片约束是单独的几何改动。本分支不叠加深度失真、ROI、低分辨率调度或几何／外观分频。下表为本方法的单次运行结果，不构成这些模块各自有效性的消融证据。

## 安装与训练

需要 Linux、CUDA、与 CUDA 匹配的 PyTorch，以及原 Octree2DGS 环境依赖。mesh 评分另需 Open3D、SciPy、OpenCV；训练入口沿用原生图像评估依赖。先按仓库环境说明安装，再编译本实验的 CUDA 扩展。

```bash
git submodule update --init --recursive
export PYTHON=python
bash speed_pilot/dtu_plane_coverage_full15_20261210/build.sh
export DTU_DATA_ROOT=/path/to/DTU
export DTU_GT_ROOT=/path/to/official_dtu_reference
# 单场景，从零开始训练，不加载已有检查点
bash speed_pilot/dtu_plane_coverage_full15_20261210/run.sh 0 110
bash speed_pilot/dtu_plane_coverage_full15_20261210/eval.sh 0 110
# 可指定某张 GPU 的场景序列；不带场景参数时顺序执行全部 15 个场景
bash speed_pilot/dtu_plane_coverage_full15_20261210/run_all.sh 0 24 37 40
```

训练数据布局为 `$DTU_DATA_ROOT/scan24` 等，包含原数据读取器所需图像、相机与掩码。官方参考目录需包含 `ObsMask` 与 `Points/stl`。数据、模型权重、编译产物及参考点云不上传。

## 数学表达与代码对应

- [公式与边界](FORMULATION.md)：完整公式及参数说明。
- `source/plane_pca.py`、`source/plane_base.py`：深度反投影、PCA 面片与距离／法线项。
- `source/photo_refine.py`：可信图像深度纠错。
- `source/parent_variant.py`：有限面片关联和共享锚点匹配。
- `source/plane_coverage_loss.py`：圆盘集合反向覆盖损失。
- `source/variants.py`：`coverage_photo_strong` 组合。
- `train.py`：独立运行时入口，完整参数更新与训练审计。
- `run.sh`、`eval.sh`：可移植训练及原始 mesh 评分入口。

`speed_pilot/dtu_sync_ab` 保留本实验依赖的历史运行时工具。尽管文件名包含 ROI，本入口固定 `prefix` 模式并覆盖采样和观察方法：没有 ROI 采样、裁剪或概率加权。运行时对训练源码做带计数断言的替换；若上游源码不匹配则报错，不应忽略断言继续训练。

## DTU 结果

单位 mm，三项均越低越好。使用中位深度导出 TSDF，voxel_size=0.004、sdf_trunc=0.016、depth_trunc=3，再按官方 DTU 裁剪及距离口径评分。表中评分对象是 `fuse.ply` 原始 mesh，未用最大连通块筛选后的 `fuse_post.ply` 替代。

| Scene | mean_d2s ↓ | mean_s2d ↓ | overall ↓ |
|---|---:|---:|---:|
| scan110 | 3.338276 | 1.305805 | 2.322040 |
| scan24 | 2.678238 | 1.355478 | 2.016858 |
| scan65 | 1.469843 | 0.872767 | 1.171305 |
| scan106 | 2.194672 | 0.970936 | 1.582804 |
| scan40 | 1.749324 | 0.673982 | 1.211653 |
| scan69 | 1.739700 | 0.780903 | 1.260301 |
| scan37 | 1.560477 | 0.568616 | 1.064547 |
| scan83 | 1.776905 | 1.601129 | 1.689017 |
| scan105 | 1.218654 | 0.696761 | 0.957707 |
| scan63 | 1.666580 | 0.982318 | 1.324449 |
| scan97 | 1.967709 | 1.551172 | 1.759441 |
| scan118 | 2.181974 | 0.820370 | 1.501172 |
| scan55 | 1.603548 | 0.543936 | 1.073742 |
| scan114 | 1.449484 | 0.718385 | 1.083935 |
| scan122 | 1.774017 | 0.624701 | 1.199359 |
| **Mean (15)** | **1.891293** | **0.937817** | **1.414555** |

CSV 原始精度保存在 [results/dtu_15_scenes.csv](results/dtu_15_scenes.csv)。15 个不同场景不是多随机种子重复实验；不能据此声称稳定改善或与独立基线完全同口径。

## 来源与验证范围

新增面片源码从完成这 15 次训练的归档中复制，`results/manifest.json` 保留原始源码 SHA-256 和配置，`results/completion_audit.json` 记录终点与评分齐备情况。`SOURCE_AUDIT.json` 对照归档核验关键文件，并记录为跨机器运行所做的路径适配。运行脚本替换了原机器的数据、Python 和队列路径；公式与损失实现未改。

本次发布执行源码语法、依赖文件、配置、归档哈希与评分均值检查，没有重新训练。CUDA 长训证据来自上述已完成实验；在新环境编译后仍需先做短测核验。快照包含 Adam、RNG、模型及缓存，但本入口未提供经验证的任意步精确恢复接口。

底层 Octree2DGS、2DGS rasterizer、simple-knn 与 fused-ssim 的版权和许可沿用各自文件；不将上游实现描述为新增贡献。
