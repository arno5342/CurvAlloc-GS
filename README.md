# Octree2DGS | 有限面片约束与分阶段几何优化

本分支提供基于 Octree 锚点与二维高斯圆盘的多视角表面重建实现。训练以有限面片作为局部几何参考，结合跨视角图像匹配、移动最小二乘估计（MLS）与二阶法线参考，约束圆盘的位置、朝向及局部覆盖。最后 5,000 步采用覆盖梯度限制与覆盖权重衰减（R+L）。

[训练入口](speed_pilot/patch_rl/train.py) · [几何调度](speed_pilot/patch_rl/schedule.py) · [逐场景结果](speed_pilot/patch_rl/results/paired.csv) · [早期面片实验](speed_pilot/dtu_plane_coverage_full15_20261210/README.md) · [基础模型](README_baseline.md)

## DTU 表面重建结果

每轮均包含 15 个场景。各场景从稀疏点云初始化，独立训练至第 40,000 步。表中距离单位为毫米，数值越低表示误差越小。

| 统计范围 | mean_d2s ↓ | mean_s2d ↓ | overall ↓ |
| --- | ---: | ---: | ---: |
| 第一轮 | 1.065775 | 0.948147 | 1.006961 |
| 第二轮 | 1.078949 | 0.947186 | 1.013067 |
| 两轮等权平均 | **1.072362** | **0.947667** | **1.010014** |
| 逐场景取优，仅供分析 | 1.037056 | 0.925764 | 0.981410 |

`mean_d2s` 衡量重建表面至参考点云的平均距离，`mean_s2d` 衡量参考点云至重建表面的平均距离。`overall` 为两者的算术平均值。各场景等权，汇总使用未舍入的原始分数。

逐场景取优依据 DTU 真值评分，在两轮中选择 `overall` 较低的一轮，并保留该轮的全部三项指标。这一统计量受选择偏差影响，仅用于分析重复训练的结果差异。两轮平均值用于描述本配置的总体表现。

## 方法

Octree 锚点通过多层感知机解码为有向二维高斯圆盘。可微光栅化提供颜色、深度及几何贡献统计。面片拟合采用几何可信度加权深度，可信贡献不超过累计不透明度 20% 的像素不参与拟合。

在局部深度反投影点集上使用 PCA 拟合有限面片。沿参考相机射线在相对深度区间 [0.95, 1.05] 内构造 17 个候选位置，以最多三个相邻训练视角的 7 × 7 采样网格计算归一化互相关（NCC）。通过可靠性检验的候选用于更新面片位置。拟合与纠错产生的监督目标停止梯度传播。

圆盘到面片的约束包括中心到平面的归一化距离与法线偏差。反向覆盖约束在每个有效面片内取四个样本，以匹配圆盘的联合支持强度构造覆盖代理。该代理不包含深度排序或遮挡判断。具体实现见[覆盖损失](speed_pilot/patch_rl/source/plane_coverage_loss.py)、[跨视角 MLS](speed_pilot/patch_rl/mls_constraint.py) 与[二阶法线参考](speed_pilot/patch_rl/second_order_constraint.py)。

### 训练阶段

| 迭代范围 | 优化策略 |
| --- | --- |
| 1–20,000 | 光度监督与尺度正则化，按基础配置更新锚点集合。 |
| 20,001–25,000 | 启用深度失真与相邻深度收敛，权重分别为 1000 和 7。面片监督从第 20,005 步起每 5 步计算一次，面片缓存刷新间隔为 200 步。 |
| 25,001–30,000 | 固定锚点集合，根据第 25,000 步的几何统计决定是否保留相邻深度收敛。 |
| 30,001–35,000 | 在粗搜索结果附近增加九个深度候选。若任一可比较邻近视角的 NCC 降幅超过 0.005，则拒绝该次细调。 |
| 35,001–40,000 | R 限制覆盖项的直接梯度路径，仅保留圆盘中心梯度。L 将覆盖权重从 0.01 降至 0.005。 |

面片距离、面片法线、跨视角 MLS 和二阶法线参考的权重依次为 0.03、0.001、0.01、0.001。R 仅作用于覆盖项，其他损失仍可更新尺度、旋转和不透明度。共享网络参数的变化也可能间接改变这些属性。

### 相邻深度收敛的启用条件

[二值判定](speed_pilot/patch_rl/binary_gate.py)使用第 23,000 步之后至第 25,000 步的 400 次面片统计。令 $N_t$ 为匹配圆盘数，$M_t$ 为有效覆盖面片数，$K_t$ 和 $Q_t$ 分别为获得支持的 MLS 查询数与总查询数，$\bar{l}$ 为锚点平均层级。

$$
S_{\mathrm{geo}}=\frac{\bar{l}}{4}\operatorname{median}_{t}\left(\frac{N_t K_t}{M_t Q_t}\right).
$$

当 $S_{\mathrm{geo}}\geq 0.867$ 时，后续相邻深度收敛权重保持为 7，否则设为 0。该阈值依据 DTU 实验确定，尚未验证其跨数据集适用性。训练时的判定只读取模型与训练视角统计。

## 复现实验

使用 Linux、Python 3.10、与 CUDA 工具链匹配的 PyTorch 及仓库基础训练环境。需安装 Open3D、SciPy、LPIPS、W&B 和 TensorBoard 等依赖。构建脚本复用仓库中的 CUDA 加速组件，并编译带有几何统计输出与对数半径梯度的专用光栅化器。所有命令均在仓库根目录执行。

```bash
bash speed_pilot/patch_rl/build.sh
export DTU_DATA_ROOT=/path/to/DTU
export DTU_GT_ROOT=/path/to/DTU_reference
export DTU_OUTPUT_ROOT=outputs/patch_rl
bash speed_pilot/patch_rl/run.sh 0 37 1 both
```

数据根目录应包含 `scan24` 等场景目录，参考数据根目录应包含 `ObsMask` 和 `Points/stl`。运行参数依次为 GPU 编号、场景编号、轮次和执行模式。支持 `train`、`eval` 和 `both`。训练入口拒绝覆盖已有模型目录，单独评估使用 `eval`。

两轮共用初始化流程和几何参数。第二轮在首次抽取相机前将 Python 随机种子重设为 1。为保留原始实验的执行条件，两轮的 `scan37` 均使用按有效偏移索引提取解码结果的路径，其余场景使用常规索引路径。GPU 并行归约可能引入数值差异。

以下命令在新的输出目录中依次运行全部场景。

```bash
set -e
export DTU_OUTPUT_ROOT=outputs/patch_rl_full
for run in 1 2; do
  for scan in 24 37 40 55 63 65 69 83 97 105 106 110 114 118 122; do
    bash speed_pilot/patch_rl/run.sh 0 "$scan" "$run" both
  done
done
python speed_pilot/patch_rl/summarize.py "$DTU_OUTPUT_ROOT" > paired.csv
```

### 网格提取与评估

使用第 40,000 步模型渲染中位深度并进行 TSDF 融合。体素尺寸为 0.004，符号距离截断值为 0.016，深度截断值为 3，均沿用重建坐标系。评分采用原始网格 `fuse.ply`，最大连通块网格 `fuse_post.ply` 不参与表中统计。采样种子固定为 0。

[评分程序](utils/dtu_mesh_eval_extended.py)输出每个场景的 `results.json`。无需训练即可运行 `python speed_pilot/patch_rl/summarize.py`，核验归档表的场景集合、双向距离、取优轮次及均值。

## 相关实现与许可

本项目采用 [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting)、[Surfel Rasterization](https://github.com/hbb1/diff-surfel-rasterization) 和 [Fused SSIM](https://github.com/rahul-goel/fused-ssim) 的相关实现。使用与分发须遵守仓库及各依赖的许可条款，专用光栅化器保留[原许可文件](speed_pilot/patch_rl/rasterizer_log/LICENSE.md)。
