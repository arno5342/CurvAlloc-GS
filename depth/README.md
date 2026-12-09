# 射线深度正则化实验

本目录实现 Octree2DGS 的三种几何训练配置：标准深度失真、相邻交点深度收敛，以及两项组合。训练入口为 `depth/train.py`，原始 `train.py` 不变。代码以 `octree2dgs` 提交 `678fcae` 为基础，继承 `dtu-training-speedup` 提交 `d2032c5` 的运行优化。

深度正则用于改变几何优化目标；六项加速用于执行训练。两者分别说明，不将加速实现计为深度方法的算法贡献。默认启用整数索引复用、融合 SSIM、提前透明度筛选和连续线程梯度归约。RGB 专用反传只在辅助输出没有梯度时生效；深度正则参与反传时使用完整辅助反传。scan37 的归档实验另外使用紧凑解码，运行时传入 `--compact-decoder`。

## 1. 两种深度约束

对按原光栅化列表顺序合成的交点，记有效不透明度为 alpha_i，前缀透过率为 T_i，权重 w_i=T_i alpha_i。标准失真辅助通道累积

    D_std = sum_{j<i} w_i w_j (m_i-m_j)^2
    m_i = far/(far-near) * (1-near/z_i).

near、far 沿用光栅化器常量。训练使用所有像素辅助通道的均值，标准权重为1000。这一项来自2DGS，不作为新增公式贡献。

相邻配置在原合成路径上，只对前缀透过率大于0.09的有效交点维护前一个交点。设未乘不透明度的高斯响应为 g_i=exp(power_i)，相邻有效交点间隔为 delta_i=z_i-z_prev。若 |delta_i| 不超过场景相机范围的1/4，前向累积

    D_adj += min(g_i,g_prev) * delta_i^2.

这并非跨相机的深度一致性：约束发生在单条相机射线的相邻有效交点之间。列表顺序、遮挡和响应阈值沿用当前2DGS实现。

**相邻项使用实验中的显式代理梯度，不是上述前向表达式的完整自动微分。** 对当前交点与前后邻居的差 delta，深度方向累加

    grad_z += 2 * min(g_i,g_neighbor) * delta * s(delta)
    s(delta) = 1.25 if delta>0 else 1.

邻接、门控和响应权重不求导；不直接向相邻项的不透明度传播梯度。1.25是不对称的历史实验设置，使两层中心像素控制例的梯度为[-0.2,0.25]。因此不能将该实现描述为对一个对称标量能量的精确梯度下降，也不能仅凭前向公式宣称误差界或收敛保证。源代码 `convergenceDepthGrad()` 与下方CUDA检查共同定义实际算法。

组合配置使用原图像损失与尺度正则，增加两个辅助项：

    L = L_RGB + 0.01 * L_scale + 1000 * mean(D_std) + 7 * mean(D_adj).

标准项和相邻项分别执行渲染与反传，累计到同一个优化器更新；增密阶段的屏幕空间梯度也累加。两次渲染的环境开关持续到各自反传结束，禁止在两次反传之间执行 optimizer.step()。额外渲染成本应计入训练耗时。

## 2. 构建

环境需具备项目原有的 PyTorch、CUDA、simple-knn 及 Python 依赖。已验证环境为 Python3.10、PyTorch2.10/cu128、CUDA12.8、RTX5090。构建示例：

```bash
git submodule update --init --recursive
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS=3
bash speedup/build.sh
bash depth/build.sh
```

`speedup/build.sh` 提供固定提交的 fused SSIM。`depth/build.sh` 独立编译 `depth/rasterizer`，使用仓库子模块中的GLM。也可显式设置 `GLM_INCLUDE_DIR` 指向包含 `glm/glm.hpp` 的只读目录。不要提交 `.so`、构建目录、数据、检查点或凭据。

该CUDA目录保留已完成长训的实验源码及上游许可证，不改写为另一种相邻损失；构建脚本仅将GLM路径改为可配置路径。

## 3. 运行

三种模式共享入口，只替换 `--mode`：

```bash
CUDA_VISIBLE_DEVICES=0 python depth/train.py --mode combined --seed 0 -- \
  --eval -s "$DTU_ROOT/scan110" -m outputs/depth/scan110-combined \
  --iterations 40000 --gpu -1 -r -1 --ratio 1 --appearance_dim 0 \
  --fork 2 --base_layer 10 --visible_threshold -1 --dist2level round \
  --update_ratio 0.2 --progressive --levels -1 --init_level -1 \
  --dist_ratio 0.999 --extra_ratio 0.25 --extra_up 0.01
```

| 模式 | 标准失真 | 相邻收敛 |
|---|---|---|
| `distortion` | 开启 | 关闭 |
| `convergence` | 关闭 | 开启 |
| `combined` | 开启 | 开启 |

默认 `--distortion-start 3000`、`--convergence-start 10000`，分别从第3001和10001步开始。权重可通过 `--distortion-weight`、`--convergence-weight` 显式传入。seed为37/83用1、63用2，其余用0；scan37另加 `--compact-decoder`。PCA面片损失必须为0，入口会拒绝叠加，以保持本轮实验定义。

`depth_config.json` 保存深度配置，原有 `cfg_args` 保存上游训练选项。中间恢复只接受原训练入口支持的检查点；推理PLY不包含完整恢复状态，不得当作完整续训。

## 4. 异常处理

默认 `--recovery rgb`：反传后、优化器及增密统计更新前检查非有限损失与梯度。若异常，丢弃该步梯度，在同一相机重算RGB与原尺度正则。仍异常时跳过参数更新与增密统计；连续5次跳过即停止。每次回退写入 `depth_recovery_events.jsonl`。正常步骤的两项损失保持不变。

`--recovery error` 在第一次非有限更新前停止，用于诊断。回退改变异常步骤的有效目标，必须报告其次数，不能把启用回退的运行与未启用回退的运行写成完全相同的流程。归档组合长训的scan37回退1次，scan83回退12次，均无跳过参数更新；另外三个重跑场景为0次。

## 5. 检查与移植验证

```bash
# 仅检查训练源码转换，不初始化CUDA或读取数据
python depth/train.py --check-entry
# 合成两层圆盘：前向通道、深度代理梯度、不透明度梯度与门控
PYTHONPATH=. python depth/check_cuda.py validation/depth-cuda.json
```

CUDA检查验证已定义的代理梯度，不证明它等于前向标量的有限差分。真实场景短训验证与原实验长训应分开报告。本分支的移植验证记录见 [validation.md](validation.md)。

## 6. 已完成的DTU结果

见 [15场景三组结果](results/dtu-depth.md) 以及同目录的三份CSV。全部来自已有实验的40000步原始mesh，不是整理分支重新完成的长训。

| 方法 | mean_d2s (mm) | mean_s2d (mm) | overall (mm) |
|---|---:|---:|---:|
| 标准深度失真 | 1.6196 | 1.2853 | 1.4525 |
| 相邻深度收敛 | 1.6913 | 1.4594 | 1.5753 |
| 两项组合 | 1.2918 | 1.1992 | 1.2455 |

mean_d2s表示预测到参考，mean_s2d表示参考到预测，overall为二者平均，越低越好。使用中位深度导出，voxel_size=0.004、sdf_trunc=0.016、depth_trunc=3；评分对象为未经最大连通块筛选的原始mesh。DTU参考数据仅用于离线评价。

这些历史实验不能直接当作严格单变量消融：标准失真历史入口存在启用时点早于预定值的问题；相邻配置从10001步启用；部分运行加入了异常回退；不同场景使用已记录的seed。本入口修正并显式保存启用时点，不能声称会逐值复现有旧入口差异的历史指标。

## 来源与范围

标准深度失真基于 [2DGS](https://github.com/hbb1/2d-gaussian-splatting) 和其 [surfel rasterizer](https://github.com/hbb1/diff-surfel-rasterization)。相邻项及组合是本项目实验配置；不据组合名称、单次均值或公式复杂度宣称新颖性。当前证据尚不包括统一时点、统一回退机制的完整重做消融，也不包括重复种子的稳定性结论。
