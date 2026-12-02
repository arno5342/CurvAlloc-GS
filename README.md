# CurvAlloc-GS：CAP 质量保护融合版

本分支是新版 CurvAlloc-GS 的 Playroom 配置：**CAP＋质量保护＋最后 5,000 步精调＋支持范围修正**。相对同 Urban 后端的 CurvAlloc 对照，四次均值是 **30.7093 dB / 21.868 MB PLY**。PLY 减少 69.84%，PSNR 降低 0.0718 dB，LPIPS 从 0.279777 增至 0.291741。这组是带保护的压缩方案，并非另外一组加入 CLCA 的 18.499 MB 方案。

## 和原始 CurvAlloc-GS 的区别

原始 CurvAlloc 已用局部曲率和多视角光度误差决定 anchor 内的 Gaussian 槽位预算，但暂不启用的槽位仍保存在模型中。这个版本额外学习 **anchor 是否值得保留**，在训练过程中实际删除低贡献 anchor。原有的 Octree 层级、解码 MLP 和 CurvAlloc 几何分配仍保留。

| 环节 | 原始 CurvAlloc-GS | 本分支 |
|---|---|---|
| 表征 | 固定槽位的 Octree anchor＋共享 MLP | 沿用相同结构，由 CAP 学习每个 anchor 的开关 |
| 剪枝 | 原有 anchor 透明度与观测筛选 | 加入贡献感知的保留代价、CAP 剪枝和近零贡献剪枝 |
| 局部细节保护 | 几何约束用于槽位分配和中心位置 | 同时以可靠几何、边缘、光度误差和梯度观测识别需要暂缓删除的 anchor |
| 可见性 | 先按 anchor 范围预筛选 | 估计 offset、几何位移和解码尺度可能形成的屏幕范围，保留可能入画的候选 |
| 后段训练 | 按原协议继续优化 | 35k 后冻结 anchor 集合，最后 5k 优化剩余参数，不再运行 CAP 随机开关或剪枝 |

## 论文来源与本地适配

### CAP：来自 Urban-GS

来源：[Urban-GS: A Unified 3D Gaussian Splatting Framework for Compact and High-Fidelity Aerial-to-Street Reconstruction](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_Urban-GS_A_Unified_3D_Gaussian_Splatting_Framework_for_Compact_and_CVPR_2026_paper.pdf)，[对应上游代码](https://github.com/wangm-buaa/Urban-GS/tree/19a51d7875e22653043472ab5adf36c1910f1bf5)。这里引入的是 **Contribution-based Anchor Pruning** 及其掩码、贡献统计所需的 Urban 光栅化后端，未引入 Urban-GS 的航拍／街景联合增殖或全局到局部优化。依赖及本地 CUDA 缓冲区修正见 [UPSTREAM.txt](submodules/gsplat-urbangs/UPSTREAM.txt)。

CAP 用可学习的二值开关管理每个 anchor 的槽位。训练过程中，开关使用 Gumbel-Softmax 采样；渲染贡献由像素上的不透明度乘透射率并按像素统计归一化。模型结合重建误差与贡献相关的保留代价优化开关，再通过重复关停采样、刷新后的贡献等筛选删除候选。实际删除 anchor 时，同步移除它的各个 offset、特征和对应的训练状态。这样减少的是**存储的记录**，不是只少画几个槽位。

### 质量保护、5k 精调与支持范围修正：CurvAlloc 适配

- **质量保护**：对有足够有效观测的 anchor，结合可靠曲率／边缘、多视角光度误差和已有的非零位置梯度观测，识别仍有重建价值的复杂区域。满足条件的节点暂时强制保留、免去压缩罚项；对有非零贡献的受保护 anchor 拦截删除。保护随条件变化，不是永久白名单。
- **最后 5k 精调**：`--cap_stop 35000`。进入最后 5,000 步后停止 CAP 统计、压缩罚项、随机关闭和剪枝，保留当前 anchor 集合，继续优化其 offset、尺度、特征及解码 MLP。
- **支持范围修正**：在解码前根据 offset、可能的几何位移及尺度界估计屏幕范围，避免漏掉 anchor 自身在画外、生成的高斯仍能入画的候选。该修正不会直接删点。

主要代码位置：[训练与阶段切换](train.py)、[保留开关与剪枝](scene/gaussian_model.py)、[支持范围修正](utils/shape_allocation.py)。本配置不启用 CLCA、DNGC 或平坦尺度监督。

## Playroom 实验结果

40,000 步，`lambda_dssim=0.20`，四次独立 `seed=0`，29 个测试视角。实际训练源码提交为 `d66898484b6de86e0c4922a872150de36c36e1a7`（历史配置 E0_PS）；同期对照 E0_N 的历史提交为 `295cdec91e0ab135747f9de80bf1db6588637570`。对照也使用 Urban 后端。发布分支保留已测功能源码，仅整理交付文件和说明。

| 运行 | PSNR↑ | SSIM↑ | LPIPS↓ | Anchor | PLY (MB)↓ |
|---|---:|---:|---:|---:|---:|
| 1 | 30.730232 | 0.896947 | 0.292553 | 69,049 | 21.821730 |
| 2 | 30.670382 | 0.896449 | 0.292369 | 68,225 | 21.561346 |
| 3 | 30.659334 | 0.896532 | 0.290400 | 70,534 | 22.290990 |
| 4 | 30.777164 | 0.896977 | 0.291641 | 68,975 | 21.798346 |
| **本分支均值** | 30.709278 | 0.896726 | 0.291741 | 69,195.75 | **21.868103** |
| 同期基线均值 | 30.781036 | 0.897277 | 0.279777 | 229,464.50 | 72.513029 |

PLY 仅计 `point_cloud.ply`。计入精简推理几何缓存和各 MLP 后，四次平均完整模型为 **31.201 MB**，同期对照为 **103.322 MB**，均为十进制 MB。上述是整套配置相对同期基线的变化，不把差值全归因于保护或精调；尚未验证跨场景收益。

## 复现

历史环境：Linux、Python 3.10、PyTorch 2.10.0+cu128、CUDA 12.8、RTX 5090。

```bash
conda env create -f environment.yml -n curvalloc-fusion
conda activate curvalloc-fusion
PYTHON_BIN="$(command -v python)" bash scripts/build_extensions.sh --cap
```

将 `SCENE` 换为 Playroom 路径（包含 `images/` 与 `sparse/`）。每次运行用不同输出目录和端口；不传其他种子。

```bash
SCENE=/path/to/Playroom
RUN=1
GPU=0
OUT="output/playroom_cap_quality_support/r$RUN"
CUDA_VISIBLE_DEVICES="$GPU" python train.py --eval -s "$SCENE" -m "$OUT" \
  --gpu -1 --port "$((6009 + RUN))" --iterations 40000 \
  -r -1 --ratio 1 --appearance_dim 0 --fork 2 --base_layer 12 \
  --visible_threshold 0.9 --dist2level round --update_ratio 0.2 \
  --progressive --levels -1 --init_level -1 --dist_ratio 0.999 \
  --extra_ratio 0.25 --extra_up 0.01 --lambda_dssim 0.20 \
  --geometry_adaptive --geometry_warmup 1000 --geometry_interval 500 \
  --geometry_views 4 --geometry_max_anchors 16384 --geometry_chunk 256 \
  --raster_backend urban --cap --cap_quality --cap_stop 35000 --geometry_support_safe
CUDA_VISIBLE_DEVICES="$GPU" python scripts/export_deployment.py --model_path "$OUT" --iteration 40000
```

`train.py --eval` 训练后会自动用测试视角渲染并评估，指标在 `results.json` 和 `per_view.json`；保护与精调分别记录于 `cap_quality_audit.json`、`cap_refinement.json`。导出审计与精简文件在 `deployment/`。各次方法、参数、代码版本和最终指标应同步记录。代码遵循 [原仓库许可](LICENSE.md)，并保留 [Urban-GS 许可](submodules/gsplat-urbangs/URBAN_LICENSE.md)。
