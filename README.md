# CurvAlloc-GS：画质优先融合版

本分支是新版 CurvAlloc-GS 的 Playroom 配置：**CLCA 跨层特征融合＋支持范围修正**。与同场景、同 Urban 光栅化后端的 CurvAlloc 对照相比，四次均值为 **30.9167 dB / 63.633 MB PLY**，PSNR 提高 0.1357 dB，PLY 减少 12.25%。LPIPS 从 0.279777 增至 0.281753，因此这里的“画质优先”特指以 PSNR 为主的选择。

## 和原始 CurvAlloc-GS 的区别

原始 CurvAlloc 以 Octree 的多层 anchor 为基础，按视距选择 LOD，用共享 MLP 从各 anchor 的特征解码高斯属性，再以曲率和多视角光度误差分配槽位、以局部几何约束中心位置。本分支沿用这套表征、曲率估计与几何分配。新增功能集中在两个位置：

| 环节 | 原始 CurvAlloc-GS | 本分支 |
|---|---|---|
| 可见性预筛选 | 由 anchor 自身的包围范围判断是否可能入画 | 估计实际解码后的中心和尺度可能覆盖的屏幕范围，保留可能入画的 anchor |
| 特征解码 | 用各 anchor 自己的特征解码颜色、透明度、尺度和旋转 | 在解码前加上由相邻 LOD 特征产生的残差；原有解码 MLP 不变 |
| 增殖、剪枝与损失 | Octree 的 anchor 增殖／剪枝和 CurvAlloc 几何调节 | 保留原有规则。此配置不启用 CAP、DNGC、平坦尺度监督或粗层替换 |
| 部署文件 | anchor PLY、解码 MLP 与几何缓存 | 额外保存约 25 KB 的 `context_mlp.pt`；没有新增每个 anchor 的 PLY 字段 |

### CLCA：来自 HiCo-GS

来源：[HiCo-GS: Hierarchical Context Aggregation and Geometric Consistency for Octree Gaussian Splatting](https://arxiv.org/abs/2608.14136)，[对应上游代码](https://github.com/WZ-CS/HiCo-GS/tree/a9f30393e977e14a5d9ceda13cea0687ce862271)。CurvAlloc 的实现见 [utils/hico_clca.py](utils/hico_clca.py)。

1. 对当前可见 anchor，按 LOD 分组，计算每层的特征均值。
2. 对一个 anchor，将粗一层、本层、细一层的三个均值拼接。没有相邻可见层时，用本层均值补齐。
3. 通过一个 96→32→32 的 MLP 得到残差，加回 anchor 原特征，再交给透明度、协方差和颜色解码器。训练与推理都执行这一步。

本实现沿用上游公开代码的**层均值上下文**，同一可见层共享上下文修正，而不是逐 anchor 查找空间父子节点。这里移植的是 CLCA，不是 HiCo-GS 完整训练流水线。

### 支持范围修正：CurvAlloc 适配

高斯中心可由 offset 移出 anchor 所在位置，解码后的高斯也有屏幕覆盖面积。因此 anchor 自身在视野边缘之外时，它生成的高斯仍可能入画。支持范围修正根据 offset、几何位移和解码尺度上界，估计保守屏幕范围，再做预筛选；通过的 anchor 进入 CLCA 和后续解码。它不改变 LOD 层级、协方差公式或模型损失，但会改变当前可见 anchor 集合及其层均值。实现见 [utils/shape_allocation.py](utils/shape_allocation.py)。

本批基线与本分支均使用 [Urban-GS 光栅化后端](submodules/gsplat-urbangs/UPSTREAM.txt)，便于同后端对照；本分支不启用 Urban-GS 的 CAP 剪枝。

## Playroom 实验结果

40,000 步，`lambda_dssim=0.20`，四次独立 `seed=0`，29 个测试视角。实际训练源码提交为 `d66898484b6de86e0c4922a872150de36c36e1a7`（历史配置 E0_CS）；同期对照 E0_N 的历史提交为 `295cdec91e0ab135747f9de80bf1db6588637570`。结果不是直接运行 GitHub 原始主分支得到的。发布分支保留已测功能源码，仅整理交付文件和说明。

| 运行 | PSNR↑ | SSIM↑ | LPIPS↓ | Anchor | PLY (MB)↓ |
|---|---:|---:|---:|---:|---:|
| 1 | 30.991337 | 0.897750 | 0.280946 | 198,559 | 62.746891 |
| 2 | 30.955803 | 0.898014 | 0.281369 | 201,637 | 63.719539 |
| 3 | 30.834270 | 0.897365 | 0.282885 | 202,495 | 63.990667 |
| 4 | 30.885458 | 0.896794 | 0.281811 | 202,766 | 64.076303 |
| **本分支均值** | **30.916717** | **0.897481** | 0.281753 | 201,364.25 | **63.633350** |
| 同期基线均值 | 30.781036 | 0.897277 | 0.279777 | 229,464.50 | 72.513029 |

PLY 仅计 `point_cloud.ply`；计入精简推理几何缓存和各 MLP 后，四次平均完整模型为 **90.702 MB**，同期对照为 **103.322 MB**，均使用十进制 MB。CLCA 本身不负责删 anchor，表中的体积变化来自整套配置训练后的 anchor 数。只验证了 Playroom，不能把差值当作跨场景收益。

## 复现

历史环境：Linux、Python 3.10、PyTorch 2.10.0+cu128、CUDA 12.8、RTX 5090。先创建环境并编译本仓库内原生、KNN 及 Urban 扩展。构建脚本的 `--cap` 只表示**安装 Urban 扩展**，不等于启用训练剪枝。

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
OUT="output/playroom_clca_support/r$RUN"
CUDA_VISIBLE_DEVICES="$GPU" python train.py --eval -s "$SCENE" -m "$OUT" \
  --gpu -1 --port "$((6009 + RUN))" --iterations 40000 \
  -r -1 --ratio 1 --appearance_dim 0 --fork 2 --base_layer 12 \
  --visible_threshold 0.9 --dist2level round --update_ratio 0.2 \
  --progressive --levels -1 --init_level -1 --dist_ratio 0.999 \
  --extra_ratio 0.25 --extra_up 0.01 --lambda_dssim 0.20 \
  --geometry_adaptive --geometry_warmup 1000 --geometry_interval 500 \
  --geometry_views 4 --geometry_max_anchors 16384 --geometry_chunk 256 \
  --raster_backend urban --clca --geometry_support_safe
CUDA_VISIBLE_DEVICES="$GPU" python scripts/export_deployment.py --model_path "$OUT" --iteration 40000
```

`train.py --eval` 训练后会自动用测试视角渲染并评估，指标在 `results.json` 和 `per_view.json`。导出审计与精简文件在 `deployment/`。各次方法、参数、代码版本和最终指标应同步记录。代码遵循 [原仓库许可](LICENSE.md)，并保留 [HiCo-GS 许可](utils/HICO_LICENSE.md)和 [Urban-GS 许可](submodules/gsplat-urbangs/URBAN_LICENSE.md)。
