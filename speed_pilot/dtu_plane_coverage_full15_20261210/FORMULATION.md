# 有限面片双向覆盖约束

## 有限面片定义

$$
\mathcal{P}_p=\left\{\mathbf{x}:\mathbf{n}_p^{\top}\mathbf{x}+d_p=0,\;\mathbf{x}\in\Omega_p\right\}
$$

由渲染深度反投影得到局部点集，经 PCA 拟合。nₚ 为单位法线，dₚ 为偏移，Ωₚ 为四个角点限定的区域。每个锚点共享一个匹配面片。

## 面片深度候选

$$
\mathbf{x}(s)=\mathbf{C}+s(\mathbf{x}-\mathbf{C}),\qquad s\in\operatorname{linspace}(0.95,1.05,17)
$$

C 为参考相机光心。候选变换保持参考图像投影位置不变，改变深度。使用 17 个候选和 7×7 个平面采样点。

## 多视角图像匹配代价

$$
E_p(s)=\operatorname{median}_{v}\left[1-\operatorname{NCC}\left(P_{\mathrm{ref}},P_v(s)\right)\right]
$$

最多选择三个邻近训练视角，以归一化互相关 NCC 比较局部图像。至少两个目标视角有效；不使用测试照片或 DTU 真值训练。

## 最优深度比例

$$
s_p^{\star}=\operatorname*{arg\,min}_{s}E_p(s)
$$

从离散候选中选取代价最小者。该步骤只产生监督目标，不通过候选搜索过程反向传播。

## 可信接受条件

$$
E_p(s_p^{\star})<0.4,\qquad E_p(1)-E_p(s_p^{\star})>0.03
$$

还要求足够纹理、有效目标视角数不少于 2，且最优候选不在搜索边界。每个有效目标视角至少有 45/49 个有效采样点，局部方差大于 10⁻⁴；否则令 s*ₚ=1。

## 修正后的面片参数

$$
\widetilde{\mathbf{n}}_p=\mathbf{n}_p,\qquad \widetilde{d}_p=s_p^{\star}d_p+(s_p^{\star}-1)\mathbf{n}_p^{\top}\mathbf{C}
$$

保持单位法线不变，更新平面偏移，角点同步变换。拟合与纠错结果停止梯度。

## 中心距离损失

$$
\mathcal{L}_{\mathrm{dist}}=\frac{1}{|\mathcal{G}|}\sum_{j\in\mathcal{G}}\operatorname{SmoothL1}_{\beta=1}\left(\frac{\widetilde{\mathbf{n}}_{p(j)}^{\top}\boldsymbol{\mu}_j+\widetilde{d}_{p(j)}}{c_j}\right)
$$

μⱼ 为圆盘中心，cⱼ 为所属 Octree 单元尺寸，p(j) 为匹配面片。𝒢 为存在有效面片关联的活跃圆盘集合。距离按单元尺寸归一化。

## 法线损失

$$
\mathcal{L}_{\mathrm{normal}}=\frac{1}{|\mathcal{G}|}\sum_{j\in\mathcal{G}}\left[1-\left(\mathbf{n}_j^{\top}\widetilde{\mathbf{n}}_{p(j)}\right)^2\right]
$$

nⱼ 为圆盘单位法线。平方内积使正反法线等价。这两项使圆盘贴合平面，但不能单独保证有限区域被充分覆盖。

## 圆盘局部归一化距离

$$
\rho_j(\mathbf{x})=\frac{[\mathbf{u}_j^{\top}(\mathbf{x}-\boldsymbol{\mu}_j)]^2}{r_{j1}^{2}}+\frac{[\mathbf{v}_j^{\top}(\mathbf{x}-\boldsymbol{\mu}_j)]^2}{r_{j2}^{2}}+\frac{[\mathbf{n}_j^{\top}(\mathbf{x}-\boldsymbol{\mu}_j)]^2}{\tau_j^{2}}
$$

在有限面片内取四个采样点 xₚq。uⱼ、vⱼ 为圆盘两个单位切向，rⱼ₁、rⱼ₂ 为半径；法向项使用固定带宽 τⱼ。

## 固定法向带宽

$$
\tau_j=\operatorname{stopgrad}(0.5c_j)
$$

法向带宽为半个 Octree 单元尺寸并停止梯度，切向半径、位置、朝向和不透明度仍参与学习。

## 圆盘集合的联合支持强度

$$
h_p(\mathbf{x})=\sum_{j\in\mathcal{G}_p}o_j\exp\left[-\frac{1}{2}\rho_j(\mathbf{x})\right]
$$

oⱼ 为解码后的正不透明度参数。𝒢ₚ 包含匹配到面片 p 的所有活跃圆盘，可来自多个锚点。先对集合求和，再评价覆盖。

## 覆盖代理

$$
H_p(\mathbf{x})=1-\exp[-h_p(\mathbf{x})]
$$

缺少圆盘支持时 Hₚ 较小。多个圆盘共同承担不同位置的覆盖需求。Hₚ 是无深度排序的占据代理，不是真实渲染 alpha。

## 采样点的负对数惩罚

$$
\ell_{pq}=-\log H_p(\mathbf{x}_{pq}),\qquad q=1,\ldots,4
$$

对有限面片内的四个采样点计算惩罚。实现使用分组 log-sum-exp 与小密度渐近式，减少指数下溢造成的梯度消失。

## 稳健覆盖损失

$$
\mathcal{L}_{\mathrm{cover}}=\frac{1}{4|\mathcal{P}_{+}|}\sum_{p\in\mathcal{P}_{+}}\sum_{q=1}^{4}8\log\left(1+\frac{\ell_{pq}}{8}\right)
$$

𝒫₊ 为存在活跃匹配圆盘的面片集合。外层对数减轻极端错误目标的影响；这是四点平均，并非完整面片面积积分。

## 强覆盖配置的总损失

$$
\mathcal{L}_t=\mathcal{L}_{\mathrm{base}}+\chi_t\left(0.01\mathcal{L}_{\mathrm{dist}}+0.001\mathcal{L}_{\mathrm{normal}}+0.01\mathcal{L}_{\mathrm{cover}}\right)
$$

保留原 RGB、尺度正则等训练目标。距离项权重 0.01，法线项 0.001，强覆盖项 0.01。弱覆盖对照的覆盖项权重为 0.001。

## 几何约束启用时点

$$
\chi_t=\mathbf{1}_{\{t\geq25005,\;t\;\operatorname{mod}\;5=0\}}
$$

从头训练 40,000 步。前 25,000 步沿用原训练流程，首次几何约束在 25,005 步启用，此后每 5 步施加一次，共 3,000 次。

覆盖代理未做深度排序，不等于渲染 alpha，不保证遮挡正确；四点监督不是面片面积积分。没有活跃匹配圆盘的面片不会直接生成新结构。
