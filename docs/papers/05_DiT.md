# DiT: Scalable Diffusion Models with Transformers 精读

> 论文：*Scalable Diffusion Models with Transformers*
> arXiv: [2212.09748](https://arxiv.org/abs/2212.09748)（v2，2023-03-02；ICCV 2023）
> 作者：William Peebles（UC Berkeley；工作完成于 Meta AI, FAIR 实习）、Saining Xie（New York University）
> PDF 文件：`DiT_2212.09748_Scalable_Diffusion_Models_with_Transformers.pdf`
> 本文为单篇精读文档，项目总览见 [`../reading_notes.md`](../reading_notes.md)

---

## 1. 背景与问题

### 1.1 领域现状：扩散模型的骨干是 U-Net

2015–2022 年间，Transformer 已统一 NLP、视觉识别等领域的骨干架构，但在**图像级生成模型**中渗透有限：autoregressive 模型与 masked generative 模型已大量使用 Transformer，而扩散模型（DDPM / score-based）几乎全部采用**卷积 U-Net**。这一默认选择源自 Ho et al. 的 DDPM，经 PixelCNN++ 继承而来：主要由 ResNet 块构成，只在低分辨率处插入少量空间自注意力。Dhariwal & Nichol 的 ADM 只消融了 U-Net 的局部细节（adaptive normalization 注入条件、通道数等），**高层 U-Net 设计基本未动**。

### 1.2 作者要回答的问题

1. **U-Net 的归纳偏置是否必要？** 论文给出否定回答："We show that the U-Net inductive bias is not crucial... can be readily replaced with standard designs such as transformers."
2. **Transformer 的 scaling 能力能否迁移到扩散模型？** 若可以，扩散模型就能继承其他领域的训练配方、可扩展性、鲁棒性与效率，并为跨领域架构统一打开空间。
3. **如何度量"模型复杂度"？** 作者批评图像生成文献惯用**参数量**衡量复杂度——参数量忽略分辨率（分辨率对性能影响很大）。本文改用理论 **Gflops**（与架构设计文献一致）作为复杂度标尺。

### 1.3 核心结论（先给答案）

- 在 Latent Diffusion（LDM）框架下用纯 Transformer 替换 U-Net，得到 **Diffusion Transformer（DiT）**；
- **Gflops 与 FID 强负相关（相关系数 −0.93）**：通过加深/加宽 transformer，或增加输入 token 数（减小 patch 尺寸）提升 Gflops，均能持续降低 FID；
- 最大模型 **DiT-XL/2（118.6 Gflops @256）** 在类别条件 ImageNet 256×256 上取得 **FID-50K 2.27**（cfg=1.50），在 512×512 上取得 **3.04**（cfg=1.50），**超越此前所有扩散模型**（256 上此前最好为 LDM-4-G 的 3.60；512 上此前最好为 ADM-G+ADM-U 的 3.85）。与 GAN 系最好的 StyleGAN-XL 相比：256 上 FID 2.27 仅比 2.30 低 0.03（sFID 4.60 反而差于 4.02）；512 上 FID 3.04 差于 2.41（sFID 5.02 差于 4.06）——**不宜概括为全面超越 GAN**。

---

## 2. 核心方法

### 2.1 基础：扩散目标与 Classifier-Free Guidance

**前向加噪**（沿用 DDPM 记号）：

$$q(x_t \mid x_0) = \mathcal{N}\!\left(x_t;\ \sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t)\,\mathbf{I}\right),\qquad x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon_t,\quad \epsilon_t \sim \mathcal{N}(0,\mathbf{I}).$$

**反向过程**：$p_\theta(x_{t-1}\mid x_t) = \mathcal{N}\!\left(\mu_\theta(x_t),\ \Sigma_\theta(x_t)\right)$，用变分下界训练，等价为

$$\mathcal{L}(\theta) = -p(x_0\mid x_1) + \sum_{t} D_{\mathrm{KL}}\!\left(q^*(x_{t-1}\mid x_t, x_0)\,\|\,p_\theta(x_{t-1}\mid x_t)\right).$$

把 $\mu_\theta$ 重参数化为噪声预测网络 $\epsilon_\theta$，即可用简单 MSE 训练：

$$\mathcal{L}_{\mathrm{simple}}(\theta) = \left\|\epsilon_\theta(x_t) - \epsilon_t\right\|_2^2.$$

但若要让反向协方差 $\Sigma_\theta$ 可学习，必须优化完整 $D_{\mathrm{KL}}$。**作者沿用 Nichol & Dhariwal 的做法**：用 $\mathcal{L}_{\mathrm{simple}}$ 训练 $\epsilon_\theta$，用完整 $\mathcal{L}$ 训练 $\Sigma_\theta$。这也解释了 DiT 的 Transformer 解码器为何同时输出**噪声**与**对角协方差**两个预测。

**Classifier-Free Guidance（CFG）**：用随机丢弃条件 $c$（替换为可学习的 null 嵌入 $\varnothing$）训练无条件分支，采样时

$$\hat\epsilon_\theta(x_t, c) = \epsilon_\theta(x_t, \varnothing) + s\cdot\left(\epsilon_\theta(x_t, c) - \epsilon_\theta(x_t, \varnothing)\right),\qquad s > 1.$$

原文指出 $s=1$ 退化为标准采样，并称 CFG "widely-known to yield significantly improved samples"，该趋势对 DiT 同样成立。附录 A 补充：DiT 实测中**仅对潜变量前 3 个通道施加引导**，效果与 4 通道引导近似——3 通道 scale 1.5 的 FID 为 2.27，近似等价于 4 通道 scale 1.375 的 FID 2.20（原因留作未来工作）。

### 2.2 Latent Diffusion + Patchify

**Latent Diffusion（两阶段）**：先学一个自编码器把图像压缩到更小的空间表示（编码器 $\mathcal{E}$），再对表示 $z=\mathcal{E}(x)$ 训练扩散模型（$\mathcal{E}$ 冻结），生成时先采样 $z$ 再解码 $x=\mathcal{D}(z)$。本文**直接使用 Stable Diffusion 的现成 VAE**：

- VAE 下采样倍率 8×：对 $256\times 256\times 3$ 的 RGB 图像，$z=\mathcal{E}(x)$ 的形状是 **$32\times 32\times 4$**；
- 在 512×512 设置下，潜变量为 **$64\times 64\times 4$**；
- 论文备注：VAE 含 encoder+decoder 共 **84M 参数**，不计入 DiT 参数量与 Flop 计数；DiT 属"混合式"流水线——**卷积 VAE + Transformer DDPM**。

**Patchify**：DiT 是"标准 ViT"的直接移植，输入是带噪潜变量 $z$（形状 $I\times I\times C$）：

1. 把空间输入按 patch 大小 $p\times p$ 切块，逐块做线性嵌入，得到 $T = (I/p)^2$ 个 $d$ 维 token；
2. 对所有 token 加上 ViT 式的**正弦-余弦位置编码**；
3. 送入 $N$ 个 DiT block；末层后丢弃（若有的）条件 token，由 linear decoder 还原。

$p$ 是设计空间的关键维度：**$p$ 减半会使 $T$ 变为 4 倍、transformer Gflops 至少变为 4 倍，但几乎不改变参数量**（$T$ 只决定输入 token 数，不决定层数/宽度）。设计空间取 $p\in\{2,4,8\}$。

### 2.3 四种条件注入机制（DiT block 设计）

扩散模型除带噪图像外还需处理条件信息（噪声时间步 $t$、类别标签 $c$ 等）。论文对标准 ViT block 做了四种小型但关键的改造（对应原文 Figure 3 右侧）：

| 机制 | 做法 | Gflops 开销 | 特点 |
|---|---|---|---|
| **In-context conditioning** | 把 $t$、$c$ 的嵌入向量作为**额外两个 token** 拼到输入序列里，与图像 token 同等处理（类似 ViT 的 cls token）；末 block 后把条件 token 移出序列 | 几乎可忽略 | 不改 ViT block，最简单 |
| **Cross-attention block** | 把 $t$、$c$ 嵌入拼成长度为 2 的独立序列，在 self-attention 后**额外加一层 multi-head cross-attention**（与 Vaswani et al. 及 LDM 的类别条件方式类似） | **最大，约 +15%** | 条件与图像 token 分离、逐 token 交互 |
| **Adaptive layer norm（adaLN）** | 把 block 内的 LayerNorm 换成自适应 LayerNorm（adaLN）；**$\gamma,\beta$ 不是直接可学参数，而是由 $t$ 与 $c$ 嵌入向量之和回归得到** | 最小，最省算力 | 唯一"对所有 token 施加同一函数"的机制 |
| **adaLN-Zero block** | 在 adaLN 基础上，额外回归维度级缩放参数 $\alpha$，作用于 block 内**每个残差连接之前**；**MLP 输出 $\alpha$ 初始化为零向量** → 整个 DiT block 初始就是恒等映射 | 可忽略 | 初始化即恒等，显著优于 vanilla adaLN |

adaLN-Zero 的细节（附录 A）：

- 时间步嵌入：256 维频率嵌入 + 两层 MLP（隐层维等于 transformer hidden size，SiLU 激活）；
- 每个 adaLN 层把"时间步嵌入 + 类别嵌入"之和送入 SiLU + 线性层，输出神经元数为 hidden size 的 **$4\times$（adaLN）或 $6\times$（adaLN-Zero）**；
- 核心 transformer 用 GELU 非线性（tanh 近似）。

### 2.4 模型规格（Table 1）与 Gflops 定义

沿用 ViT 的 S/B/L 配置并新增 XL：

| 模型 | 层数 $N$ | 隐藏维 $d$ | 头数 | Gflops ($I{=}32,\,p{=}4$) |
|---|---|---|---|---|
| DiT-S | 12 | 384 | 6 | 1.4 |
| DiT-B | 12 | 768 | 12 | 5.6 |
| DiT-L | 24 | 1024 | 16 | 19.7 |
| DiT-XL | 28 | 1152 | 16 | 29.1 |

- 覆盖范围：论文正文称四档配置"from **0.3 to 118.6 Gflops**"；Table 4 中实际扫的是 **DiT-S/8 的 0.36 Gflops** 到 **DiT-XL/2 的 118.64 Gflops**（256×256）；512×512 的 DiT-XL/2 为 **524.6 Gflops**（$p=2$，$64\times 64\times 4$ 潜变量共 **1024 个 token**）。
- 参数量（Table 4，不含 VAE）：S 33M / B 130–131M / L 458–459M / XL 675–676M。
- 命名：`DiT-XL/2` = XLarge 配置 + patch size $p=2$。

### 2.5 Transformer 解码器（输出头）

末个 DiT block 之后，需要把图像 token 序列还原为两个与原始空间输入同形的输出：**噪声预测**与**对角协方差预测**。做法是标准线性解码器：

1. 做最后一次 layer norm（用 adaLN 时该 norm 也是自适应的）；
2. 每个 token 线性解码为 $p\times p\times 2C$ 张量（$C$ 是 DiT 空间输入的通道数；因子 2 对应噪声与协方差两路输出）；
3. 按原始空间布局重排，得到 $\epsilon_\theta$ 与 $\Sigma_\theta$。

设计空间的三个维度：**patch size、transformer block 结构、模型规模**。

### 2.6 训练配置与实现细节

| 项 | 设置 |
|---|---|
| 数据/分辨率 | ImageNet 类别条件，256×256 与 512×512 |
| 初始化 | 最终线性层零初始化；其余沿用 ViT 标准初始化 |
| 优化器 | AdamW；**恒定学习率 $1\times10^{-4}$**、**无 weight decay**、batch size 256 |
| 数据增强 | **仅水平翻转** |
| 稳定性技巧 | **未使用学习率 warmup、未使用正则化**；所有配置训练稳定，未见 loss spike |
| EMA | 衰减 **0.9999**，所有报告结果均用 EMA 权重 |
| 超参迁移 | 训练超参几乎全部照搬 ADM，**未调 lr、decay/warmup、Adam $\beta_1/\beta_2$、weight decay**，所有模型尺寸与 patch 尺寸共用同一套超参 |
| 扩散设置 | 沿用 ADM：$t_{\max}=1000$，线性 $\beta$ 从 $1\times10^{-4}$ 到 $2\times10^{-2}$；沿用 ADM 的 $\Sigma_\theta$ 参数化及时间步/标签嵌入方式 |
| 实现与算力 | JAX + TPU v3 pods；DiT-XL/2 在 **TPU v3-256 pod、global batch 256** 下约 **5.7 iterations/second** |
| 评测口径 | FID-50K，**250 步 DDPM 采样**；导出样本后用 ADM 的 TensorFlow 评测套件；除注明外**不使用 CFG**；次要指标 IS / sFID / Precision / Recall |
| 训练步数 | 缩放分析 12 个模型均 400K 步；DiT-XL/2@256 续训到 **7M 步**（2352K 步时 FID 10.67）；DiT-XL/2@512 训 **3M 步**（1301K 步时 FID 13.78） |

---

## 3. 实验设置与关键结果

### 3.1 条件注入机制对比（Table 4 / Figure 5）

控制为同一 DiT-XL/2@256、400K 步、无 CFG：

| Block 设计 | Flops (G) | Params (M) | FID-50K ↓ |
|---|---|---|---|
| in-context | 119.37 | 449 | **35.24** |
| cross-attention | 137.62 | 598 | 26.14 |
| adaLN | 118.56 | 600 | 25.21 |
| **adaLN-Zero** | 118.64 | 675 | **19.47** |

解读：

- **adaLN-Zero 以最低算力取得最好 FID**：比 cross-attention（137.62 Gflops，最贵）低 6.67；FID 不到 in-context 的一半（原文 "nearly half that of the in-context model"，19.47 vs 35.24 ≈ 0.55×）；
- adaLN-Zero vs adaLN（同为 ~118.6 Gflops）：19.47 vs 25.21 → **恒等初始化本身带来大幅收益**（对应正文 "Initialization is also important"）；
- 结论：**条件注入机制直接影响模型质量上限**，此后全文统一用 adaLN-Zero。

### 3.2 缩放：12 个模型的 Gflops–FID 关系（Table 4 / Figure 6 / Figure 8）

12 个模型 = 配置 {S, B, L, XL} × patch size {8, 4, 2}，均 400K 步、256×256、adaLN-Zero、无 CFG（值取自 Table 4）：

| 模型 | Flops (G) | Params (M) | FID-50K ↓ |
|---|---|---|---|
| DiT-S/8 | 0.36 | 33 | 153.60 |
| DiT-S/4 | 1.41 | 33 | 100.41 |
| DiT-S/2 | 6.06 | 33 | 68.40 |
| DiT-B/8 | 1.42 | 131 | 122.74 |
| DiT-B/4 | 5.56 | 130 | 68.38 |
| DiT-B/2 | 23.01 | 130 | 43.47 |
| DiT-L/8 | 5.01 | 459 | 118.87 |
| DiT-L/4 | 19.70 | 458 | 45.64 |
| DiT-L/2 | 80.71 | 458 | 23.33 |
| DiT-XL/8 | 7.39 | 676 | 106.41 |
| DiT-XL/4 | 29.05 | 675 | 43.01 |
| DiT-XL/2 | 118.64 | 675 | 19.47 |

解读：

1. **固定 patch 尺寸、加大模型**（Figure 6 上排）：四个配置上 FID 在所有训练阶段都随深度/宽度提升；
2. **固定模型、减小 patch**（Figure 6 下排）：仅增加 token 数、**参数量基本不变（甚至略降）**，FID 仍显著改善；
3. **同 Gflops 则同 FID**：DiT-S/2（6.06 Gflops → 68.40）与 DiT-B/4（5.56 Gflops → 68.38）几乎重合；
4. Figure 8 的 12 点相关性：**Correlation = −0.93**（Gflops 对数轴 vs FID-50K）；附录 Figure 12 显示该趋势对 IS / sFID / Precision / Recall 同样成立；
5. **总训练算力视角**（Figure 9）：训练算力估计为 $\text{Gflops} \times \text{batch} \times \text{steps} \times 3$（因子 3 近似前向 1 + 反向 2）；小模型即便训更久，最终相对大模型仍**算力不高效**；同为 XL，**XL/2 在约 $10^{10}$ Gflops 之后反超 XL/4**——说明相同总 Gflops 下 token 更多（patch 更小）的配置更优；
6. 视觉质量定性与上述一致（Figure 7：同起点噪声与类别标签采样，12 个模型视觉保真度随规模提升）。

### 3.3 ImageNet 256×256 SOTA（Table 2）

评测用 **ft-EMA VAE 解码器**（Table 2/3 口径）。原文 Table 2 节选：

| 模型 | FID↓ | sFID↓ | IS↑ | Precision↑ | Recall↑ |
|---|---|---|---|---|---|
| BigGAN-deep | 6.95 | 7.36 | 171.4 | 0.87 | 0.28 |
| StyleGAN-XL | 2.30 | 4.02 | 265.12 | 0.78 | 0.53 |
| ADM | 10.94 | 6.02 | 100.98 | 0.69 | 0.63 |
| ADM-U | 7.49 | 5.13 | 127.49 | 0.72 | 0.63 |
| ADM-G | 4.59 | 5.25 | 186.70 | 0.82 | 0.52 |
| ADM-G, ADM-U | 3.94 | 6.14 | 215.84 | 0.83 | 0.53 |
| CDM | 4.88 | — | 158.71 | — | — |
| LDM-8 | 15.51 | — | 79.03 | 0.65 | 0.63 |
| LDM-4 | 10.56 | — | 103.49 | 0.71 | 0.62 |
| LDM-4-G (cfg=1.25) | 3.95 | — | 178.22 | 0.81 | 0.55 |
| LDM-4-G (cfg=1.50) | 3.60 | — | 247.67 | 0.87 | 0.48 |
| DiT-XL/2 | **9.62** | 6.85 | 121.50 | 0.67 | 0.67 |
| DiT-XL/2-G (cfg=1.25) | 3.22 | 5.28 | 201.77 | 0.76 | 0.62 |
| **DiT-XL/2-G (cfg=1.50)** | **2.27** | 4.60 | 278.24 | 0.83 | 0.57 |

解读：

- **无 CFG**：DiT-XL/2 FID 9.62（Recall 0.67，为表内最高，但 FID 不低——无引导的扩散样本偏"分散"）；
- **有 CFG**：cfg=1.50 将 FID 从 9.62 骤降到 **2.27**，IS 达 278.24；把此前最好扩散模型 LDM-4-G 的 3.60 降到 2.27；
- **跨家族比较需注意**：StyleGAN-XL 的 FID 2.30 仅比 2.27 高 0.03，但 sFID 4.02 优于 DiT 的 4.60；正文称 2.27 为 "state-of-the-art FID"，并称"achieves the lowest FID of all prior generative models, including the previous state-of-the-art StyleGAN-XL"（按 Table 2 字面成立，但优势极小）；**不能解读为大幅领先 GAN**；
- **算力效率**（Figure 2 右）：DiT-XL/2 **118.6 Gflops** vs LDM-4 **103.6 Gflops**（量级相当），但远低于像素空间 ADM **1120 Gflops**、ADM-U **742 Gflops**（Table 6 复核值）；
- **训练步数**：仅训 2.35M 步（与 ADM 训练量级相似）时 XL/2 的 FID 为 **2.55**，仍优于此前所有扩散模型（原文 §5.1 未明示该数字所用 cfg 值，按语境应带引导——**需复核原文 §5.1 段**）；Table 2 的 9.62 对应 7M 步、无 CFG；Table 4 称两个分辨率的 XL/2 都**从未观察到 FID 饱和**。

### 3.4 ImageNet 512×512 SOTA（Table 3）

DiT-XL/2@512 沿用 256 模型相同超参训练 3M 步；$p=2$ 下处理 1024 个 token，**524.6 Gflops**。

| 模型 | FID↓ | sFID↓ | IS↑ | Precision↑ | Recall↑ |
|---|---|---|---|---|---|
| BigGAN-deep | 8.43 | 8.13 | 177.90 | 0.88 | 0.29 |
| StyleGAN-XL | 2.41 | 4.06 | 267.75 | 0.77 | 0.52 |
| ADM | 23.24 | 10.19 | 58.06 | 0.73 | 0.60 |
| ADM-U | 9.96 | 5.62 | 121.78 | 0.75 | 0.64 |
| ADM-G | 7.72 | 6.57 | 172.71 | 0.87 | 0.42 |
| ADM-G, ADM-U | 3.85 | 5.86 | 221.72 | 0.84 | 0.53 |
| DiT-XL/2 | **12.03** | 7.12 | 105.25 | 0.75 | 0.64 |
| DiT-XL/2-G (cfg=1.25) | 4.64 | 5.77 | 174.77 | 0.81 | 0.57 |
| **DiT-XL/2-G (cfg=1.50)** | **3.04** | 5.02 | 240.82 | 0.84 | 0.54 |

解读：

- cfg=1.50 下 FID **3.04**，优于此前扩散模型最好 ADM-G+ADM-U 的 3.85；
- 与 GAN 对比：**512 上 StyleGAN-XL 的 FID 2.41 / sFID 4.06 均优于 DiT-XL/2-G 的 3.04 / 5.02**；原文此处措辞严格限定为"outperforms all prior **diffusion models** at this resolution"。作者在 256×256 段末尾另有"achieves the lowest FID of all prior generative models, including the previous state-of-the-art StyleGAN-XL"的表述，但按 Table 2，256 上 DiT 2.27 仅比 StyleGAN-XL 2.30 低 0.03，且 sFID（4.60 vs 4.02）落后——引用时宜按表值分分辨率陈述；
- **算力效率**：同分辨率 ADM **1983 Gflops**、ADM-U **2813 Gflops**，XL/2 仅 **524.6 Gflops**；
- Table 3 备注：Precision/Recall 沿用 ADM 的口径（512 分辨率用 1000 张真实样本计算）。

### 3.5 解码器消融（Table 5）

固定 DiT-XL/2-G (cfg=1.5)@256，只替换 VAE decoder（encoder 相同，故解码器可直接换、无需重训扩散模型）：

| Decoder | FID↓ | sFID↓ | IS↑ | Precision↑ | Recall↑ |
|---|---|---|---|---|---|
| original（LDM 原版） | 2.46 | 5.18 | 271.56 | 0.82 | 0.57 |
| ft-MSE | 2.30 | 4.73 | 276.09 | 0.83 | 0.57 |
| **ft-EMA** | **2.27** | 4.60 | 278.24 | 0.83 | 0.57 |

解读：

- 三个预训练 VAE 解码器结果相近（FID 2.27–2.46），**即便用原版 LDM decoder，XL/2 仍优于此前扩散模型**（2.46 < 3.60）；
- 口径注解：**§5 缩放分析用 ft-MSE 解码器**，**Table 2/3 最终指标用 ft-EMA 解码器**，Table 4/Figure 12 用 ft-MSE；跨表比数字须注意解码器差异。Table 4 中 DiT-XL/2@256 的 9.62（7M 步、无 CFG、ft-MSE）与 Table 2 的 9.62 数值一致，可互相印证。

### 3.6 模型算力 vs 采样算力（Figure 10 / §5.2）

扩散模型的一个独特点是**推理时可追加算力**（增加采样步数）。问题：小模型能否靠更多采样步数反超？

- 对 12 个 400K 步模型，用 $\{16, 32, 64, 128, 256, 1000\}$ 步采样，计算 FID-10K 与每图采样 Gflops；
- 典型对照：**DiT-L/2 用 1000 步 → 每图 80.7 Tflops，FID-10K 25.9**；**DiT-XL/2 用 128 步 → 每图 15.2 Tflops（约 5× 更少），FID-10K 23.7**；
- 结论："Scaling-up sampling compute cannot compensate for a lack of model compute." 小模型即使花掉比大模型更多的测试时算力，也补不回模型容量差距。

### 3.7 基线 U-Net 的 Gflops（Table 6）

| 模型 | 分辨率 | Base Flops (G) | Upsampler Flops (G) | Total Flops (G) |
|---|---|---|---|---|
| ADM | 128×128 | 307 | — | 307 |
| ADM | 256×256 | 1120 | — | 1120 |
| ADM | 512×512 | 1983 | — | 1983 |
| ADM-U | 256×256 | 110 | 632 | 742 |
| ADM-U | 512×512 | 307 | 2506 | 2813 |
| LDM-4 | 256×256 | 104 | — | 104 |
| LDM-8 | 256×256 | 57 | — | 57 |

注：只计 DDPM 部分的 Flops。**与正文对照**：正文 Figure 2 段称 LDM-4 为 103.6 Gflops，Table 6 为 104 Gflops（四舍五入差异，引用时取一个口径并注明）。

---

## 4. 意义与局限

### 4.1 意义

1. **架构去神秘化**：直接证明扩散模型不需要 U-Net 的归纳偏置，标准 Transformer 可以一比一替换（"diffusion models are well-poised to benefit from the recent trend of architecture unification"）。这是后续 DiT 系扩散/视频生成模型（如 SD3、Flux、Sora 等，属后续发展、非本文内容）的架构起点。
2. **复杂度标尺的纠偏**：用**理论 Gflops** 而非参数量衡量扩散模型复杂度，并给出经验证据——固定参数、仅增 token（减小 patch）即可显著降 FID，且同 Gflops 的不同配置 FID 几乎重合（S/2 6.06→68.40 vs B/4 5.56→68.38）。这是"**算力（含输入 token 数）而不是参数量决定质量**"的干净证据。
3. **可预测的 scaling 律**：12 个模型 Gflops–FID 相关 −0.93；训练 loss 动态也与语言模型的 scaling 趋势一致（附录 Figure 13：增设 Gflops 使 loss 下降更快、饱和更低）。loss 与多项指标（IS/sFID/Precision/Recall）同步改善（Figure 12）。
4. **工程极简**：无需 warmup、无需正则、仅水平翻转、恒定 lr、超参全部沿用 ADM，训练稳定无 loss spike——证明 Transformer 用于扩散时**对优化技巧不敏感**。
5. **条件注入的实证排序**：adaLN-Zero > adaLN > cross-attention > in-context；且把"残差块初始化为恒等映射"的经验从 ResNet 迁移到扩散 Transformer，收益明显（19.47 vs 25.21）。
6. **测试时算力 ≠ 模型算力**：Figure 10 用 5× 算力差距的对照说明推理端堆步数救不了容量不足，这既是对"diffusion 可无限加步数"的纠偏，也提示缩放应优先投资模型侧。

### 4.2 局限（原文未设独立 limitations 章节，以下按原文证据归纳，标注为推断的会说明）

- **仅 ImageNet 类别条件生成**：全部实验是 class-conditional 256/512，**文生图（text-to-image）实验在本文中未给出**；结论称"DiT could be explored as a drop-in backbone for text-to-image models like DALL·E 2 and Stable Diffusion"属未来工作。
- **依赖冻结 VAE**：质量受解码器影响（Table 5 显示 original/ft-MSE/ft-EMA 各有差异）；论文未端到端训练 VAE，潜空间上限未被检验。
- **CFG 的保真度–多样性权衡**：cfg 1.25→1.50 在 256 上 FID 3.22→2.27，但 Recall 0.62→0.57（512：0.57→0.54）；原文附录 B 也明确"larger scales increase visual fidelity and decrease sample diversity"。这是论文默认接受的操作点取舍，未系统分析最优 cfg。
- **CFG 只作用于 4 通道中的前 3 通道**：现象留给未来工作（附录 A）。
- **超参未调**：lr、warmup、Adam β、weight decay 全部沿用 ADM，"no tuning"既是稳健性证据，也意味着**DiT 尚未被调到最优**，报出的 FID 可能是保守下界。
- **与 GAN 的差距并非全面消除**：256 上 FID 仅领先 StyleGAN-XL 0.03 且 sFID 落后；512 上 StyleGAN-XL 两项指标仍优。原文"state-of-the-art"的强表述应结合具体指标与分辨率理解。
- **算力门槛**：最终数字依赖长训练（256 上 XL/2 训 7M 步得无 CFG FID 9.62，512 上训 3M 步）；XL/2 在 TPU v3-256 pod 上约 5.7 iter/s，普通研究者难以复现完整训练；缩放分析用 400K 步短训，此时 FID 仍在快速下降段，绝对值不代表最终水平。
- **复杂度指标的局限**：Gflops 是理论前向算力，不含内存带宽、注意力 $O(T^2)$ 的实际墙钟开销；QK 交互随 token 数的增长在长视频 / 高分辨率下会更突出（此句为笔者推断，非原文）。
- **评估指标单一化**：主结论围绕 FID，FID 对实现细节敏感（原文自己引用 Parmar et al. 说明了这一点，并统一用 ADM TF 套件来规避）；缺乏人类偏好评估。

---

## 5. 对 VideoQC 的启发

> 说明：本节把 `reading_notes.md` 第 5 节（DiT）末尾的 4 条启发扩写为可落地建议，并与项目现状（T1–T7 指标、P0–P4 阶段、dev10 结论）对齐。**DiT 本身是图像生成论文，以下映射均属迁移类比，不是论文的直接结论**；凡涉及 VideoQC 自身数字，均取自仓库 README / reading_notes，与 DiT 原文无关。

### 5.1 启发 1（对应 P3）：容量轴用"有效算力"而非"模型大小"做标尺

- **原文依据**：参数量是复杂度的坏代理（忽略分辨率）；DiT 固定参数、仅增 token 就大幅降 FID；同 Gflops 跨配置 FID 接近（−0.93）。
- **映射建议**：
  - P3 的 GBDT 基线不要只记录"模型大小"标签，应记录**有效容量代理**：`n_estimators / max_depth / num_leaves / min_child_weight / 特征数 / 训练样本数 × 特征数`，并估一个轻量算力指标（树数 × 平均深度 × 特征数，或直接记录 fit+predict 时间）；
  - 在 60 条子集（或扩标后的 100–200 条）上画 **"有效容量 vs 与人工初判一致性（AUC / Spearman）"** 曲线：若曲线已进入饱和段，再加 GBDT 容量无益，应转向 Qwen-VL LoRA 引入新信息（语义/时序联合表征）；若远未饱和，先补数据与特征再谈换模型；
  - **与 README 现状对齐**：dev10 已有 T2.1 CLIP 帧间相似度 subject_drift AUC=0.875（v2 多标签口径 AUC=1.0）、T3.2 Qwen3-VL-8B semantic_mismatch 标签级 F1=1.0——说明"当前特征下容量未饱和"的证据已存在，P3 应把这些可用的分项纳入 GBDT 特征，而不是只做模型规模对比。
  - 类比注意：GBDT 的"有效容量"并不像 Gflops 那样可精确度量，建议同时报告"容量–效果"和"容量–耗时"两条曲线，避免把一次性的调参收益误判为 scaling 规律。

### 5.2 启发 2（对应 P4）：推理端加算力救不了弱 reward

- **原文依据**：DiT-L/2 用 1000 步（80.7 Tflops/图）FID-10K 25.9，不敌 DiT-XL/2 128 步（15.2 Tflops/图，5× 更少）的 23.7。
- **映射建议**：
  - P4 Best-of-N 中把"N 从 4 加到 16/64"类比为"加采样步数"：**若 reward 自身有偏（如 T3.1 CLIP-I 对动作级语义缺失无效、Qwen2.5-VL-3B 4-bit 的 AUC=0.50），N 再大也只是把偏置放大**。正确顺序是先把 reward 的判别力（P2/P3）做上去，再谈 N；
  - 设 **N 上限**：先在 dev10（或扩标集）上测 $N\in\{1,2,4,8,16\}$ 的"人工抽检胜率（或与更大 VLM 判定的胜率）vs $N$"饱和曲线，N 超过拐点即停；记录每候选的推理成本（VLM 调用次数 × token 数），与 DiT 用"每图 Gflops"度量采样算力同构；
  - 预注册"**N 翻倍但胜率提升 < 阈值则回退**"的实验判据（阈值待 dev10 上确定，标注为需人工确认）。

### 5.3 启发 3（对应 P3 / T1–T7）：条件注入方式决定上限，别只"塞 prompt"

- **原文依据**：同一 XL/2、同一算力下，adaLN-Zero 19.47 远优于 in-context 35.24、adaLN 25.21、cross-attention 26.14；adaLN-Zero 通过**零初始化的残差缩放 $\alpha$ 使 block 初始为恒等映射**，小改造大收益。
- **映射建议**：
  - P3 的 Qwen-VL LoRA 不要只把 T1–T7 作为自然语言 prompt 拼进去（类比 in-context，最弱）；应设计**结构化条件注入**：分维度打分头（T1 时序 / T2 主体 / T3 语义 / T4 画质 / T5 OCR / T6 运动 / T7 音画 各一个 head 或 head 组）、或 FiLM 式 ($\gamma,\beta$) 缩放偏移、或**零初始化残差**（LoRA 的 B 矩阵零初始化、新增残差分支零初始化），确保初始为预训练原模型、小数据训练不破坏先验；
  - 对**缺失维度**（T5 OCR 未实现、T2.2 在无参考图时 not_applicable）：可类比 in-context 的 null embedding，在条件向量中显式引入"未知 / 缺失"掩码与可学习 null 值，避免把未测维度编码成 0 混入判断；
  - 实测顺序建议：先固定小规模 LoRA 跑 **"仅 prompt vs +分维度头 vs +FiLM vs +零初始化残差"** 消融（按 dev10 同样 12 帧 / 3 采样 / 证据式口径），以哪条在 subject_drift / semantic_mismatch 两类上 AUC 更稳为准——这与 DiT 的条件机制消融实验设计同构；
  - 与 README 事实对齐："主体一致性不是换更大 VLM 就能解决"（Qwen3-VL-4B AUC 0.625 → 8B 反而 0.500），提示注入方式与观测粒度（并排帧/人脸裁剪/局部变形也扣分）可能比模型尺寸更关键。

### 5.4 启发 4（对应 P4 / reward hacking）：标量引导的保真度–多样性权衡是过优化前兆

- **原文依据**：cfg 1.25→1.50 在 256 上 FID 3.22→2.27（变好），而 Recall 0.62→0.57（变差）；512 上 0.57→0.54；附录 B 明确"更大 scale 提升视觉保真度、降低样本多样性"。
- **映射建议**：
  - P4 不应把 7 维（T1–T7）加权总分当唯一标量反复放大/做 selection：**单一标量单调上升时，分项分布可能同时在变窄/塌缩**——对应 DiT 里 FID 变好但 Recall 变差；
  - 监控面板建议固定为：各维度分项均值/方差、候选间成对相似度（像素/CLIP 特征）分布、跨 seed 的多样性、**选出样本的多样性下降幅度**；当"总分↑ 但多样性↓"同时出现，即触发 reward hacking 检查；
  - 工程落地：weighted_total 的权重改动需**预注册**，且报告"权重 × 分项 AUC / 分项方差"敏感性，不靠事后挑权重追高 N 的抽检胜率。
  - 与 reading_notes 原第 4 条一致，此处仅补上分项方差/成对相似度这两条可量化监控。

### 5.5 启发 5（对应 P1 / P2）：用"缩放曲线 + 相关性系数"报告指标有效性，而非单点 AUC

- **原文依据**：DiT 用 12 个模型的 Gflops–FID 散点得相关系数 **−0.93**，并用多个指标（IS/sFID/Precision/Recall）交叉验证 scaling 结论一致（Figure 12）；同 Gflops 的不同配置 FID 几乎重合，是"真规律"而非单点巧合的证据。
- **映射建议**：
  - P1 报告（`run_p1_report.py` / dev10 报告）在单一 AUC 之外，增加"**指标值 vs 人工 rubric 分布**"的 Spearman 相关与散点（n=10 仅作方向、可考虑 bootstrap 置信区间），避免只报一个漂亮的 AUC；
  - 对 T1 像素指标、T2.1 CLIP、T3.2 Qwen3-VL-8B 的分数，按 README 已有的"与数据集原始标签分层"方式复算相关；n=10 结论要标注置信区间极宽，扩到 100–200 条后再定阈值（README 已写"60 条仍不足以定阈值"）；
  - 类似 DiT 用**两两对照**（同 Gflops 对 vs 跨 Gflops 对）验证规律，dev10 可用"同标签组内 vs 跨组"的分数分离度（Cohen's d 或 rank-biserial）作为 AUC 的补充——仍是小样本方向性证据。

### 5.6 启发 6（对应 T1 / T6 / T7）：视频数据应补"token 数（时序长度）"这一维容量轴

- **原文依据**：固定参数量、减小 patch size 使 $T$ 变为 4 倍、Gflops 至少 4 倍，FID 显著改善（DiT-S: 153.60→100.41→68.40）；XL/2 在 512 上 token 从 256 增至 1024，总 Gflops 524.6。
- **迁移建议**（推断，非原文）：
  - VideoQC 的抽帧数（当前 16 帧/条、VLM 12 帧）可类比为"$T$（token 数）"——同一模型下增加帧数（时间 token）是否提升 T1/T2/T6 的判别力，值得像 patch size 消融那样做系统扫描：帧数 $F\in\{8,12,16,24\}$ × 指标/模型，画"$F$ vs dev10 AUC"曲线，确定性价比拐点；
  - 对 T6 运动与 T7 音画，帧率/音频采样率相当于"有效 token 密度"；低帧率采样会丢动作幅度信息（类比 patch 过大丢细节），应记录抽帧与光流对数量（README：16 帧、光流 240p/最多 8 对）作为算力/信息量参数；
  - 类比边界：视频的 token 数增长收益未必单调（静态片增加帧数只增计算量），需按动态度分层检验。

### 5.7 启发 7（对应 P2 数据生成）：降质候选生成器的"设计空间"要有量化的效果-成本账

- **原文依据**：DiT 设计空间由 patch size、block 结构、模型规模三轴组成，每个改动都用"Gflops + FID"两本账记录，最终才得出"算力才是关键"的结论；且强调 FID 对实现细节敏感，统一评测套件（ADM TF suite）以确保可比。
- **映射建议**：
  - P2 降质候选生成器（`videoqc/data/`）的每个降质算子（冻结/闪烁/模糊/水印/主体漂移/语音缺失……）应对齐一张三列表：**退化维度（T1–T7 哪个） × 严重度档位 × 生成成本（CPU 秒/条）**；
  - 评测口径统一：固定抽帧数、分辨率、光流配置与 seed，同一 manifest/阈值版本内比较，避免"实现细节"（如 README 里 `frozen_ratio` 阈值 0.10→0.50 的教训）改变结论；
  - P3 训练前用这张账选取"覆盖 T1–T7 各维度且成本可承担"的候选集，并像 DiT 用 null embedding 处理无条件分支那样，为**缺失标签/次要问题**保留 unknown / secondary 类别（README v2 多标签口径已有 primary/secondary/candidate，正好对应）。

---

## 6. 参考资料

- [DiT 论文（arXiv:2212.09748）](https://arxiv.org/abs/2212.09748)
- [DiT 官方代码仓库（facebookresearch/DiT）](https://github.com/facebookresearch/DiT)
- 论文内引用（按原文出现的编号，仅列本文依赖的关键工作）：
  - [9] Dhariwal & Nichol, *Diffusion Models Beat GANs on Image Synthesis*（ADM；超参、Gflops 对照、评测套件来源）
  - [10] Dosovitskiy et al., *An Image is Worth 16x16 Words*（ViT；DiT block 与 S/B/L 配置来源）
  - [19] Ho et al., *Denoising Diffusion Probabilistic Models*（DDPM）
  - [21] Ho & Salimans, *Classifier-Free Diffusion Guidance*（CFG）
  - [30] Kingma & Welling, *Auto-Encoding Variational Bayes*（VAE）
  - [36] Nichol & Dhariwal, *Improved Denoising Diffusion Probabilistic Models*（$\Sigma_\theta$ 训练与 $\mathcal{L}_{\mathrm{simple}}$ 用法）
  - [40] Perez et al., *FiLM: Visual Reasoning with a General Conditioning Layer*（adaLN 思想来源）
  - [48] Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models*（LDM；Stable Diffusion VAE 与 LDM-4/LDM-8 对照）
  - [60] Vaswani et al., *Attention Is All You Need*（Transformer / cross-attention）
- 项目内相关：`../reading_notes.md`（第 5 篇 DiT 汇总笔记，第 162–193 行）、`../metric_definitions.md`、`../annotation_guide.md`、`../../README.md`

