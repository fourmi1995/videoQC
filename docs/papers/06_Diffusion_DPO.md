# Diffusion-DPO：用直接偏好优化对齐扩散模型

> 论文：*Diffusion Model Alignment Using Direct Preference Optimization*
> arXiv:2311.12908v1（cs.CV，2023-11-21）· Salesforce AI（1）+ Stanford University（2）
> 作者：Bram Wallace, Meihua Dang, Rafael Rafailov, Linqi Zhou, Aaron Lou, Senthil Purushwalkam, Stefano Ermon, Caiming Xiong, Shafiq Joty, Nikhil Naik
> 文件：`DiffusionDPO_2311.12908.pdf`
> **单篇精读文档**，项目总览与其他论文笔记见 [reading_notes.md](../reading_notes.md)（第 6 篇）。
> 核对口径：公式编号按原文（正文 Eq 1–14；附录 S2 的 Eq 17–18、S3 的 Eq 19–27、S4 的 Eq 28–49）；实验数字均回到正文与附录 S1–S9 核对，仅两处因 PDF 文本提取存在行列/数值歧义，已在 §3.4、§3.6 就地标注「需复核」。

---

## 1. 背景与问题

### 1.1 两阶段范式的缺位

- 当时最强的 LLM（ChatGPT、Bard 等）采用**预训练 → 对齐**两阶段：先在 web-scale 数据上预训练，再用 SFT + RLHF（基于偏好数据）对齐人类偏好。
- 文生图扩散模型的主流做法却停留在**单阶段 web-scale 训练**，或「预训练 + 在精挑的高质量图文对上微调」（美学打分筛选、Emu 式人工筛图 + 精细重写 caption、re-captioning 等）。原文评价：这类做法比 LLM 的最终阶段对齐「much less powerful and flexible」。
- 已有偏好对齐方法各有短板（原文 Table 1，列序在提取文本中为「Open Vocab. / Equal Inference Cost / Divergence Control」，引用时建议复核原表排版）：

| 方法 | 开放词表 | 推理成本不变 | 散度 / 分布控制 |
|---|---|---|---|
| DPOK [11]（RL） | ✗ | ✓ | ✓ |
| DDPO [6]（RL） | ✗ | ✓ | ✗ |
| DOODL [51]（推理时优化） | ✓ | ✗ | ✗ |
| DRaFT [7] / AlignProp [31]（reward 反传） | ✓ | ✓ | ✗ |
| **Diffusion-DPO（本文）** | ✓ | ✓ | ✓ |

- 细读（Supp S1）：
  - **DPOK / DDPO** 是 RL 方法：DDPO 仅优化 $\mathbb{E}[r(x_0,c)]$（Eq 15，无 KL 项，靠 early stopping 代替分布控制），DPOK 才加入 KL 正则；两者的公开有效 prompt 规模分别只有 **< 10（DDPO）/ < 1000（DPOK）**，词表扩大后退化。作者用 DDPO 公开实现在 Pick-a-Pic 上扫超参**未观察到稳定提升**（§5.1、S1）。
  - **DOODL** 不学新参数，只在推理时逐图优化 latent，推理算力开销「more than an order of magnitude」。
  - **DRaFT / AlignProp** 把 reward 梯度反传过扩散生成过程：无分布约束、过训 mode collapse、只能优化**可微** reward；原文还指出 DRaFT 无法用 CLIP 提升图文对齐。
  - 数据集策展路线（LAION-Aesthetics 过滤、Emu 的「模型筛 → 众包筛 → 摄影专家写 caption」）依赖既有图像数据且难以迁移到其他反馈类型。

### 1.2 目标

在**开放词表**下直接从成对偏好数据优化扩散模型，且同时满足：**推理成本与基线相同**（不增加采样步数/不逐图优化）、**有分布/散度约束**（由 $\beta$ 控制，避免 mode collapse）、**无需显式训练 reward model**，并能同时提升视觉吸引力与图文对齐。

---

## 2. 核心方法

### 2.1 偏好数据与 Bradley–Terry 模型（Eq 3–4）

数据集为固定离线集
$$\mathcal{D}=\{(c,\;x_0^w,\;x_0^l)\},$$
其中 $c$ 是 prompt，$x_0^w, x_0^l$ 是**由参考模型 $p_{\mathrm{ref}}$ 生成**、经人工标注满足 $x_0^w \succ x_0^l \mid c$ 的图像对。

Bradley–Terry（BT）模型把人类偏好写成（Eq 3）：
$$p_{\mathrm{BT}}(x_0^w \succ x_0^l \mid c)=\sigma\big(r(c,x_0^w)-r(c,x_0^l)\big),$$
其中 $\sigma$ 为 sigmoid，$r(c,x_0)$ 为潜在（标量）reward。若用网络 $r_\phi$ 参数化，可用二分类极大似然估计（Eq 4）：
$$\mathcal{L}_{\mathrm{BT}}(\phi)=-\mathbb{E}_{c,\,x_0^w,\,x_0^l}\Big[\log\sigma\big(r_\phi(c,x_0^w)-r_\phi(c,x_0^l)\big)\Big].$$

### 2.2 从 RLHF 目标到 DPO（Eq 5–8，文本模型版前置推导）

RLHF 目标（Eq 5）：
$$\max_{p_\theta}\;\mathbb{E}_{c\sim\mathcal{D}_c,\,x_0\sim p_\theta(x_0\mid c)}\big[r(c,x_0)\big]-\beta\,D_{\mathrm{KL}}\big[p_\theta(x_0\mid c)\,\|\,p_{\mathrm{ref}}(x_0\mid c)\big],$$
$\beta$ 控制 KL 正则强度。其唯一全局最优解（Eq 6）：
$$p_\theta^*(x_0\mid c)=\frac{1}{Z(c)}\,p_{\mathrm{ref}}(x_0\mid c)\,\exp\!\big(r(c,x_0)/\beta\big),\qquad Z(c)=\sum_{x_0}p_{\mathrm{ref}}(x_0\mid c)\exp\!\big(r(c,x_0)/\beta\big).$$
反解 reward（Eq 7）：
$$r(c,x_0)=\beta\log\frac{p_\theta^*(x_0\mid c)}{p_{\mathrm{ref}}(x_0\mid c)}+\beta\log Z(c).$$
代入 Eq 4 的 BT 似然，配分项 $Z(c)$ 在成对相减时抵消，得到 DPO 损失（Eq 8）：
$$\mathcal{L}_{\mathrm{DPO}}(\theta)=-\mathbb{E}_{c,\,x_0^w,\,x_0^l}\Bigg[\log\sigma\Bigg(\beta\log\frac{p_\theta(x_0^w\mid c)}{p_{\mathrm{ref}}(x_0^w\mid c)}-\beta\log\frac{p_\theta(x_0^l\mid c)}{p_{\mathrm{ref}}(x_0^l\mid c)}\Bigg)\Bigg].$$

### 2.3 扩散模型上的重推（Eq 9–14）

**难点**：扩散模型没有显式可算的 $p_\theta(x_0\mid c)$——它需要边缘化掉所有可能的扩散路径 $(x_1,\dots,x_T)$（$T=1000$），不可解。作者用 ELBO 给出「扩散版似然」再走一遍 Eq 6–8：

1. **整链 reward**（Eq 9）：引入 latent $x_{1:T}$，定义整条链上的奖励 $R(c,x_{0:T})$，并令
   $$r(c,x_0)=\mathbb{E}_{p_\theta(x_{1:T}\mid x_0,c)}\big[R(c,x_{0:T})\big].$$
2. **联合 KL 上界 → 路径分布上的 RLHF 目标**（Eq 10）：沿用 DPM 文献的做法，把 $D_{\mathrm{KL}}[p_\theta(x_0\mid c)\,\|\,p_{\mathrm{ref}}(x_0\mid c)]$ 换成其上界**联合 KL** $D_{\mathrm{KL}}[p_\theta(x_{0:T}\mid c)\,\|\,p_{\mathrm{ref}}(x_{0:T}\mid c)]$：
   $$\max_{p_\theta}\;\mathbb{E}_{c\sim\mathcal{D}_c,\,x_{0:T}\sim p_\theta(x_{0:T}\mid c)}\big[r(c,x_0)\big]-\beta\,D_{\mathrm{KL}}\big[p_\theta(x_{0:T}\mid c)\,\|\,p_{\mathrm{ref}}(x_{0:T}\mid c)\big].$$
3. **平行于 Eq 6–8 的路径版 DPO**（Eq 11，原文推导见 Supp S2 / Eq 17）：
   $$\mathcal{L}_{\mathrm{DPO\text{-}Diffusion}}(\theta)=-\mathbb{E}_{(x_0^w,x_0^l)\sim\mathcal{D}}\log\sigma\Bigg(\beta\,\mathbb{E}_{\substack{x_{1:T}^w\sim p_\theta(x_{1:T}^w\mid x_0^w)\\ x_{1:T}^l\sim p_\theta(x_{1:T}^l\mid x_0^l)}}\Bigg[\log\frac{p_\theta(x_{0:T}^w)}{p_{\mathrm{ref}}(x_{0:T}^w)}-\log\frac{p_\theta(x_{0:T}^l)}{p_{\mathrm{ref}}(x_{0:T}^l)}\Bigg]\Bigg)$$
   （原文为简洁省略了条件 $c$）。
4. **把期望外移**（Eq 12）：从 Eq 11 出发，代入逆向过程分解 $p_\theta(x_{0:T})=p_\theta(x_T)\prod_t p_\theta(x_{t-1}\mid x_t)$，利用 **Jensen 不等式 + $-\log\sigma$ 的凸性**，从整条链的和式里抽出单个时间步 $t\sim U(0,T)$：
   $$\mathcal{L}_{\mathrm{DPO\text{-}Diffusion}}(\theta)\le-\mathbb{E}\log\sigma\Bigg(\beta T\log\frac{p_\theta(x_{t-1}^w\mid x_t^w)}{p_{\mathrm{ref}}(x_{t-1}^w\mid x_t^w)}-\beta T\log\frac{p_\theta(x_{t-1}^l\mid x_t^l)}{p_{\mathrm{ref}}(x_{t-1}^l\mid x_t^l)}\Bigg).$$
5. **用前向过程近似逆向**：从 $p_\theta(x_{t-1,t}\mid x_0)$ 采样仍不可行，于是用**前向过程** $q(x_t\mid x_0)$ 近似 $p_\theta(x_{1:T}\mid x_0)$（Supp S2 另给出用 $q(x_t\mid x_0)\,p_\theta(x_{t-1}\mid x_t)$ 近似的替代方案，独立性假设误差更小）。代数整理得到 KL 形式（Eq 13）：
   $$\mathcal{L}(\theta)=-\mathbb{E}\log\sigma\Big(-\beta T\Big[D_{\mathrm{KL}}\big(q(x_{t-1}^w\mid x_0^w,t)\,\|\,p_\theta(x_{t-1}^w\mid x_t^w)\big)-D_{\mathrm{KL}}\big(q(x_{t-1}^w\mid x_0^w,t)\,\|\,p_{\mathrm{ref}}(x_{t-1}^w\mid x_t^w)\big)$$
   $$\qquad\qquad-D_{\mathrm{KL}}\big(q(x_{t-1}^l\mid x_0^l,t)\,\|\,p_\theta(x_{t-1}^l\mid x_t^l)\big)+D_{\mathrm{KL}}\big(q(x_{t-1}^l\mid x_0^l,t)\,\|\,p_{\mathrm{ref}}(x_{t-1}^l\mid x_t^l)\big)\Big]\Big).$$
6. **代入高斯参数化（Eq 1）→ 噪声预测 MSE 之差**（Eq 14，主损失）。

### 2.4 主损失（Eq 14）与符号含义

$$\boxed{\;\mathcal{L}(\theta)=-\mathbb{E}_{\substack{(x_0^w,x_0^l)\sim\mathcal{D},\;t\sim U(0,T)\\ x_t^w\sim q(x_t^w\mid x_0^w),\;x_t^l\sim q(x_t^l\mid x_0^l)}}\log\sigma\Big(-\beta T\,\omega(\lambda_t)\Big[\big(\|\epsilon^w-\epsilon_\theta(x_t^w,t)\|_2^2-\|\epsilon^w-\epsilon_{\mathrm{ref}}(x_t^w,t)\|_2^2\big)-\big(\|\epsilon^l-\epsilon_\theta(x_t^l,t)\|_2^2-\|\epsilon^l-\epsilon_{\mathrm{ref}}(x_t^l,t)\|_2^2\big)\Big]\Big)\;}$$

其中 $x_t^{*}=\alpha_t x_0^{*}+\sigma_t\epsilon^{*}$，$\epsilon^{*}\sim\mathcal{N}(0,I)$，$\lambda_t=\alpha_t^2/\sigma_t^2$ 为信噪比，$\omega(\lambda_t)$ 为权重函数（实践中取常数），原文把常数 $T$ 并入 $\beta$。

| 符号 | 含义 |
|---|---|
| $c$ | 文本 prompt（条件） |
| $x_0^w,\,x_0^l$ | 同一 prompt 下人工标注的胜/负样本（图像或 latent；S9 伪代码写明用 latent） |
| $x_t^w,\,x_t^l$ | 按前向过程 $q$ 加噪后的时刻 $t$ 样本：$x_t=\alpha_t x_0+\sigma_t\epsilon$ |
| $\epsilon^w,\epsilon^l$ | 加噪所用高斯噪声（S9 伪代码对 $w/l$ 复用**同一份**噪声张量） |
| $\epsilon_\theta,\,\epsilon_{\mathrm{ref}}$ | 待训模型 / 冻结参考模型的噪声预测网络 |
| $\alpha_t,\sigma_t$ | 噪声调度系数（同 DPM [17] 记号），$x_t\sim q(x_t\mid x_0)=\mathcal{N}(\alpha_t x_0,\sigma_t^2 I)$ |
| $\lambda_t=\alpha_t^2/\sigma_t^2$ | 信噪比（SNR） |
| $\omega(\lambda_t)$ | 权重函数；实际取常数（$T$ 已并入 $\beta$） |
| $\beta$ | KL / 散度正则强度，同时起「margin 缩放」作用 |
| $p_\theta,\,p_{\mathrm{ref}}$ | 策略（待对齐）扩散模型 / 参考扩散模型（初始权重冻结） |
| $R(c,x_{0:T}),\,r(c,x_0)$ | 整链奖励 / 其在前向-逆向链上的期望 |
| $\mathcal{L}_{\mathrm{DM}}$（Eq 2） | 原始扩散训练损失 $\mathbb{E}\,\omega(\lambda_t)\|\epsilon-\epsilon_\theta(x_t,t)\|_2^2$ |

**直观解释（Fig 2）**：损失可通过对 $x_0^w$ **把去噪误差降得比参考模型更多**、同时对 $x_0^l$ **不要比参考模型改得更好**来下降；$\beta$ 越大损失曲面曲率越大（偏离参考分布的惩罚越重）。Fig 2 的坐标轴即两项误差差：「$x_0^w$ Error Change」与「$x_0^l$ Error Change」。

**S9 伪代码（原文附，可直接落地的最小实现）**：随机取一个 $t\in[0,1000)$ 与一份噪声，对 $x^w, x^l$ 各加噪一次，分别算当前模型与参考模型的噪声 MSE，令
`inside = -beta * ((model_w_err - ref_w_err) - (model_l_err - ref_l_err))`，`loss = -log(sigmoid(inside))`。与 Eq 14 相比只差常数权重 $\omega$ 与 $T$（均已合并进 $\beta$）。

### 2.5 两种等价/辅助推导（Supp S2–S4）

- **S2 细节**：从 Eq 5 出发（Eq 17）写成对 $p_\theta(x_{0:T}\mid c)$ 与 $p_{\mathrm{ref}}(x_{0:T}\mid c)\exp(R/\beta)/Z(c)$ 的 KL 最小化，得最优路径分布与 reward 重参数化，再代入 BT 得 Eq 11。
- **S3 off-policy 多步 RL 视角**（Eq 19–27）：把去噪写成 MDP，$s_t\triangleq(c,x_t,t)$，动力学为确定性转移，奖励仅在最后一步 $R=r(c,x_0)$（$t=0$）其余为 0（Eq 19）；沿用 Control as Variational Inference 得 $Q^*$、$V^*$、$p^*(x_{t-1}\mid x_t,c)$（Eq 21–23）与 reverse soft Bellman 关系（Eq 24），沿扩散链 telescoping 求和得 $r(c,x_0)=\sum_{t=0}^{T}\log\frac{p^*(x_{t-1}\mid x_t,c)}{p_{\mathrm{ref}}(x_{t-1}\mid x_t,c)}-V^*(x_T,c)$（Eq 27），代回 Eq 3 即得 Eq 11。**意义**：与 DDPO/DPOK 同 MDP、同目标，但是 **off-policy** 推导——不必对整条扩散链做梯度估计与 rollout，这为 Eq 13 用前向 $q$ 采样提供了依据。
- **S4 噪声感知偏好模型**（Eq 28–47）：把策略改成额外以 $(t, q_t(x_0))$ 为条件的 $p_\theta(x_0\mid c,t,q_t(x_0))$（Eq 29–31），用 DDIM 的 $p(x_0\mid x_t)=\mathcal{N}(x_0^{\mathrm{pred}},\sigma_t^2 I)$ 写出似然（Eq 35–40），化简后目标为
  $$\approx\;\mathbb{E}_{x,y^w,y^l\sim\mathcal{D};\,t;\,\epsilon\sim\mathcal{N}(0,I)}-\log\sigma\Big(-\frac{\beta}{2}\big[(SE_\theta^{(w)}-SE_{\mathrm{ref}}^{(w)})-(SE_\theta^{(l)}-SE_{\mathrm{ref}}^{(l)})\big]\Big)\quad(\text{Eq 46})$$
  其中 $SE_\psi^{(d)}=\|\epsilon_{q_t}-\psi(c,t,q_t(x_0^d))\|_2^2$（Eq 39），系数 $\frac{b_t^2}{a_t^2\sigma_t^2}=\frac{1-\alpha_t}{\alpha_t}\frac{1}{\sigma_t^2}=\frac{\sigma_{t+1}^2}{\sigma_t^2}\approx 1$（Eq 45），$b_t=\sqrt{1-\alpha_t}$、$a_t=\sqrt{\alpha_t}$ 为 DDIM 记号（Eq 34）。这是 Eq 14 的「噪声感知版」对应物。
- **$\beta$ 的作用**：由 Eq 46–47 的讨论，$-\log\sigma(\beta x)$ 的非对称性使高 $\beta$  disproportionately 惩罚「$\mathrm{SE}_\theta^{(l)}$ 低」与「$\mathrm{SE}_\theta^{(w)}$ 高」，即惩罚偏离参考策略、迫使 $\epsilon_\theta$ 在隐式区分 $y^w,y^l$ 时**少犯错**（Fig S1 画出 $\beta=0.5/1/2$ 的 $y=-\log\sigma(\beta x)$ 曲线）。

### 2.6 隐式 reward（Eq 48–49）

由 Eq 31 的噪声感知重参数化，同一条件 $c$ 下两张图的 reward 差为（Eq 48 → Eq 49）：
$$r(c,x_0^A)-r(c,x_0^B)=\beta\big[(SE_\theta^A-SE_{\mathrm{ref}}^A)-(SE_\theta^B-SE_{\mathrm{ref}}^B)\big],\qquad \forall c,t,q_t,$$
其中配分项 $\beta\log Z(c,t,q_t)$ 与 $t,q_t$ 无关、相减抵消。原文指出可对多次抽样 $(t,q_t)$ 取平均以降低估计方差；§5.5 报告时对 **10 个随机 $t\sim U\{0,1\}$** 取平均（S4.1 写「We use this method in Table S2」，提取文本中无独立 Table S2，是否指正文 Table 2 需复核）。

**要点**：隐式 reward 不需要任何额外判别头——它是「当前模型相对参考模型在去噪误差上的改善差」乘以 $\beta$，而这个量在 Eq 14 的损失里本来就要算。

### 2.7 训练配置（§5.1）

| 项 | 设置 |
|---|---|
| 底座 | SD1.5 [36]；SDXL-1.0 base [30] |
| 数据 | Pick-a-Pic v2 [21]（图像由 SDXL-beta 与 Dreamlike 生成，Dreamlike 是 SD1.5 微调版）；剔除约 **12%** 平局对后剩 **851,293 对、58,960 条唯一 prompt** |
| 优化器 | SD1.5 用 AdamW；SDXL 用 Adafactor（省显存） |
| 有效 batch | 2048 对 = 16×A100 × local batch 1 对 × 梯度累积 128 步 |
| 分辨率 | 固定正方形分辨率 |
| 学习率 | $\frac{2000}{\beta}\times 2.048\times 10^{-8}$，25% 线性 warmup（逆缩放依据：DPO 目标梯度范数正比于 $\beta$） |
| $\beta$ | 两者在 $[2000,5000]$ 均表现良好；主结果 SD1.5 取 **2000**，SDXL 取 **5000** |
| 验证 | Pick-a-Pic 验证集 **500 条唯一 prompt**，指标为生成图 **PickScore 中位数** |
| 测试 prompt | PartiPrompts **1,632** 条、HPSv2 **3,200** 条 caption |
| 人工评测 | MTurk，每对比较收集 **5** 份回答、**≥3 多数票**；三问分离：Q1 General Preference / Q2 Visual Appeal（不看 prompt）/ Q3 Prompt Alignment |

### 2.8 AI feedback 变体（§5.4）

把 Eq 14 中「人工标注的 $(x_0^w,x_0^l)$」换成**预训练评分网络对生成对排序得到的 $(y^w,y^l)$**，其余不变。使用的评分器：PickScore（prompt-aware）、HPSv2（prompt-aware 人类偏好估计）、OpenCLIP ViT-H/14（图文对齐）、Aesthetic Predictor（不看文本的视觉吸引力）。所有 AI feedback 实验在 **SD1.5、$\beta=5000$、1000 步**下跑。

---

## 3. 实验设置与关键结果

### 3.1 人工评测协议

- 对比基线：SDXL-base、以及 SDXL 完整管线（base + refiner，合计 6.6B）。
- 每张对比图展示两候选（随机种子），5 名标注者多数票决定胜者；Q1–Q3 分别统计胜率。
- 自动指标仅作辅助（Fig S7/S3、以及 PickScore 验证集上 DPO-SDXL 相对 SDXL 的 per-prompt 胜率箱线图 Fig S3）。

### 3.2 主结果：人工评测胜率（§5.2、§6、Fig 3–4）

| 对比 | PartiPrompts Q1 胜率 | HPSv2 Q1 胜率 | 其他数据 | 出处 |
|---|---|---|---|---|
| DPO-SDXL vs SDXL-base（参数量对齐） | **70.0%** | **64.7%** | Q2/Q3 与 Q1 相近；DPO-SDXL 在 HPSv2 prompt 上的生成图经 HPSv2 reward model 打分为 **28.16**（原文称 topping the leaderboard） | §5.2、Fig 3 |
| DPO-SDXL（3.5B，仅 base 架构）vs 完整 SDXL（6.6B，base+refiner） | **69%** | **64%** | 仅使用总参数的 **53%**；People 类别胜率 **67.2%**（相对 base 为 73.4%） | §6、Fig 4、Abstract |

解读：
- 对 base 的优势不仅来自画质/美学，标注显示 Q2（视觉吸引力）与 Q3（prompt 对齐）同样占优；图 3 定性对比强调 DPO 输出更偏「高对比、鲜艳、细节丰富、构图集中」，且对细粒度文本更忠实。
- 对「base + refiner」的胜率与对 base 的几乎持平（69% vs 70%），说明 refiner 改善的人脸/背景细节能力被偏好训练「内化」进了 single base 模型；即使在 refiner 最强的 People 类上仍拿到 67.2%。
- 作者提醒：**偏好并不普适**——最常见的共同偏好是 energetic/dramatic 的图像，但有人更偏安静细腻的场景。

### 3.3 图生图编辑（§5.3、Fig 5）

- 基准：TEdBench [19]，**100 对真实图像-文本**编辑样本；用 **SDEdit [25]，noise strength 0.6** 生成编辑；标注者同时看原图与两模型编辑结果，问「Which edit do you prefer given the text?」。
- 结果：**DPO-SDXL 65% / SDXL 24% / 平局 11%**。
- Fig 5 另展示从 color layout 出发、strength 0.98 的定性 SDEdit 对比（「A fantasy landscape, trending on artstation」/「High-resolution rendering of a crowded colorful sci-fi city」）。

### 3.4 隐式 reward 判别准确率（Table 2、§5.5、S4.1）

Pick-a-Pic v2 验证集上的二分类偏好判别准确率（用 Eq 48–49 的 reward 差判 $x_0^w \succ x_0^l$，对 10 个随机 $t$ 取平均）：

| 模型 / 评分器 | 准确率 |
|---|---|
| PickScore（PS） | 64.2 |
| HPS | 59.3 |
| CLIP | 57.1 |
| Aesthetics（Aes.） | 51.4 |
| **DPO-SD1.5** | **60.8** |
| **DPO-SDXL** | **72.0** |

- 表注：在 v1 上训练的 PickScore「has seen the evaluated data」——其 64.2 需谨慎解读。
- 正文结论：DPO-SDXL **超过所有既有 recognition models**；说明 Diffusion-DPO 的隐式 reward 参数化在表达力与泛化上与经典 reward modeling 相当。
- **提取歧义提示**：PDF 文本流为 `Model | PS | HPS CLIP Aes. | DPO-SD1.5 DPO-SDXL | Acc. 64.2 59.3 57.1 51.4 60.8 72.0`，上表「前 4 个是既有评分器、后 2 个是 DPO 模型」的对应关系由提取顺序 + 正文「DPO-SDXL exceeding all existing recognition models」共同推出，**引用前建议复核原表行列排版**。

### 3.5 AI feedback 与伪标注（§5.4、Fig 6）

Fig 6 是「训练用 reward（行）× 评测用 reward（列）」的自动胜率矩阵（对 SD1.5）：
- 用 **prompt-aware** 的 PickScore 或 HPS 偏好训练 → 视觉吸引力与 prompt 对齐**两者都提升**；
- 用 **Aesthetic Predictor** 偏好训练 → 美学分高，但 **CLIP 图文对齐下降**（此消彼长）；
- 用 **CLIP** 偏好训练 → 图文对齐改善——原文把「能用 CLIP 提升对齐」列为相对 DRaFT [7] 的明确进步（DRaFT 做不到）。
- **伪标注**：PickScore 反馈可理解为「给 Pick-a-Pic 打伪标签」式的数据清洗；在伪标注后的 PickScore 偏好数据上训练 SD1.5（$\beta=5000$、**2000 步**），PartiPrompts Q1 胜率从 **59.8% → 63.3%**。原文据此认为 learning from AI feedback 是扩散模型对齐可扩展的方向（此前 DRaFT 在 AI feedback 设定下不成功）。

### 3.6 SFT 消融（§5.5、S6）

- 设定：在 Pick-a-Pic 的获胜样本 $(x, y^w)$ 上做 SFT，训练步数/调度与 DPO 相同，学习率原文提取为 `1e-9`（数值异常小，**需复核 PDF §5.5**；提取文本称「observe convergence」）。
- 结果：SFT 能把 vanilla SD1.5 提升到 **55.5%** 胜率（相对 base）；但对 SDXL-1.0，**任何程度的 SFT 都会掉点**，降低学习率也一样。
- 归因：Pick-a-Pic 的生成质量高于 SD1.5（来自 SDXL-beta 与 Dreamlike），但 **SDXL-1.0 base 本身强于 Pick-a-Pic 数据**，向较弱数据 SFT 等于「往回学」。S6 把它类比为 DPO 原文的摘要任务：当底座已在同任务/同分布上训练得很好时，preferred-FT 初始化不再有收益。
- 与主结果对照：同一份数据上 DPO 对 SDXL 是**正收益**，SFT 是**负收益**——偏好对比目标（Eq 14）不需要模仿数据本身，只要求「相对参考模型把 $w$ 做对、把 $l$ 做差」，数据质量可以**低于**模型质量（另见 §3.7）。

### 3.7 训练数据质量与 in-distribution 适配（Fig 7、§5.5）

- 已知 SDXL 在 PickScore 上优于其训练数据（含 $y^w$），DPO 训练仍带来提升——即 **OOD 偏好数据**（Pick-a-Pic 里 SDXL-beta 的图 vs SDXL-1.0 base 自身输出）仍有效。
- 反过来测 **in-distribution**：只在 Pick-a-Pic 中由 **Dreamlike 自己生成**的子集上训练 Dreamlike（该子集占原数据集 **15%**；$\beta=5\mathrm{k}$、2000 步）。DPO-Dreamlike 优于基线，但**提升有限**，作者推测是子集太小。
- 与 §3.6 合起来读：决定 SFT/DPO 效果的不是「同分布与否」，而是「数据/教师是否强于或弱于底座」以及「数据规模」。数据规模不足会稀释收益。

### 3.8 推理时拒绝采样 vs 单次 DPO 生成（Supp S8、Fig S4）

- 参照 [21]：从参考模型采样 **100** 张、按 PickScore 取最高分，与单张随机采样比，人类偏好选择率 **71.4%**。
- Fig S4：在 PickScore 验证集的 **500 条唯一 prompt** 上，画「参考模型采样 $n$ 次的最高 PickScore 超过单次 DPO 生成的概率」随 $n$ 的曲线。
- 结论：要让参考模型的拒绝采样**在期望上超过单次 DPO 生成**，平均推理算力需高 **10×**（两个底座都是）；平均（含 100 次截断）/中位采样数为 **SDXL (13.7, 3)**、**SD1.5 (25.6, 7)**；且对 **7%（SDXL）/ 16%（SD1.5）** 的 prompt，即使采 100 次也不够。

### 3.9 $\beta$ 消融（Supp S5、Fig S2）

- 指标：Pick-a-Pic v2 验证集上的 median PickScore，随 $\beta$ 变化的曲线（原文仅给出曲线，未列数值，引用具体数值需复核原图）。
- 定性结论：$\beta$ 远低于展示区间时，扩散模型**退化为纯 reward 打分模型**（几乎不偏离参考分布、不产生有效适配）；$\beta$ 过大时 KL 惩罚**强烈限制任何可感知的适配**。

---

## 4. 意义与局限

### 4.1 意义

1. **首次把 DPO 系统推广到扩散模型**（Abstract、§6）：用 ELBO 定义扩散模型的「似然」，把 DPO 从序列似然推广到噪声预测 MSE 的成对差；Eq 14 只比普通 diffusion loss 多算一份冻结参考模型的预测，工程实现极轻（S9 伪代码约 10 行）。
2. **同时解除三个限制**：开放词表（不限于固定 prompt 集）、推理成本不变（不增加采样步数、不逐图优化）、以 $\beta$ 提供显式散度约束（避免 mode collapse），并且不要求 reward 可微——因此 CLIP 这类非可微/不可反传 reward 也能用于对齐。
3. **隐式 reward 与经典 reward model 同档**：Table 2 中 DPO-SDXL 以 72.0 超过所有既有评分器，且无需额外判别网络。
4. **AI feedback 可扩展**：伪标注后 59.8% → 63.3%，说明可以先用强评分器（或更强的模型）生成偏好对，再蒸馏进底座，打开规模化对齐的路径。
5. **单模型胜过管线**：DPO-SDXL（3.5B，53% 参数）在人工偏好上压过 SDXL base+refiner（6.6B），说明偏好对齐可以把 refiner 的细节修复能力「内化」进 base。

### 4.2 局限

作者自述（§5.2、§6、Ethics）：
- **偏好不普适**：共同偏好偏向 energetic/dramatic 构图，个体/小群体偏好调优留作未来工作；
- **offline 算法**：只用静态偏好集，作者预期 online 学习是下一个性能驱动；
- **数据清洗/扩规模**待研究（§5.4 的伪标注只是初步数据清洗）；
- **伦理/偏差**：web 采集数据与标注者偏差会被学习并放大；模型在补齐安全过滤前**不开源**。

分析视角的局限：
- **训练分布偏移**：偏好对全部来自 Pick-a-Pic v2（SDXL-beta 与 Dreamlike 生成），与 SDXL-1.0 base 自身输出分布存在差异；Fig 7 表明 OOD 仍有效，但 in-distribution 子集（15% 数据）提升有限，规模效应与分布效应的边界未拆清。
- **对比基线不全**：与 DPOK/DDPO 只有文字说明（公开实现未见稳定提升、有效 prompt 规模受限），没有统一协议下的数值对照；Table 1 是结构性论证而非实验对照。
- **$\beta$ 敏感但缺少定量**：S5 只给 median PickScore 曲线，无表格数值，也没有给出「$\beta$ 与 KL 距离 / 多样性（recall）」的权衡曲线。
- **编辑任务只测了一个基准**：TEdBench 100 对、单一 SDEdit strength 0.6；其他编辑设定（mask/inpainting、不同 strength）未系统评测。
- **Table 2 协议细节**：既有评分器为 zero-shot 直接判别，DPO 模型为用训练集学到隐式 reward 后在验证集判别，训练/测试信息量不同；另表注提示 PickScore 见过评测数据，需谨慎解读。
- **只覆盖文生图/图生图**：未涉及视频等时序生成（对 VideoQC 的迁移需自行论证）。

---

## 5. 对 VideoQC 的启发

> 前提：VideoQC 不训练扩散模型，训练的是**视频质量判分器/reward**（P3：GBDT + Qwen-VL LoRA）并做 Best-of-N 选择（P4）；人工初判仅 10 条、子集 60 条。因此不能照搬 Eq 14 的噪声 MSE 形式，但它的**目标结构、正则机理、评测方法与失败模式**都可直接迁移。

### 5.1 主题一：$\beta$/KL 正则——把「相对参考模型的改善差」搬到 P3 的小样本 LoRA

- **目标改成 pairwise 差**：P3 给 Qwen-VL LoRA 加一个 pairwise 打分头，对同 prompt 两候选 $(v^w,v^l)$ 用 DPO 式损失（结构对应 Eq 14 / S4 的 Eq 46）：
  $$\mathcal{L}(\theta)=-\log\sigma\Big(-\beta\big[(s_\theta(v^w)-s_{\mathrm{ref}}(v^w))-(s_\theta(v^l)-s_{\mathrm{ref}}(v^l))\big]\Big),$$
  $s_{\mathrm{ref}}$ 用冻结的初始 adapter（或零初始化 LoRA 的底座）计算；这样只要求「相对底座把 $w$ 判得比 $l$ 更对」，不需要回归绝对 1–5 分，比 60 条上直接拟合绝对分更省样本。
- **$\beta$ 网格就是正则区间**：原文 S5 的两端退化——$\beta$ 太小退化为纯打分、太大不允许适配——正对应 VideoQC 只有 ~10–30 条人工对时 LoRA 的过拟合/欠拟合权衡。建议固定数据 split（dev10 人工初判作 hold-out），扫 $\beta$ × rank，同时报告「与人工一致率的提升」和「相对底座的输出偏移/KL 代理量」，选拐点而不是选最高分。
- **GBDT 侧对应物**：P3 的 GBDT 基线可用 pairwise 排序目标（同 prompt 候选两两比较）替代/补充绝对回归；由于 T1/T2/T4/T6 指标与底座无关，可把「参考模型」理解为「纯规则/像素域基线」，隐式 reward 类比为「GBDT 相对规则基线的分差」。
- **冻结参考、低秩适配**：DPO 要求 $p_{\mathrm{ref}}$ 冻结且不改推理成本；映射到 Qwen3-VL LoRA 时保持 B 零初始化/小秩，保证 $s_\theta \approx s_{\mathrm{ref}}$ 起步，训练只做「受控偏移」。

### 5.2 主题二：隐式 reward 作第二信号——P4 的三路分歧检测

- **Eq 48–49 的本质**：reward 差不需要独立 reward model，直接由「当前模型与参考模型的误差差之差」估计，且**对多个 $t$ 平均降方差**（§5.5 用 10 个 $t$）。映射到 VideoQC：任何「相对参考的偏差差」都可作为一路隐式分，例如
  - T2.1 帧间 CLIP 相似度相对参考分布/阈值的偏差（类比 Eq 49 对多个随机 $t$ 取平均，这里可对多条相邻帧对 / 多个片段取平均以降低单帧噪声）；
  - Qwen-VL rubric 分相对底座先验的偏移（$s_\theta - s_{\mathrm{ref}}$）；
  - GBDT 相对规则基线（T1/T4/T6 直接指标）的增益。
- **落地建议（P4）**：把 GBDT 分、Qwen-VL rubric 分、隐式分三路并列，**分歧度超阈值**的候选标为「可能被 hack」并优先送人工抽检，而不是直接进 Best-of-N 的最终 Top-1；同时可把「两候选在三路信号上的一致方向」当作偏好对置信度，低置信对不进入 P2/P3 训练集。
- **选型指标借鉴 Table 2**：与其只比「分数均值/分布」，不如在 dev10 上给每个候选评分器（Qwen3-VL-4B / 8B / T2.1 CLIP / T3.1）统一报告**二选一判别准确率**（同 prompt 胜/负对能否判对）。现有 dev10 证据已具备此口径：T2.1 CLIP 对 `subject_drift` AUC=0.875（v2 多标签口径 1.0）；T3.2 标签级 F1：Qwen3-VL-8B=1.0、4B=0.909、Qwen2.5-VL-3B=0.667；T3.1 AUC=0.542（无效）。

### 5.3 主题三：多维权衡是硬约束——单维 reward 必挤压其他维（Fig 6）

- **现象**：Fig 6 中只优化 Aesthetics 会牺牲 CLIP 对齐；只优化 CLIP 虽改善对齐，但不保证其他维同步上涨。映射到 T1–T7：若 P3 的 reward 被单一维度（例如 T4 sharpness 或 Qwen-VL `artifact_level`）主导，训练后 T3/T7 等必然回退。
- **建议 1（分项 hold-out）**：P3 训练前后按分组报告分项变化——时序组（T1/T6）、主体组（T2.1/T2.2）、语义组（T3.1/T3.2）、画质组（T4/T5）、音画（T7，待做）——任一维显著回退即触发回滚/调权；不要只看 7 维加权总分。
- **建议 2（伪标注扩偏好对，类比 59.8% → 63.3%）**：当前人工只有 10 条初判（v2 复评 usable 5 / bad 5），可用已在 dev10 验证的信号（T2.1 CLIP、Qwen3-VL-8B 的 semantic rubric）对 60 条子集做**伪标注偏好对**扩到 P2；但必须满足原文的两个隐含前提：(a) 伪标注器本身要强于被评估对象（PickScore 是在人工偏好上训练的强 teacher，而 GBDT 仅 60 条拟合，存在自我强化风险）；(b) 留出**不参与伪标注的人工抽检集**，只用于验证伪标注质量——类比原文「伪标注后仍用 MTurk 人工评测 Q1」。
- **建议 3（聚合权重单独校准）**：先让每个维度独立打分并各自校准阈值，再做加权聚合；聚合权重不进入 LoRA 训练目标，只用于 BoN 排序，避免「权重+模型」耦合过拟合。
- **注意**：原文 §5.5 的 SFT 消融也提示，若底座/教师已强于标注数据，向弱标签模仿会掉点——这与「伪标注器弱于底座时要谨慎」是同一件事。

### 5.4 主题四：BoN 饱和与 SFT 风险——P4 设 N 上限，P3 先做底座体检

- **BoN 饱和（S8 / Fig S4 的换算思路）**：
  - 原文：参考模型拒绝采样要超过单次 DPO 生成，平均需 **10×** 推理算力（均值/中位：SDXL 13.7/3、SD1.5 25.6/7 次），且 **7%/16%** 的 prompt 采 100 次仍不够。
  - 映射到 P4：若只看「N 越大分数越高」会线性烧预算；建议设 N 上限（4/8/16），画「N vs 人工抽检胜率」与「N vs 候选分项方差/多样性」两条曲线；同时报告「N 次 BoN 相对单次生成」的等效换算（如中位 3 次、均值 14 次），让「投 N 还是投 reward 训练」可比较。
  - 过训/饱和前兆：分数持续上涨但候选多样性或 T1–T7 分项方差下降、人工抽检胜率持平 → 停。
- **SFT 风险（§5.5、S6）**：
  - 原文：偏好 SFT 把 SD1.5 提到 55.5%，却对更强、且优于数据的 SDXL 造成**任何程度**的掉点；DPO 对 SDXL 则是正收益。
  - 映射到 P3：在 60 条（或未来 25–30 条）上动手前，先测「底座 vs 标注数据」对齐关系。dev10 已有迹象：Qwen3-VL-8B 的 `prompt_alignment` AUC=0.84 反而低于 4B 的 1.0（8B 对 `0000037` 过严）、4B 的 `artifact_level` 10/10 饱和、8B 恢复了区分（8 条=1 / `6004924`=5）——**不是越大越可靠，也不是越对齐**。若某教师模型在人工初判上已明显强于待训练模型，优先用 pairwise/偏好目标（DPO 式）而非直接 SFT；若底座弱于数据（如 Qwen2.5-VL-3B 的 `prompt_alignment` 误杀 usable、AUC=0.500），才考虑先 SFT 打基础。
- **数据规模 vs 分布（Fig 7）**：in-distribution 的 Dreamlike 15% 子集提升有限，说明**规模不足会吃掉收益**；VideoQC 的人工对仅 10 条时不宜直接做偏好训练，应先扩到 25–30 条（README 计划）或采用 §5.3 的伪标注扩充 + 人工抽检。

### 5.5 评测协议与伦理借鉴（补充）

- **三问分离 + 多数票**：原文人工评测把 Q1 总体偏好 / Q2 视觉吸引力（不看 prompt）/ Q3 prompt 对齐分成三个问题、5 人多数票。VideoQC 的 v2 多标签 rubric（primary/secondary/candidate + 1–5 分）建议在 P2 标注表中**并列**加入 pairwise 胜负字段与上述三问——Q2 恰对应 T1/T2/T4/T6（不看 prompt 的质量），Q3 对应 T3/T5（看 prompt 的对齐），使人工评测结果与 T1–T7 分组可直接对齐；且「多数票」要求同时至少 3 人标注同一对，需要标注分派规则支持。
- **偏差会被放大**：原文 Ethics 指出 web 数据与标注者偏差会被 Diffusion-DPO 学习并传播；VideoFeedback 的人工标签同样有口径偏差（dev10 已见单标签 `failure_labels` 把坏片的次要问题算成假阳性，故有 v2 多标签口径），伪标注/偏好训练时应保留分标签与分维度记录以便追溯。

---

## 6. 参考资料

- 原文：[Diffusion Model Alignment Using Direct Preference Optimization（arXiv:2311.12908）](https://arxiv.org/abs/2311.12908) · 文件 `DiffusionDPO_2311.12908.pdf`
- 原文 HTML 版（ar5iv，用于交叉核对）：<https://ar5iv.labs.arxiv.org/html/2311.12908>
- 项目内汇总：[reading_notes.md](../reading_notes.md) 第 197–233 行（第 6 篇）· 项目 README：[README.md](../../README.md)
- 原文引用的关键前置工作（编号沿用原文参考文献）：
  - [33] Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*（arXiv:2305.18290）
  - [21] Kirstain et al., *Pick-a-Pic: An Open Dataset of User Preferences for Text-to-Image Generation*（arXiv:2305.01569）
  - [6] Black et al., *Training Diffusion Models with Reinforcement Learning*（DDPO，arXiv:2305.13301）
  - [11] Fan et al., *DPOK: Reinforcement Learning for Fine-tuning Text-to-Image Diffusion Models*（arXiv:2305.16381）
  - [51] Wallace et al., *End-to-End Diffusion Latent Optimization Improves Classifier Guidance*（DOODL，arXiv:2303.13703）
  - [31] Prabhudesai et al., *Aligning Text-to-Image Diffusion Models with Reward Backpropagation*（AlignProp，arXiv:2310.03739）
  - [52] Wu et al., *Human Preference Score v2*（HPSv2，arXiv:2306.09341）；[55] Xu et al., *ImageReward*（arXiv:2304.05977）
  - [25] Meng et al., *SDEdit*（arXiv:2108.01073）；[43] Song et al., *DDIM*（arXiv:2010.02502）
- 同目录：[01_VBench.md](01_VBench.md)（项目评测口径参考）
