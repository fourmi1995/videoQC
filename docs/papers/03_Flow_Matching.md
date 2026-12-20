# Flow Matching for Generative Modeling

> 论文全名：*Flow Matching for Generative Modeling*
> 作者 / 机构：Yaron Lipman、Ricky T. Q. Chen、Heli Ben-Hamu、Maximilian Nickel、Matt Le（Meta AI (FAIR)；Weizmann Institute of Science）
> arXiv：2210.02747v2 [cs.LG]（v2 日期 2023-02-08；初版 2022-10；提取文本页眉为 Preprint，未标注会议）
> PDF 文件名：`FlowMatching_2210.02747.pdf`
> 本篇为**单篇精读文档**，项目总览见 [reading_notes.md](../reading_notes.md)；对应汇总笔记为其 §3（第 94–125 行）。
> 核对口径：下文数字、式号（equation）、定理编号（Theorem 1/2/3）、图表号均按提取文本逐项核对；凡提取文本未给出或表述有歧义处，均标注「需复核原文」。

---

## 1. 背景与问题

### 1.1 领域现状

- 深度生成模型的目标是估计未知数据分布并从中采样。近年图像生成（Ramesh et al., 2022；Rombach et al., 2022）的进展，主要得益于**扩散模型**（Ho et al., 2020；Song et al., 2020b）可扩展且相对稳定的训练。
- 但扩散模型被限制在**简单扩散过程**上，导致可用的采样概率路径空间狭窄（原文 §1），后果是：① 训练时间很长；② 采样时需要专门的高效方法，如 DDIM（Song et al., 2020a）、指数积分器（Zhang & Chen, 2022）。

### 1.2 CNF 的潜力与训练瓶颈

- 本文采用一般且**确定性**的连续归一化流框架（Continuous Normalizing Flows, CNFs；Chen et al., 2018）。CNF 能建模任意概率路径，且已涵盖扩散过程所建模的概率路径（Song et al., 2021）。
- 但除扩散（可用 denoising score matching（Vincent, 2011）高效训练）之外，此前没有可扩展的 CNF 训练算法（原文 §1）：
  - 最大似然训练（如 Grathwohl et al., 2018, FFJORD）需要昂贵的数值 ODE 模拟（前向 + 反向传播）；
  - 已有的 simulation-free 方法要么涉及**难解积分**（Rozen et al., 2021, Moser Flow），要么梯度**有偏**（Ben-Hamu et al., 2022）。

### 1.3 本文要解决的问题与贡献

作者提出 **Flow Matching（FM）**：一种**simulation-free**（训练时不做 ODE 模拟）、**梯度无偏**、可扩展到极高维的 CNF 训练目标，并且摆脱「必须从扩散过程出发」的思路、**直接对概率路径**操作。贡献可归纳为：

1. **FM 目标**（式 5）：直接回归生成目标概率路径 $p_t$ 的向量场 $u_t$；但边缘 $p_t$、$u_t$ 未知，直接优化不可行。
2. **条件构造 + CFM**（§3.1–3.2）：把未知边缘场拆成逐样本定义的条件场，证明条件场按特定权重聚合即得边缘场（Theorem 1），且条件目标 CFM 与 FM 只差与 $\theta$ 无关的常数、梯度相同（Theorem 2）。
3. **一般高斯条件路径族**（§4）：给出任意 $\mu_t(x_1),\sigma_t(x_1)$ 下的条件向量场闭式（Theorem 3）；VE / VP 扩散路径是其特例（Example I），且官方实验中以 FM 训练扩散路径比得分匹配**更稳健、更稳定**。
4. **OT 条件路径**（Example II）：取均值、标准差随时间线性变化，条件场对应 Wasserstein-2 最优传输（OT）位移插值——轨迹是**直线、恒速**；训练更快、采样更快、生成质量更好。
5. **实证**：在 CIFAR-10 与 ImageNet 32/64/128 上（同架构、无条件生成）对比 DDPM / Score Matching / ScoreFlow，并在 64→256 图像超分上验证条件生成。

作者同时指出并发工作：rectified flow（Liu et al., 2022）与 stochastic interpolants（Albergo & Vanden-Eijnden, 2022）得到了相似的无模拟条件训练目标；Neklyudov et al. (2023) 在假设 $u_t$ 为梯度场时导出了隐式目标（原文 §5 末段）。

---

## 2. 核心方法

### 2.1 预备知识：CNF、流与连续性方程

- 数据空间 $\mathbb{R}^d$，数据点 $x\in\mathbb{R}^d$。两个核心对象：
  - 概率密度路径 $p:[0,1]\times\mathbb{R}^d\to\mathbb{R}_{>0}$，对任意 $t$ 满足 $\int p_t(x)\,dx=1$；
  - 时变向量场 $v:[0,1]\times\mathbb{R}^d\to\mathbb{R}^d$。
- 向量场 $v_t$ 通过 ODE 定义时变微分同胚映射，即**流（flow）** $\varphi:[0,1]\times\mathbb{R}^d\to\mathbb{R}^d$：
  $$\frac{d}{dt}\varphi_t(x) = v_t(\varphi_t(x)) \tag{1}$$
  $$\varphi_0(x) = x \tag{2}$$
- Chen et al. (2018)：用神经网络 $v_t(x;\theta)$（$\theta\in\mathbb{R}^p$）建模向量场，即得 **CNF**。CNF 把简单先验密度 $p_0$（如纯噪声）经推前（push-forward）变换为复杂密度 $p_1$：
  $$p_t = [\varphi_t]_* p_0 \tag{3}$$
  $$[\varphi_t]_* p_0(x) = p_0\!\left(\varphi_t^{-1}(x)\right)\det\!\left[\frac{\partial \varphi_t^{-1}}{\partial x}(x)\right] \tag{4}$$
- 若 $v_t$ 的流 $\varphi_t$ 满足式 (3)，则称 $v_t$ **生成**概率密度路径 $p_t$。检验方式之一是**连续性方程**（连续形式，Appendix B，式 26；Villani, 2009），它是 $v_t$ 生成 $p_t$ 的充要条件，也是本文全部证明的关键部件：
  $$\frac{d}{dt}p_t(x) + \mathrm{div}\!\left(p_t(x)\,v_t(x)\right) = 0, \qquad \mathrm{div}=\sum_{i=1}^{d}\frac{\partial}{\partial x_i} \tag{26}$$
- 记号：下标表示时间参数（$p_t(x)$、$v_t$）；$f'=\frac{d}{dt}f$ 表示对时间的导数。

### 2.2 Flow Matching 目标

设 $x_1\sim q(x_1)$ 为未知数据分布，只能采样、拿不到密度；设 $p_t$ 为满足 $p_0=p$（简单分布，如标准正态 $\mathcal{N}(x\mid 0,I)$）、$p_1\approx q$ 的概率路径。**Flow Matching（FM）目标**为：

$$\mathcal{L}_{\mathrm{FM}}(\theta) = \mathbb{E}_{t\sim U[0,1],\; x\sim p_t(x)}\left\|v_t(x) - u_t(x)\right\|^2 \tag{5}$$

其中 $u_t(x)$ 是生成 $p_t(x)$ 的目标向量场，$\theta$ 为 CNF 向量场 $v_t(x;\theta)$ 的可学习参数。含义很直白：用网络 $v_t$ 回归 $u_t$；损失为零时学到的 CNF 即生成 $p_t$。

**为什么不能直接用**：① 满足 $p_1\approx q$ 的路径有无穷多种，缺少先验；② 一般拿不到生成 $p_t$ 的闭式 $u_t$；③ 即使知道 $u_t$，边缘 $p_t$ 的积分也难解，无法对式 (5) 做无偏估计（§3）。

### 2.3 由条件路径与条件场构造 $p_t,u_t$（Theorem 1）

对每个数据样本 $x_1$ 定义**条件概率路径** $p_t(x\mid x_1)$：$t=0$ 时 $p_0(x\mid x_1)=p(x)$（与 $x_1$ 无关的简单先验），$t=1$ 时设计为集中在 $x_1$ 附近的分布，例如 $p_1(x\mid x_1)=\mathcal{N}(x\mid x_1,\sigma^2 I)$（$\sigma>0$ 足够小）。对 $q(x_1)$ 边缘化得到**边缘概率路径**：

$$p_t(x) = \int p_t(x\mid x_1)\,q(x_1)\,dx_1 \tag{6}$$
$$p_1(x)=\int p_1(x\mid x_1)\,q(x_1)\,dx_1 \approx q(x) \tag{7}$$

再以如下方式「边缘化」条件向量场 $u_t(\cdot\mid x_1)$（它生成 $p_t(\cdot\mid x_1)$），定义**边缘向量场**（假设 $\forall t,x$ 有 $p_t(x)>0$）：

$$u_t(x) = \int u_t(x\mid x_1)\,\frac{p_t(x\mid x_1)\,q(x_1)}{p_t(x)}\,dx_1 \tag{8}$$

> 读法（笔者注）：权重 $\frac{p_t(x\mid x_1)q(x_1)}{p_t(x)}$ 恰是给定 $x_t=x$ 时 $x_1$ 的后验密度，故边缘场可理解为「条件场按后验加权平均」。

**关键观察 1（Theorem 1）**：给定生成条件路径 $p_t(x\mid x_1)$ 的向量场 $u_t(x\mid x_1)$，对**任意**分布 $q(x_1)$，由式 (8) 定义的边缘向量场 $u_t$ 生成式 (6) 的边缘概率路径 $p_t$，即 $u_t$ 与 $p_t$ 满足连续性方程（式 26）。

- 证明要点（Appendix A）：对式 (6) 求时间导数并交换积分与微分（Leibniz 法则要求被积函数满足正则性），用 $u_t(\cdot\mid x_1)$ 生成 $p_t(\cdot\mid x_1)$ 的连续性方程，再代回式 (8) 即得：
  $$\frac{d}{dt}p_t(x) = \int \left(\frac{d}{dt}p_t(x\mid x_1)\right) q(x_1)\,dx_1 = -\mathrm{div}\!\left(\int u_t(x\mid x_1)\,p_t(x\mid x_1)\,q(x_1)\,dx_1\right) = -\mathrm{div}\!\left(u_t(x)\,p_t(x)\right)$$
- 该结论也可由 Peluchetti (2021) 的「Diffusion Mixture Representation Theorem」推得（原文 §3.1 末）。
- 意义：把**未知且难解**的边缘场拆成了只依赖单个样本、极易定义的**条件场**——代价是式 (6)(8) 的积分仍不可算。

### 2.4 Conditional Flow Matching（Theorem 2）

由于式 (6)(8) 的积分难解，无法直接对式 (5) 做无偏估计。作者改为优化 **Conditional Flow Matching（CFM）** 目标：

$$\mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{t\sim U[0,1],\; x_1\sim q(x_1),\; x\sim p_t(x\mid x_1)}\left\|v_t(x) - u_t(x\mid x_1)\right\|^2 \tag{9}$$

注意采样分布从 $x\sim p_t(x)$ 换成了 $x\sim p_t(x\mid x_1)$。只要能从 $p_t(x\mid x_1)$ 采样并算出 $u_t(x\mid x_1)$（二者都是逐样本闭式，见 §2.5），就能对式 (9) 做无偏的小批量估计。

**关键观察 2（Theorem 2）**：假设 $\forall x\in\mathbb{R}^d,\ t\in[0,1]$ 有 $p_t(x)>0$，则（相差一个与 $\theta$ 无关的常数）$\mathcal{L}_{\mathrm{CFM}}$ 与 $\mathcal{L}_{\mathrm{FM}}$ 相等，因此

$$\nabla_\theta \mathcal{L}_{\mathrm{FM}}(\theta) = \nabla_\theta \mathcal{L}_{\mathrm{CFM}}(\theta)$$

- 证明要点（Appendix A）：先用 2-范数双线性展开 $\|v_t-u_t\|^2=\|v_t\|^2-2\langle v_t,u_t\rangle+\|u_t\|^2$；因 $u_t$ 与 $\theta$ 无关，只需比对含 $\theta$ 的两项。由式 (6) 与 Fubini 换序得 $\mathbb{E}_{p_t}\|v_t\|^2=\mathbb{E}_{q(x_1),p_t(x\mid x_1)}\|v_t\|^2$；由式 (8) 得 $\mathbb{E}_{p_t}\langle v_t,u_t\rangle=\mathbb{E}_{q(x_1),p_t(x\mid x_1)}\langle v_t,u_t(\cdot\mid x_1)\rangle$；余下不含 $\theta$ 的项归入常数。
- 证明所需假设：$q(x)$ 与 $p_t(x\mid x_1)$ 在 $\|x\|\to\infty$ 时以足够快速度衰减到零；$u_t,v_t,\nabla_\theta v_t$ 有界（以保证积分存在与换序）。
- 意义：**训练时完全不需要知道边缘路径 $p_t$ 或边缘场 $u_t$**，只需设计条件路径与条件场；这在思路上与 denoising score matching（Vincent, 2011；Song et al., 2020b 将其用于扩散模型）遥相呼应，但 CFM 是**直接匹配向量场**、并推广到任意高斯条件路径。

### 2.5 高斯条件路径与条件场闭式（Theorem 3）

考虑**一般高斯条件概率路径**族：

$$p_t(x\mid x_1) = \mathcal{N}\!\left(x \mid \mu_t(x_1),\, \sigma_t(x_1)^2 I\right) \tag{10}$$

其中 $\mu:[0,1]\times\mathbb{R}^d\to\mathbb{R}^d$ 为时变均值，$\sigma:[0,1]\times\mathbb{R}\to\mathbb{R}_{>0}$ 为时变标量标准差。边界条件：

- $t=0$：$\mu_0(x_1)=0,\ \sigma_0(x_1)=1$，使所有条件路径在 $t=0$ 汇合于同一标准高斯 $p(x)=\mathcal{N}(x\mid 0,I)$；
- $t=1$：$\mu_1(x_1)=x_1,\ \sigma_1(x_1)=\sigma_{\min}$（取足够小），使 $p_1(x\mid x_1)$ 是集中在 $x_1$ 附近的高斯。

生成同一路径的向量场有无穷多个（可在连续性方程中加无散度分量等），但绝大多数对应保持分布不变的分量（如旋转对称分布下的旋转分量），徒增计算。作者选**最简单**的仿射流（条件于 $x_1$）：

$$\psi_t(x) = \sigma_t(x_1)\,x + \mu_t(x_1) \tag{11}$$

即把标准高斯仿射变换为均值 $\mu_t$、标准差 $\sigma_t$ 的正态分布；按式 (4)，$\psi_t$ 把噪声分布推前到 $p_t(x\mid x_1)$：

$$[\psi_t]_* p(x) = p_t(x\mid x_1) \tag{12}$$
$$\frac{d}{dt}\psi_t(x) = u_t(\psi_t(x)\mid x_1) \tag{13}$$

用 $x_0$ 重参数化 $x=\psi_t(x_0)$（其中 $x_0\sim p(x_0)=\mathcal{N}(0,I)$），代回 CFM 损失得：

$$\mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{t,\,q(x_1),\,p(x_0)}\left\|v_t(\psi_t(x_0)) - \frac{d}{dt}\psi_t(x_0)\right\|^2 \tag{14}$$

**Theorem 3**：设 $p_t(x\mid x_1)$ 为式 (10) 的高斯路径、$\psi_t$ 为其对应流映射（式 11），则定义 $\psi_t$ 的**唯一**向量场为

$$u_t(x\mid x_1) = \frac{\sigma'_t(x_1)}{\sigma_t(x_1)}\left(x - \mu_t(x_1)\right) + \mu'_t(x_1) \tag{15}$$

从而 $u_t(x\mid x_1)$ 生成高斯路径 $p_t(x\mid x_1)$。

- 证明要点（Appendix A）：记 $w_t(x)=u_t(x\mid x_1)$。由式 (1) 有 $\psi'_t(\psi_t^{-1}(y))=w_t(y)$（式 25）。$\psi_t$ 可逆（$\sigma_t(x_1)>0$），其逆为 $\psi_t^{-1}(y)=\frac{y-\mu_t(x_1)}{\sigma_t(x_1)}$，且 $\psi'_t(x)=\sigma'_t(x_1)x+\mu'_t(x_1)$；代入即得式 (15)。
- 训练目标式 (14) 的特点：**simulation-free**——只需一次网络前向 $v_t(\psi_t(x_0;\cdot))$ 与已知的解析时间导数 $\frac{d}{dt}\psi_t(x_0)=\sigma'_t(x_1)x_0+\mu'_t(x_1)$，无需解 ODE、无需反传通过求解器。
- 注：$\sigma_{\min}$ 的具体数值在提取文本的正文与 Appendix E 中均未单列（需复核原文附录/代码）。

### 2.6 Example I：扩散路径作为特例（VE / VP）

扩散模型（Sohl-Dickstein et al., 2015；Ho et al., 2020；Song et al., 2020b）在本文记号下（$t=0$ 为噪声、$t=1$ 为数据，即反向 noise→data 路径）对应特定的 $\mu_t,\sigma_t$：

**Variance Exploding（VE）路径**（式 16）：$p_t(x)= \mathcal{N}(x\mid x_1,\sigma^2_{1-t}I)$，其中 $\sigma_t$ 递增、$\sigma_0=0$、$\sigma_1\gg 1$，即 $\mu_t(x_1)=x_1$、$\sigma_t(x_1)=\sigma_{1-t}$。代入式 (15)：

$$u_t(x\mid x_1) = -\frac{\sigma'_{1-t}}{\sigma_{1-t}}\left(x - x_1\right) \tag{17}$$

**Variance Preserving（VP）路径**（式 18）：

$$p_t(x\mid x_1) = \mathcal{N}\!\left(x \mid \alpha_{1-t}x_1,\ (1-\alpha^2_{1-t})I\right),\quad \alpha_t = e^{-\frac{1}{2}T(t)},\quad T(t)=\int_0^t \beta(s)\,ds \tag{18}$$

其中 $\beta$ 为噪声尺度函数；即 $\mu_t(x_1)=\alpha_{1-t}x_1$、$\sigma_t(x_1)=\sqrt{1-\alpha^2_{1-t}}$。代入式 (15)：

$$u_t(x\mid x_1) = \frac{\alpha'_{1-t}}{1-\alpha^2_{1-t}}\left(\alpha_{1-t}x - x_1\right) = -\frac{T'(1-t)}{2}\left[\frac{e^{-T(1-t)}x - e^{-\frac{1}{2}T(1-t)}x_1}{1-e^{-T(1-t)}}\right] \tag{19}$$

要点：

- 这两种条件场与确定性 probability flow ODE（Song et al., 2020b 式 13）在**条件扩散过程**限制下重合（Appendix D：先用 Lemma 1 做时间反转 $\tilde{u}_t(x)=-u_{1-t}(x)$，再把 Fokker–Planck 方程改写为连续性方程，得 $w_t=f_t-\frac{g_t^2}{2}\nabla\log p_t$（式 40））。
- 因此「扩散路径 + FM 目标」可作为现有 score matching 的**替代训练方式**；作者实验中更稳定、更稳健（§2.6、§3.3、§4）。
- 注意：扩散路径原本是扩散过程的解，**在有限时间内并不会真正到达噪声分布**；实践中 $p_0$ 只用合适的高斯近似。FM 构造则可直接设 $\mu_t,\sigma_t$、完全控制路径；而且扩散条件场式 (19) 在 $t=1$ 处奇异（分母 $1-e^{-T(1-t)}\to 0$），而 OT 条件场式 (21) 在整个 $t\in[0,1]$ 上有定义（原文 §4.1 明确指出）。

### 2.7 Example II：OT 条件路径的推导、CFM 损失与性质

令均值与标准差随时间**线性**变化：

$$\mu_t(x_1) = t\,x_1, \qquad \sigma_t(x_1) = 1-(1-\sigma_{\min})\,t \tag{20}$$

满足边界条件 $\mu_0=0,\sigma_0=1$；$\mu_1=x_1,\sigma_1=\sigma_{\min}$。由 Theorem 3 得条件向量场：

$$u_t(x\mid x_1) = \frac{x_1 - (1-\sigma_{\min})\,x}{1-(1-\sigma_{\min})\,t} \tag{21}$$

对应条件流：

$$\psi_t(x) = \left(1-(1-\sigma_{\min})\,t\right)x + t\,x_1 \tag{22}$$

代入式 (14)，**OT 版 CFM 损失**具体为：

$$\mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{t,\,q(x_1),\,p(x_0)}\left\|v_t(\psi_t(x_0)) - \left(x_1 - (1-\sigma_{\min})\,x_0\right)\right\|^2 \tag{23}$$

**为什么叫 OT（最优传输）**：$\psi_t(x)$ 实为两个高斯 $p_0(x\mid x_1)=\mathcal{N}(0,I)$ 与 $p_1(x\mid x_1)=\mathcal{N}(x_1,\sigma_{\min}^2 I)$ 之间的 **OT 位移映射（displacement map）**。OT 插值路径定义为（McCann, 1997, Definition 1.1）：

$$p_t = \left[(1-t)\,\mathrm{id} + t\,\psi\right]_\star p_0 \tag{24}$$

其中 $\psi:\mathbb{R}^d\to\mathbb{R}^d$ 是把 $p_0$ 推到 $p_1$ 的 OT 映射，$\mathrm{id}(x)=x$，$(1-t)\mathrm{id}+t\psi$ 称为 OT 位移映射。McCann (1997) 的 Example 1.7 表明：当 $p_0$ 为标准高斯时，该位移映射恰好取式 (22) 的形式（笔者验证：$p_0=\mathcal{N}(0,I)$ 到 $\mathcal{N}(x_1,\sigma_{\min}^2I)$ 的 OT 映射为 $x\mapsto x_1+\sigma_{\min}x$，位移插值为 $(1-t)x+t(x_1+\sigma_{\min}x)=[1-(1-\sigma_{\min})t]x+tx_1$，与式 (22) 一致）。

**轨迹性质与直觉**（原文 §4.1、Fig 2、Fig 3）：

- OT 位移映射下粒子沿**直线、恒速**运动；式 (21) 可写成 $u_t(x\mid x_1)=g(t)\,h(x\mid x_1)$ 的形式，方向不随时间变化，因此回归任务更简单；
- 对比之下，扩散条件 score $\nabla\log p_t(x\mid x_1)$（$p_t$ 取式 18）方向随 $t$ 变化（Fig 2；VP 扩散条件向量场可视化见 Appendix Fig 8）；
- 扩散路径的采样轨迹可能「冲过（overshoot）」最终样本、出现不必要的折返，而 OT 路径保证保持直线（Fig 3）。

**一个关键限定**（原文 §4.1 末，作者原话大意）：条件流最优**并不意味着**边缘向量场 $u_t$ 就是 OT 解；作者只是「期望边缘向量场保持相对简单」，未给出边缘直线度的证明。

| 项目 | 扩散路径（VP，式 19） | OT 路径（式 20–23） |
|---|---|---|
| $\mu_t(x_1)$ | $\alpha_{1-t}x_1$ | $t\,x_1$ |
| $\sigma_t(x_1)$ | $\sqrt{1-\alpha^2_{1-t}}$ | $1-(1-\sigma_{\min})t$ |
| 条件场 $u_t(x\mid x_1)$ | 式 (19)，方向随 $t$ 变化 | 式 (21)，方向不随 $t$ 变化 |
| 定义域 | $t=1$ 处奇异（有限时间未达真噪声） | 整个 $t\in[0,1]$ |
| 条件轨迹 | 弯曲、可能 overshoot | 直线、恒速 |
| 最优性来源 | 扩散过程（probability flow 条件版） | 高斯间 W2 OT 位移插值（McCann, 1997） |

### 2.8 采样、ODE 求解与似然评估

- **采样**：抽 $x_0\sim\mathcal{N}(0,I)$，用训练好的 $v_t$ 在 $t\in[0,1]$ 上解式 (1) 得 $\varphi_1(x_0)$。扩散模型也可用 SDE 采样，但效率低；许多快速采样器（Song et al., 2020a；Zhang & Chen, 2022）直接利用 ODE 视角。ODE 求解器在同等计算量下误差更低（Kloeden et al., 2012），且可选方案多（Euler、Midpoint、RK4、自适应 dopri5 等）。
- **实现**：除特别说明外，似然与采样均用 `dopri5`（Dormand & Prince, 1980），绝对/相对容差 $10^{-5}$（`torchdiffeq`，Chen, 2018）；Table 1 的 NFE 为自适应求解器达到预设数值容差所需函数评估次数，在 50k 样本上平均（原文 §6、Table 1 注）。
- **似然（Appendix C）**：沿流求增广 ODE（式 28）$\frac{d}{dt}[\varphi_t(x),f(t)]^\top=[v_t(\varphi_t(x)),-\mathrm{div}(v_t(\varphi_t(x)))]^\top$，反向积分（式 31–32）得 $\log p_1(x_1)=\log p_0(x_0)-f(0)$（式 33）。$d$ 维散度昂贵，改用无偏的 Hutchinson 迹估计（式 34，Grathwohl et al., 2018），得无偏估计 $\log p_0(x_0)-\tilde{f}(0)$（式 35）。数据从 $[-1,1]$ 像素缩放到 $[0,256]$：$\phi(y)=2^7(y+1)$，得 $\log p_1(x)=\log\varphi_*p_0(\phi^{-1}(x))-7d\log 2$（式 36）；$\mathrm{BPD}=\mathbb{E}[-\log_2 p_1(x_1)/d]$（式 37）。报告 NLL 时用标准均匀去量化 + importance weighting（式 47），不同 $K$ 的取值见 Table 4。
- 注意区分：**「simulation-free」指训练目标**（式 14/23 单次前向即可求值），**不代表推理无需 ODE 求解**——似然评估和采样仍要解 ODE，只是步数可以更少。

---

## 3. 实验设置与关键结果

### 3.1 实验设置

- **数据**：CIFAR-10（Krizhevsky et al., 2009）与 ImageNet 32/64/128（Chrabaszcz et al., 2017；Deng et al., 2009）；另有 2D checkerboard 玩具实验；以及 64→256 超分条件生成。除超分外均为**无条件**生成。
- **架构**：Dhariwal & Nichol (2021) 的 U-Net，仅做极小改动（原文 §6.1）；2D 玩具用 5 层 × 512 神经元 MLP（Appendix E）。FM-OT、FM-Diffusion、SM-Diffusion 始终使用相同架构、相同超参、相同 epoch 数（Appendix E）。
- **训练超参（Table 3 摘录）**：

| 数据集 | 通道 | 深度 | 有效 batch | GPU 数 | epochs | iterations | 学习率 / 调度 |
|---|---|---|---|---|---|---|---|
| CIFAR-10 | 256 | 2 | 256 | 2 | 1000 | 391k | 5e-4 / 多项式衰减 + 45k warmup |
| ImageNet-32 | 256 | 3 | 1024 | 4 | 200 | 250k | 1e-4 / 多项式衰减 + 20k warmup |
| ImageNet-64 | 192 | 3 | 2048 | 16 | 250 | 157k | 1e-4 / 常数 |
| ImageNet-128 | 256 | 3 | 1536 | 32 | 571 | 500k | 1e-4 / 多项式衰减 + 20k warmup |

  其余：Heads=4、Heads Channels=64、Dropout=0.0；channels multiple 分别为 CIFAR-10 `1,2,2,2`、IN-32 `1,2,2,2`、IN-64 `1,2,3,4`、IN-128 `1,1,2,3,4`；CIFAR-10 与 IN-32 用 32-bit 训练，IN-64/128/256 用 16-bit 混合精度；Adam（$\beta_1=0.9,\ \beta_2=0.999$，weight decay 0.0，$\epsilon=10^{-8}$）；warmup 阶段学习率从 $10^{-8}$ 线性升到峰值，之后线性衰减至 $10^{-8}$（Appendix E.2）。
- **基线 / 消融损失**（Appendix E.1）：DDPM 噪声匹配损失（Ho et al., 2020，式 44）；Score Matching（Song & Ermon, 2019；Song et al., 2020b，式 42–43，$\lambda(t)=\sigma_t^2(x_1)$）；ScoreFlow（Song et al., 2021，$\lambda(t)=\beta(1-t)$）；FM w/ Diffusion 采用标准 VP 扩散路径（式 19），$\beta_{\min}=0.1,\ \beta_{\max}=20,\ \beta(s)=\beta_{\min}+s(\beta_{\max}-\beta_{\min})$，时间在 $[0,1-\epsilon]$ 采样（$\epsilon=10^{-5}$）。
- **公平性说明**：同架构、同超参、同迭代数；但原文称「基线被允许更多迭代以更好收敛」（§6.1），表述前后略有张力（需复核原文）。
- **评价指标**：NLL（BPD，越低越好）、FID（Heusel et al., 2017，越低越好）、NFE（越低越快）；CIFAR-10 / IN-32 / IN-64 的 FID/IS 用 TensorFlow GAN 库，IN-128 用 Dhariwal & Nichol (2021) 官方脚本以保持可比。

### 3.2 主结果：Table 1（CIFAR-10 / ImageNet 32 / ImageNet 64）

| 模型（损失） | CIFAR-10 NLL↓ | FID↓ | NFE↓ | IN-32 NLL↓ | FID↓ | NFE↓ | IN-64 NLL↓ | FID↓ | NFE↓ |
|---|---|---|---|---|---|---|---|---|---|
| DDPM | 3.12 | 7.48 | 274 | 3.54 | 6.99 | 262 | 3.32 | 17.36 | 264 |
| Score Matching | 3.16 | 19.94 | 242 | 3.56 | 5.68 | 178 | 3.40 | 19.74 | 441 |
| ScoreFlow | 3.09 | 20.78 | 428 | 3.55 | 14.14 | 195 | 3.36 | 24.95 | 601 |
| FM w/ Diffusion（本文） | 3.10 | 8.06 | 183 | 3.54 | 6.37 | 193 | 3.33 | 16.88 | 187 |
| **FM w/ OT（本文）** | **2.99** | **6.35** | **142** | **3.53** | **5.02** | **122** | **3.31** | **14.45** | **138** |

**Table 1（右）：ImageNet 128×128（无条件）**

| 模型 | NLL↓ (BPD) | FID↓ |
|---|---|---|
| MGAN (Hoang et al., 2018) | – | 58.9 |
| PacGAN2 (Lin et al., 2018) | – | 57.5 |
| Logo-GAN-AE (Sage et al., 2018) | – | 50.9 |
| Self-cond. GAN (Lučić et al., 2019) | – | 41.7 |
| Uncond. BigGAN (Lučić et al., 2019) | – | 25.3 |
| PGMGAN (Armandpour et al., 2021) | – | 21.7 |
| **FM w/ OT（本文）** | **2.90** | **20.9** |

**解读**（均按 Table 1 数字）：

1. **FM-OT 在 CIFAR-10 与 ImageNet 32/64 的 9 个指标列上全部最优**（原文 §6.1 原话：「FM-OT consistently obtains best results across all our quantitative measures」）。
2. **OT 路径 vs 扩散路径（同架构同训练）**：NLL 在三个数据集均更低（2.99 vs 3.10；3.53 vs 3.54；3.31 vs 3.33）；FID 均更低（6.35 vs 8.06；5.02 vs 6.37；14.45 vs 16.88）；NFE 均明显更低（142 vs 183；122 vs 193；138 vs 187）。
3. **FM w/ Diffusion vs 扩散类基线**：NFE 比 DDPM 低（CIFAR-10 183 vs 274、IN-32 193 vs 262、IN-64 187 vs 264），但 IN-32 上高于 Score Matching（193 vs 178）；NLL 在 CIFAR-10 上 3.10 优于 DDPM 3.12，IN-32 与 DDPM 持平（3.54），IN-64 略差（3.33 vs 3.32）；FID 在 IN-32/64 均优于 DDPM（6.37 vs 6.99；16.88 vs 17.36），CIFAR-10 上 8.06 略逊于 DDPM 7.48，但远好于 SM（19.94）与 ScoreFlow（20.78）。
4. **CIFAR-10 的 FID 数值整体高于文献常见报告值**：原文明确说明「CIFAR-10 FID 比以往工作报告偏高，可能因为所用架构未针对 CIFAR-10 优化」（§6.1）；因此 Table 1 应做**同架构横向比较**，不能与各论文自报 SOTA 直接对比。
5. **ImageNet-128**：FM-OT FID 20.9、NLL 2.90，优于表列全部 GAN；原文注明「除 IC-GAN（Casanova et al., 2021）外达到 state-of-the-art，但 IC-GAN 使用了自监督 ResNet50 的条件信息，故不列入本表」。
6. **Table 4（NLL 的 $K$ 敏感度，去量化 importance weighting）**：CIFAR-10 FM-OT $K=1/20/50$ 为 3.11 / 3.01 / 2.99（DDPM 3.24 / 3.14 / 3.12）；IN-32 FM-OT $K=1/5/15$ 为 3.62 / 3.56 / 3.53；IN-64 FM-OT $K=1/5/10$ 为 3.35 / 3.33 / 3.31。$K$ 越大 NLL 越优，排序不变。

### 3.3 训练效率

- **更快收敛**（Fig 5，ImageNet-64 训练中的 FID 曲线）：FM-OT 比所有基线下降更快、更低。原文对比：ScoreFlow 报告 1.3M、VDM 报告 10M 迭代（引文数字）；ImageNet-128 上 Dhariwal & Nichol (2021) 训练 4.36M 迭代、batch 256，而 FM（模型大 25%）用 500k 迭代、batch 1.5k，即图像吞吐少 33%（原文数字）。
- **训练稳定性**：
  - 2D checkerboard（Fig 4 左）：OT 路径更早显现棋盘格结构，FM 训练更稳定（对比 ScoreFlow/DDPM 轨迹见 Appendix Fig 9）；
  - 采样成本在训练过程中的变化（Appendix Fig 10，CIFAR-10，dopri5 tol 1e-5）：score matching 的采样 NFE 随训练大幅变化，而 FM 训练的采样成本**保持常数**；
  - 原文摘要与 §3.2 / §6.1 反复强调：以 FM 训练扩散路径是比 score matching 更稳健、更稳定的替代方案。

### 3.4 采样效率（NFE）

- **样本路径定性对比**（Fig 6，ImageNet-64，相同随机种子）：OT 路径大致线性地去噪、更早开始生成图像；扩散路径直到路径末端才明显去噪（原文原话：OT path reduces noise roughly linearly, while diffusion paths visibly remove noise only towards the end of the path）；同一初始噪声下不同训练目标生成的图像本身也有差异。
- **低 NFE 数值误差**（Fig 7 左，ImageNet-32 模型）：用固定步长求解器（≤100 NFE）与 1000 NFE 解比较逐像素 MSE（256 个随机噪声种子，数值误差用 midpoint 格式统计）；FM-OT 误差最小——「达到与扩散模型相同的误差阈值，约只需其 **60% 的 NFE**」（§6.2）。
- **低 NFE 的 FID**（Fig 7 右，ImageNet-32，对比 Euler / Midpoint / RK4 三种求解器）：FM-OT 在很低 NFE 下即可取得可用的 FID，在样本质量–计算成本权衡上优于消融模型；原文结论：「无论哪种 ODE 求解器，FM-OT 总是最高效的采样器」。
- **2D 低步数采样**（Fig 4 右）：FM w/ OT 用 midpoint，NFE=4/8/10/20 即可生成棋盘格。
- **附录定性样本**（Fig 16/17）：ImageNet-128 的 FM-OT 在 NFE=10/20/40/100、ImageNet-256 的 FM-OT 在 NFE=10/20/40/60/100 下同一初始噪声的样本；正文定量表格未报告 ImageNet-256 的结果（提取文本中无对应数字，需复核原文附录是否有）。

### 3.5 条件生成：64×64→256×256 图像超分（Table 2）

沿用 Saharia et al. (2022) 的评测流程，在 ImageNet 验证集上计算上采样图像的 FID：

| 方法 | FID↓ | IS↑ | PSNR↑ | SSIM↑ |
|---|---|---|---|---|
| Reference（原验证集） | 1.9 | 240.8 | – | – |
| Regression | 15.2 | 121.1 | 27.9 | 0.801 |
| SR3 (Saharia et al., 2022) | 5.2 | 180.1 | 26.4 | 0.762 |
| **FM w/ OT** | **3.4** | **200.8** | 24.7 | 0.747 |

解读：FM-OT 的 PSNR（24.7）与 SSIM（0.747）与 SR3（26.4 / 0.762）相近（且均低于简单 Regression 的 27.9 / 0.801），但 FID（3.4 vs 5.2）与 IS（200.8 vs 180.1）显著更好；原文引用 Saharia et al. (2022) 的观点：FID/IS 是生成质量更好的指标。也就是说，**像素级保真指标与感知/生成质量指标可以背离**。上采样样本见 Appendix Fig 14/15。

---

## 4. 意义与局限

### 4.1 意义

1. **范式层面**：把 CNF 训练从「必须构造扩散过程 / 用得分匹配」转为「**直接指定概率路径 $p_t$ + 回归条件向量场**」；扩散路径（VE/VP）成为一般高斯路径族的特例，且其条件向量场与 Song et al. (2020b) 的 probability flow ODE 一致（Appendix D），因此 FM 是扩散模型的一种替代视角与训练方式。
2. **算法层面**：Theorem 1 + Theorem 2 说明「边缘目标」与「条件目标」梯度等价，训练无需边缘路径/边缘场、无需 ODE 模拟、梯度无偏，可扩展到极高维；这解决了 CNF 长期缺少可扩展训练算法的问题（对比最大似然的 ODE 反传、Moser Flow 的难解积分、Ben-Hamu et al. 的有偏梯度）。
3. **路径设计层面**：OT 条件路径（直线、恒速）在相同架构下同时改善 NLL、FID 与 NFE，并带来更快的训练收敛与更低的采样成本；这开启了「非扩散路径」的设计空间（作者在结论中展望非各向同性高斯或更一般核的路径）。
4. **对生成模型社区（本文之外的背景）**：本文与并发工作 rectified flow（Liu et al., 2022）一起奠定了后续大规模流匹配/直线化生成模型（如文生图、文生视频）的基础目标函数；但注意这与本文实验无直接关系，VideoQC 引用时应区分「本文证据」与「后续发展」。

### 4.2 局限（严格区分原文明确陈述与笔者推断）

**原文明确承认或可从原文直接读出：**

1. **条件最优 ≠ 边缘最优**：条件流 $\psi_t$ 是两高斯间的 OT 位移映射，但作者明确指出「这绝不意味着边缘向量场 $u_t$ 是 OT 解」，只「期望」边缘场保持相对简单（§4.1 末段）；边缘轨迹的直线度、速度恒定性没有量化保证。
2. **仍需 ODE 求解**：simulation-free 只指训练目标；采样与似然（式 31–35 的反向 ODE + Hutchinson 迹估计）仍需数值积分，低 NFE 存在离散化误差（Fig 7；Appendix Fig 16/17）；FM 降低但未消除对求解器的依赖（原文未给出单步采样结果）。
3. **路径超参缺少敏感性分析**：$\sigma_{\min}$ 的取值与影响未在提取文本正文/附录 E 中给出（需复核原文附录或代码）；扩散路径的 $\beta_{\min}=0.1,\ \beta_{\max}=20,\ \epsilon=10^{-5}$ 固定在 Appendix E.1。
4. **实验范围有限**：仅图像数据（CIFAR-10、ImageNet 32/64/128、2D 玩具、64→256 超分）；无条件模型为主，条件生成只做了超分一种；**没有视频、时序、音画或文本条件**实验。
5. **对照与统计**：CIFAR-10 FID 偏高，作者称因架构未针对 CIFAR-10 优化；基线「允许更多迭代」的表述与「同迭代数」并存（需复核原文）；提取文本中 Table 1/2 未报告多次运行标准差或置信区间（需复核原文）。
6. **无独立局限章节**：原文结构为 摘要 / 1 引言 / 2 预备 / 3 Flow Matching / 4 条件路径 / 5 相关工作 / 6 实验 / 7 结论 / 8 社会责任 / 参考文献 / Appendix A–F；结论与「社会责任」中未系统讨论局限，仅为正面展望。
7. **与并发工作的实证关系**：仅在相关工作一句话提及 rectified flow、stochastic interpolants 与 action matching（§5 末），未做实证比较；Appendix 中 Rectified Flow 式的「reflow/直线化」迭代在本文中不存在（对比第 4 篇精读文档）。

**笔者补充（非原文陈述，供决策参考）：**

- 训练稳定性（FM vs score matching）多为定性/曲线证据（Fig 4、Fig 10），缺少随机种子重复的方差分析；
- 「OT 路径更优」目前只在 $\sigma_{\min}$ 小、线性 $\mu_t,\sigma_t$ 这一特定参数化下验证；
- FID/IS 的衡量依赖 Inception 特征（原文引 Heusel et al., 2017），对低频/结构伪影与人类感知的偏差，恰好是 VideoQC 用 T1–T7 多维指标要规避的问题。

---

## 5. 对 VideoQC 的启发

> 前提声明：原文**没有任何视频、时序、音画或 VLM 实验**。以下均为类比与可迁移的方法论，不是原文结论；凡涉及效果判断，须在 VideoQC 自己数据上实测。dev10 现状（`n=10`）：T2.1 CLIP ViT-B/32 帧间相似度对 `subject_drift` vs `usable` AUC=0.875（按 v2 多标签口径重算为 1.0），T3.1 CLIP-I 无效，T3.2 Qwen2.5-VL-3B 4-bit 不可靠，Qwen3-VL-4B/8B 在 `prompt_alignment` / 语义检测上改进明显但主体一致性仍弱。

### 5.1 对 reading_notes 三条启示的扩写

**笔记 1：步数 → 质量解释（低 NFE 离散化误差）**
- 原文依据：Fig 7 左（ImageNet-32，固定步长 ≤100 NFE 相对 1000 NFE 解的逐像素 MSE；FM-OT 达同误差约需 60% NFE）；Fig 7 右（Euler/Midpoint/RK4 下 FID–NFE 曲线）；Fig 6（OT 路径线性去噪、更早生成，扩散路径到末端才去噪）；Fig 16/17（同一初始噪声不同 NFE 的样本）；Table 1（NFE 列）。
- 落点与动作（T1–T7 / P2）：
  1. **评估协议固化**：VideoQC 对「生成候选」打分时，manifest 必须记录生成元数据（模型、NFE/steps、solver、tolerance、随机种子）；没有这些字段的候选（如 VideoFeedback 的 60 条公开视频）只能横向比「同源候选」，不能跨源比 T4/T5/T6 绝对值。建议在 `docs/annotation_guide.md` 或 `docs/dataset_card.md` 的候选元数据 schema 中增加 `gen_steps / gen_solver / gen_seed`（P2 做候选生成器时落地）。
  2. **「步数—维度分」曲线作为 P2 压力测试**：用现有 `videoqc/data` 降质候选生成器的思路，对少量自生成视频（或可控降质强度）画出 T1（flicker/jitter）、T4（sharpness/exposure）、T5（OCR 待做）、T6（光流模长）随 NFE/降质强度的变化；若 T4 sharpness 与 T5 OCR 在低步数端先崩，就把「低步数伪影」作为单独失败标签而非笼统 low_quality（dev10 已有 sharpness 与人工 visual_quality 负相关 ρ=−0.466 的前车之鉴）。
  3. **预期管理**：Fig 6 说明「同一初始噪声、不同路径/求解方式」的中间帧外观差异很大但终点都应逼近同一分布；对应到 VideoQC：**中间过程质量差不等于最终质量差**，对 Best-of-N 若只能看到最终视频，就不要用中间帧代理质量（除非 P4 能拿到生成器中间解码帧）。

**笔记 2：P3 reward 中把 NFE 作条件输入或分层归一化**
- 原文依据：Table 1 的 NFE 差异在同一架构下可达 2 倍以上（如 IN-32：FM-OT 122 vs DDPM 262）；Fig 7 显示低 NFE 时 FID/误差系统性变差；但原文**未**做「人类偏好 vs NFE」实验，不能推导出「人偏好高步数」。
- 落点与动作（P3）：
  1. **特征侧**：GBDT 特征表加入候选元数据（steps、solver、duration、fps、分辨率、码率）作为**分层/控制变量**，先做「同模型不同步数」小实验验证 reward 是否把伪影当偏好，再把元数据作为条件特征或分桶校准（isotonic/按桶归一化），而不是简单把 NFE 当正相关质量因子。
  2. **训练侧**：原文 Appendix Fig 10 的观察——score matching 训练中采样 NFE 随训练剧烈漂移，FM 训练中保持常数——可类比为 P3 训练监控：**每个 checkpoint 记录验证集 reward 分布与排序一致性（pairwise accuracy / AUC）随训练步的变化**，防「训练中段某维度塌缩」。这是方法论类比，不是原文结论。
  3. **目标形式**：原文「回归连续向量场/条件场」比「回归分类/离散得分」更稳定（摘要、§3.2、§4、Fig 4；尽管为定性观察）；这一思路支持 VideoQC 在 T3.2 中优先用**连续 rubric 分 / 回归头**而非 JSON 文本分档（与 reading_notes 第 1 篇的启示一致；dev10 中 Qwen2.5-VL-3B 分数只落在 1/5 两档、Qwen3-VL-4B `artifact_level` 全 5 饱和，正是离散/饱和的典型故障）。

**笔记 3：P4 Best-of-N 用同一初始噪声做步数对照，并加维度一致性/步数匹配约束**
- 原文依据：Fig 6（同一初始噪声 seed，SM/FM-Dif/FM-OT 三种模型样本路径对照）、Fig 16/17（同一初始噪声不同 NFE）；Table 4（$K$ 增大时 NLL 单调改善，说明评测统计量本身对「采样预算」敏感）；Table 2（PSNR/SSIM 与 FID/IS 背离）。
- 落点与动作（P4）：
  1. **对照实验设计**：小规模校核「多采样 + reward 选优」时，固定同一源视频/同一初始噪声，只变动 NFE 或降质强度，检验 reward 选出的候选是否系统性偏向某一步数档；报告「reward 增益 vs N 倍推理成本」曲线（对应原文惯例：NLL、FID、NFE 三列同报）。
  2. **选择约束**：在等权五维/七维平均之外，加一条「维度一致性约束」：若某候选 T4 锐度最高但 T1 时序或 T2.1 帧间相似度跌破阈值（对应 dev10 中 T2.1 对 subject_drift 的 AUC=0.875、4B/8B VLM subject_consistency 仅 0.625/0.500 的教训），直接淘汰而不是靠平均分掩盖；并做「等权 vs 加权 vs 最低维度阈值」三组对照（notes 第 1 篇已提，这里补充：ImageNet-32 上 DDPM FID 7.48→FM-OT 6.35 的增益远小于 NFE 274→142；**质量与成本必须分列报告**）。
  3. **过优化防线**：原文「条件最优 ≠ 边缘最优」类比：Best-of-N 是逐候选（条件）选优，N 变大不保证整体偏好分布最优；P4 必须保留离线人工抽检（notes 第 1 篇建议的 60 条校准包 / IAA 抽检）。

### 5.2 其他可迁移点（按 VideoQC 维度/阶段映射）

| 原文要点（出处） | VideoQC 映射 | 具体建议 |
|---|---|---|
| Theorem 1：边缘场 = 条件场按后验权重加权聚合（式 8） | P1 指标聚合 / T1–T7 | 单帧/局部指标（T2.1 相邻帧 CLIP、单帧 sharpness、单段 OCR）是「条件量」；整体质量分应是按权重/后验聚合的边缘量，而非任一局部量当门禁。建议 P3 特征工程保留「均值 / 最差 K 帧 / 时间加权」三种聚合，对比 GBDT 重要性 |
| Theorem 2：边缘目标不可算时，可用梯度等价的条件目标替代（式 9、Thm 2） | P2 偏好数据 / P3 teacher 标注 | 当人工/整段偏好标签昂贵（边缘目标）时，用逐样本可得的代理目标（帧级 T2.1/T4、片段级 VLM rubric）近似；但须验证代理目标与人工偏好的梯度方向一致（dev10 上 T2.1 AUC=0.875 可用、T3.1 无效、VLM 主体一致性 0.500–0.625 不可用——即「代理目标」必须逐个验证，不能假设有效） |
| 同架构、同超参、同 epoch 的消融（Table 1；Appendix E） | P3 / P4 实验设计 | 对比 GBDT vs LoRA、不同 reward 权重、不同 Best-of-N 策略时，固定数据切分、特征集、训练预算与解码参数；只变一个因素；报告中位数 + 极差（n=10 时尤其要报逐条结果，避免均值误导） |
| 指标三维同报：NLL / FID / NFE（Table 1） | P1 报告 / P4 | P1 报告已有耗时（60 条 CPU 281s）；P3/P4 报告统一加「质量（AUC / 偏好准确率）+ 成本（显存 / 耗时 / 每候选分数）」两栏；P4 必须报告 N 倍成本下的增益比 |
| PSNR/SSIM 与 FID/IS 背离（Table 2） | T4 画质 vs T5 OCR / T3 语义 | 像素保真（sharpness、SSIM、PSNR）与感知/语义质量可能反向（README 已有 sharpness 与 visual_quality 负相关 ρ=−0.466）；T4 与 T5、T3.2 不得互相替代，也不要在总分里让 T4 权重吞掉 T5/T3 权重 |
| Table 4：去量化样本数 $K$ 影响 NLL 估计（$K=1\to50$） | T3.2 VLM 多采样 | VLM rubric 的 `n_samples` 类似 $K$：dev10 中 4B 出现 1/30 解析退化、分数饱和；P2/P3 应报告 `n_samples=1/3/5` 的分数方差，并把采样方差作为「不可靠样本」筛选条件或不确定性特征，而不是只取均值 |
| 条件 vs 边缘、OT 位移插值一对一配对（式 22–24） | P2 降质候选生成器 | 候选不止「强度」一维：按「路径类型」（噪声/模糊/压缩/时序漂移/主体漂移/语义偏离）×「强度」生成网格，每条记录路径类型与强度元数据，检验 reward 是否偏向某类伪影（如把闪烁/噪声当锐度） |
| 扩散轨迹 overshoot vs OT 直线（Fig 3、Fig 6） | P4 诊断（假设，需实测） | 如能获得生成器的中间帧，可把「质量随时间步是否单调改善」作为 Best-of-N 诊断特征；原文仅图像证据，视频生成是否单调需实测 |
| 并发工作 Rectified Flow 引入 reflow 直线化（§5） | 后续阅读 | 与 `reading_notes.md` 第 4 篇（Rectified Flow）对照：Flow Matching 只回归条件场，直线性仅限条件路径；reflow 才进一步直线化边缘路径——若 VideoQC 后续涉及少步视频生成，需区分两者 |

### 5.3 不应外推的内容

- 原文不支持「少步生成 = 低质量」的一般结论，只支持「同一模型下 NFE 降低 → 数值误差/FID 变差」；不同模型/求解器（Euler vs Midpoint vs RK4）的 NFE 不可直接比较。
- 原文没有「FM 训练的生成模型在人类偏好上更高」的证据；只有 FID/IS/NLL 自动指标。
- 「diffusion/flow 多样性」与「步数」关系、视频时序指标（T1/T6）对求解器的敏感性，原文均未涉及，属 VideoQC 待实测项。

---

## 6. 参考资料

**原文与本地文件**
- Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. *Flow Matching for Generative Modeling*. arXiv:2210.02747v2 [cs.LG], 2023-02-08（初版 2022-10；提取文本标注 Preprint）。https://arxiv.org/abs/2210.02747
- 本地 PDF：`FlowMatching_2210.02747.pdf`

**项目内相关文档**
- [`../reading_notes.md`](../reading_notes.md) §3（第 94–125 行）：Flow Matching 汇总笔记
- [`../reading_notes.md`](../reading_notes.md) 第 4 篇：Rectified Flow（`RectifiedFlow_2209.03003.pdf`）
- [`../reading_notes.md`](../reading_notes.md) 第 1 篇：VBench（`VBench_2311.17982.pdf`）及本目录 `01_VBench.md`
- [`../../README.md`](../../README.md)：VideoQC 项目现状（dev10 结论、P0–P5 阶段）

**原文引用的关键文献（仅列本精读实际引用者，均可在原文 References 核对）**
- Chen, R. T. Q., Rubanova, Y., Bettencourt, J., & Duvenaud, D. K. (2018). Neural Ordinary Differential Equations. NeurIPS 31.（CNF 提出；原文式 1–4、28 的基础）
- Chen, R. T. Q. (2018). `torchdiffeq`. https://github.com/rtqichen/torchdiffeq（原文实验所用 ODE 求解库）
- Dormand, J. R., & Prince, P. J. (1980). A family of embedded Runge-Kutta formulae. *J. Comput. Appl. Math.*, 6(1), 19–26.（`dopri5` 求解器）
- Vincent, P. (2011). A connection between score matching and denoising autoencoders. *Neural Computation*, 23(7), 1661–1674.
- Grathwohl, W., et al. (2018). FFJORD: Free-form continuous dynamics for scalable reversible generative models. arXiv:1810.01367.（最大似然训练 CNF；Hutchinson 迹估计）
- Ho, J., Jain, A., & Abbeel, P. (2020). Denoising Diffusion Probabilistic Models. NeurIPS 33, 6840–6851.
- Song, Y., & Ermon, S. (2019). Generative modeling by estimating gradients of the data distribution. NeurIPS 32.
- Song, Y., Meng, C., & Ermon, S. (2020a). Denoising Diffusion Implicit Models. arXiv:2010.02502.（DDIM）
- Song, Y., et al. (2020b). Score-based generative modeling through stochastic differential equations. arXiv:2011.13456.（Score Matching 基线；probability flow 式 13）
- Song, Y., Durkan, C., Murray, I., & Ermon, S. (2021). Maximum likelihood training of score-based diffusion models. NeurIPS 35.（原文 Baseline「ScoreFlow」）
- Dhariwal, P., & Nichol, A. Q. (2021). Diffusion models beat GANs on image synthesis. NeurIPS.（U-Net 架构、ImageNet-128 对照）；Nichol, A. Q., & Dhariwal, P. (2021). Improved denoising diffusion probabilistic models. ICML, 8162–8171.；Kingma, D. P., Salimans, T., Poole, B., & Ho, J. (2021). Variational diffusion models. NeurIPS.
- Rozen, N., Grover, A., Nickel, M., & Lipman, Y. (2021). Moser flow: Divergence-based generative modeling on manifolds. NeurIPS.；Ben-Hamu, H., et al. (2022). Matching normalizing flows and probability paths on manifolds. arXiv:2207.04711.；Peluchetti, S. (2021). Non-denoising forward-time diffusions.
- McCann, R. J. (1997). A convexity principle for interacting gases. *Advances in Mathematics*, 128(1), 153–179.（OT 位移插值：Definition 1.1 对应原文式 24，Example 1.7 对应原文式 22 的高斯情形）
- Villani, C. (2009). *Optimal Transport: Old and New*. Springer, 338.（连续性方程，式 26）；Maoutsa, D., Reich, S., & Opper, M. (2020a). Interacting particle solutions of Fokker–Planck equations through gradient–log–density estimation. *Entropy*, 22(8), 802.（Appendix D，式 40）
- Zhang, Q., & Chen, Y. (2022). Fast sampling of diffusion models with exponential integrator. arXiv:2204.13902.
- Liu, X., Gong, C., & Liu, Q. (2022). Flow straight and fast: Learning to generate and transfer data with rectified flow. arXiv:2209.03003.（并发工作）；Albergo, M. S., & Vanden-Eijnden, E. (2022). Building normalizing flows with stochastic interpolants. arXiv:2209.15571.（并发工作）；Neklyudov, K., Severo, D., & Makhzani, A. (2023). Action matching: A variational method for learning stochastic dynamics from samples.
- Saharia, C., et al. (2022). Image super-resolution via iterative refinement. *IEEE TPAMI*.（SR3，Table 2 对照与评测流程）；Heusel, M., et al. (2017). GANs trained by a two time-scale update rule converge to a local Nash equilibrium. NeurIPS 30.（FID）
- Casanova, A., et al. (2021). Instance-conditioned GAN. NeurIPS 34, 27517–27529.（IC-GAN，未列入 Table 1 右）；Armandpour, M., et al. (2021). Partition-guided GANs. CVPR, 5099–5109.（PGMGAN，Table 1 右；同表其余 GAN 见原文 References）
- Krizhevsky, A., et al. (2009). Learning multiple layers of features from tiny images.（CIFAR-10）；Deng, J., et al. (2009). ImageNet: A large-scale hierarchical image database. CVPR, 248–255.；Chrabaszcz, P., Loshchilov, I., & Hutter, F. (2017). A downsampled variant of ImageNet as an alternative to the CIFAR datasets. arXiv:1707.08819.（ImageNet 32/64）
- Ramesh, A., et al. (2022). Hierarchical text-conditional image generation with CLIP latents. arXiv:2204.06125.；Rombach, R., et al. (2022). High-resolution image synthesis with latent diffusion models. CVPR, 10684–10695.

**核对备注（与 `reading_notes.md` §3 的逐项比对）**

- notes 中 CIFAR-10 / ImageNet 32 / 64 / 128 的 NLL、FID、NFE 数字，Table 2 超分数字，以及「60% NFE」「500k 迭代 / batch 1.5k / 模型大 25% / 图像吞吐少 33%」均与原文一致，未发现冲突。
- notes 未列出的补充项：ScoreFlow 一行（CIFAR-10 3.09 / 20.78 / 428；IN-32 3.55 / 14.14 / 195；IN-64 3.36 / 24.95 / 601）、Table 1 右侧 GAN 完整对照（MGAN 58.9 … PGMGAN 21.7）、Table 4 的 $K$ 敏感度、Table 3 训练超参、Appendix Fig 10/16/17、以及「条件最优 ≠ 边缘最优」的原文限定。
- notes 中「Qwen…」等与本篇无关，不在此比对。
- 需复核原文的项：$\sigma_{\min}$ 具体取值；Table 1 是否存在种子方差/置信区间；ImageNet-256 是否有正文定量结果；「基线允许更多迭代」与「同迭代数」表述的准确含义。
