# Rectified Flow：Flow Straight and Fast

> **论文全名**：*Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*
> **arXiv**：[2209.03003](https://arxiv.org/abs/2209.03003)（v1，2022-09-07，cs.LG）
> **作者 / 机构**：Xingchao Liu\*、Chengyue Gong\*、Qiang Liu（\* 同等贡献），University of Texas at Austin
> **PDF 文件**：`RectifiedFlow_2209.03003.pdf`
> **说明**：本文是单篇精读文档，项目总览与 9 篇横向对比见 [`../reading_notes.md`](../reading_notes.md) 第 4 篇（第 128–158 行）。数字、公式、定理编号均对照原文（正文 + 附录）核对；与汇总笔记措辞不一致处以原文为准，差异集中列在 §3.5。

---

## 1. 背景与问题

### 1.1 统一的问题表述：输运映射

论文把生成建模与域迁移统一成同一个**输运映射问题**（The Transport Mapping Problem）：

> 给定 $\mathbb{R}^d$ 上两个分布的观测 $X_0 \sim \pi_0$、$X_1 \sim \pi_1$，寻找映射 $T:\mathbb{R}^d \to \mathbb{R}^d$，使得 $Z_0 \sim \pi_0$ 时 $Z_1 := T(Z_0) \sim \pi_1$，即 $(Z_0, Z_1)$ 是 $\pi_0,\pi_1$ 的一个**耦合**（coupling，也称 transport plan）。

- **生成建模**：$\pi_0$ 为简单分布（如标准高斯），$\pi_1$ 为数据分布；
- **域迁移 / 图像翻译 / 域自适应**：$\pi_0$ 为源域、$\pi_1$ 为目标域，两者都只有经验观测。

### 1.2 现有路线及各自问题

| 路线 | 代表方法 | 论文指出的问题 |
|---|---|---|
| 对抗训练 | GAN | 数值不稳定、模式塌缩，需大量工程与人工调参，跨架构/数据集迁移差 |
| 最大似然（MLE） | VAE、normalizing flow、自回归 | 复杂模型似然不可解，需变分/蒙特卡洛近似或特殊结构，表达力与计算量难两全 |
| 神经 ODE + 即时变量替换的 MLE | [6] Neural ODE | 每步训练都要反复模拟 ODE；需 BPTT，易梯度消失/爆炸；**理论上欠定**——只约束终点 $\mathrm{Law}(Z_1)=\pi_1$，有无限多条路径不同的 ODE 给出相同终点分布，路径由初始化/超参隐式决定 |
| 扩散 / score-based SDE | DDPM [23]、score SDE [73] | 质量与多样性超过 GAN、优化稳定，但**推理贵**（每步都要调一次昂贵网络、需数值 SDE 求解器）、超参设计空间复杂且理论与经验理解都不足；SDE 时间反演理论更重 |
| 去噪扩散的确定性化 | PF-ODE [73]、DDIM [70] | 把 SDE 转成同边缘分布的 ODE 加速，但它是 SDE 推导的"副产品"，理论形式与算法形式**不必要地受限**（初始分布被限为球高斯、$\alpha_t,\beta_t$ 由 SDE 决定） |
| 最优传输（OT） | [59, 15] 等 | 天然统一生成与迁移，但高维大数据下求解慢；且**输运代价与实际学习性能不完全一致**，忠实找到 OT 映射不必然带来更好性能 [34] |

### 1.3 本文主张

**Rectified flow（整流流）**：直接学一个 ODE

$$dZ_t = v(Z_t, t)\,dt,\qquad t\in[0,1],$$

让它的路径**尽可能沿连接 $X_0$ 与 $X_1$ 的直线**走，从而把 $\pi_0$ 输运到 $\pi_1$。训练只是一个无约束非线性最小二乘回归，不引入超出标准监督学习的额外参数。作者强调直线路径"特殊且更优"有两个理由：

1. **理论上**：直线是两点间的**最短路径**；
2. **计算上**：直线路径可以不靠时间离散化**精确模拟**——当路径完全笔直时，一个 Euler 步就是精确解，连续时间模型退化为单步模型，直接击中连续时间 ODE/SDE 模型的推理成本瓶颈。

---

## 2. 核心方法

### 2.1 线性插值 ODE 与最小二乘目标（式 (1)）

给定任意耦合 $(X_0, X_1)$ 的经验样本（实践中通常取独立耦合 $\pi_0 \times \pi_1$，因为缺少有意义的成对观测），定义**线性插值**：

$$X_t = t X_1 + (1-t) X_0,\qquad t\in[0,1].$$

朴素地看 $X_t$ 满足 $dX_t = (X_1 - X_0)\,dt$，但这是**非因果（anticipating）**的：更新 $X_t$ 需要终点 $X_1$ 的信息。Rectified flow 的做法是解

$$\min_{v}\ \int_0^1 \mathbb{E}\Big[\big\|(X_1 - X_0) - v(X_t, t)\big\|^2\Big]\,dt
\tag{1}$$

用 $X_1 - X_0$ 去拟合漂移 $v$，等价于把线性插值的路径**因果化（causalize）**：得到一个不需要"看未来"即可模拟的 ODE 流。注意式 (1) 对 $(X_0,X_1)$ 与 $v$ 的符号交换是**时间对称**的，因此前向（$\pi_0\to\pi_1$）与后向（$\pi_1\to\pi_0$）采样同样受训练目标支持：

- 前向：从 $Z_0\sim\pi_0$ 解 $dZ_t = v(Z_t,t)\,dt$；
- 后向：从 $\tilde X_0\sim\pi_1$ 解 $d\tilde X_t = -v(\tilde X_t, t)\,dt$，取 $X_t = \tilde X_{1-t}$。

**关键直觉——流不相交（Flows avoid crossing）**：良定义 ODE 的解存在唯一，因此不同路径不可能在任意时刻 $t\in[0,1)$ 的同一位置 $z$ 以不同方向交叉（否则解不唯一）。而线性插值路径 $X_t$ 会互相交叉（原文 Fig. 2a），这正是它非因果的原因。Rectified flow 在交点处把轨迹**"重新接线"（rewire）**以避免交叉（Fig. 2b），同时因式 (1) 的优化而**描出与线性插值相同的密度图**。原文比喻：线性插值 $X_t$ 是修好的"道路/隧道"，rectified flow 是沿道路以"短视、无记忆、不交叉"方式通行的车流，它无需记住 $(X_0,X_1)$ 的全局配对，而是**重建一个更确定性的配对** $(Z_0, Z_1)$。

### 2.2 最优速度场 $v_X$ 的闭式与光滑近似

式 (1) 的精确最小值在

$$v_X(x, t) = \mathbb{E}\big[X_1 - X_0 \mid X_t = x\big]
\tag{2}$$

处取到：它是时刻 $t$ 经过位置 $x$ 的所有直线方向 $X_1-X_0$ 的条件期望。原文随后给出几个刻画：

- **条件密度表示**（式 (4)）：若给定 $X_1=x_1$ 时 $X_0$ 的条件密度 $\rho(x_0\mid x_1)$ 存在，则
  $$v_X(z, t) = \mathbb{E}\!\left[\frac{X_1 - z}{1-t}\,\eta_t(X_1, z)\right],\qquad
  \eta_t(X_1, z) = \frac{\rho\!\left(\frac{z - tX_1}{1-t}\,\middle|\,X_1\right)}{\mathbb{E}\!\left[\rho\!\left(\frac{z - tX_1}{1-t}\,\middle|\,X_1\right)\right]},$$
  期望对 $X_1\sim\pi_1$ 取。
- **正则性**：若 $\rho$ 处处正且连续，则 $v_X$ 在 $\mathbb{R}^d\times[0,1)$ 上良定义且连续；若 $v_X$ 在任意 $[0,a]\ (a<1)$ 上一致 Lipschitz，则 $dZ_t=v_X(Z_t,t)dt$ 解唯一。
- **无密度时**：若 $X_0\mid X_1$ 没有条件密度，$v_X$ 可能无定义或不连续，ODE 病态；简单修补是对 $X_0$ 加独立高斯噪声 $\xi\sim\mathcal{N}(0,\sigma^2 I)$ 得 $\tilde X_0 = X_0+\xi$，再做 rectified flow（得到一个随机映射 $T(X_0+\xi)$）。
- **为什么不能直接用精确的 $v_X$**：若 $\pi_1$ 是有限点集的经验测度且 $\rho$ 已知，前向跑流可精确复现 $\pi_1$ 中的点，但这是**完全过拟合数据**，无法产生新样本；必须用神经网络等**光滑函数近似** $v_X$，才能得到有泛化能力的光滑分布。
- **低维非参数估计**（式 (5)，Nadaraya–Watson 风格核估计）：
  $$v_{X,h}(z,t) = \mathbb{E}\!\left[\frac{X_1 - z}{1-t}\,\omega_h(X_t, z)\right],\qquad
  \omega_h(X_t,z) = \frac{\kappa_h(X_t,z)}{\mathbb{E}[\kappa_h(X_t,z)]},$$
  $\kappa_h$ 为带宽 $h$ 的核（取高斯 RBF $\kappa_h(x,z)=\exp(-\|x-z\|^2/2h^2)$）。$h\to 0^+$ 时在 $X_t$ 可达的点上收敛到 $v_X$，在不可达点上做外推；实践上它是一组"总指向 $\pi_1$ 支撑内某点"的线性函数的混合，因而表现良好。**玩具实验专用**，高维大规模问题用神经网络。

### 2.3 Algorithm 1：RectFlow、Reflow 与 Distillation

原文 Algorithm 1（Procedure $Z = \mathrm{RectFlow}((X_0, X_1))$）：

| 步骤 | 内容 |
|---|---|
| 输入 | 耦合 $(X_0,X_1)$ 的采样；速度模型 $v_\theta:\mathbb{R}^d\to\mathbb{R}^d$ |
| **Training** | $\hat\theta = \arg\min_\theta\ \mathbb{E}\big[\|X_1 - X_0 - v_\theta(tX_1 + (1-t)X_0,\ t)\|^2\big]$，$t\sim\mathrm{Uniform}([0,1])$ |
| **Sampling** | 从 $Z_0\sim\pi_0$（或后向从 $Z_1\sim\pi_1$）解 $dZ_t = v_{\hat\theta}(Z_t, t)\,dt$ |
| **Return** | $Z = \{Z_t : t\in[0,1]\}$ |
| **Reflow（可选）** | $Z^{k+1} = \mathrm{RectFlow}((Z^k_0, Z^k_1))$，初值 $(Z^0_0, Z^0_1)=(X_0, X_1)$ |
| **Distill（可选）** | 学网络 $\hat T$ 把 $k$-rectified flow 蒸馏成 $\hat T(Z^k_0)\approx Z^k_1$ |

- 记 $(Z_0,Z_1) = \mathrm{Rectify}((X_0,X_1))$ 为由 $(X_0,X_1)$ 导出的"整流耦合"：把任意耦合变成**确定性耦合**且凸输运代价不增（§2.4）。
- 递归施加 $Z^{k+1} = \mathrm{RectFlow}((Z^k_0, Z^k_1))$ 得到 $k$-rectified flow（$k$-RF）；$k=1,2,3$ 分别称 1-RF / 2-RF / 3-RF。
- **蒸馏**：取 $\hat T(z_0) = z_0 + v(z_0, 0)$，蒸馏 $Z^k$ 的损失是 $\mathbb{E}[\|(Z^k_1 - Z^k_0) - v(Z^k_0, 0)\|^2]$，即式 (1) 中 $t=0$ 的那一项。
- **蒸馏 ≠ 整流**（作者明确区分）：蒸馏试图**忠实近似**已有耦合 $(Z^k_0,Z^k_1)$；整流则产生一个**新的**、输运代价更低、路径更直的耦合 $(Z^{k+1}_0, Z^{k+1}_1)$。因此蒸馏只应在最后阶段为了单步快速推理时使用。
- 附录 Algorithm 2–4 给出 PyTorch 风格伪代码，训练核心一行：`Loss = (Model(t*x1+(1-t)*x0, t) - (x1-x0)).pow(2).mean()`；Reflow 循环为 `for k in 1..K: Model = Train(Coupling); Coupling = sample(Model, Data)`（用原 $X_0$ 样本 + 新模型重新采终点）。

### 2.4 直线度 $S(Z)$ 与理论结果

**"直"的定义**：流 $dZ_t = v(Z_t,t)dt$ 称为直（straight），若几乎必然有 $Z_t = tZ_1 + (1-t)Z_0,\ \forall t\in[0,1]$，等价于沿每条路径 $v(Z_t,t) = Z_1 - Z_0 = \text{常数}$（更准确说是**匀速直线**）。此时单个 Euler 步 $Z_1 = Z_0 + v(Z_0,0)$ 即精确终点，相当于单步模型。注意线性插值 $X$ 按定义是直的，但它不是（因果）流，没有对 $\pi_0,\pi_1$ 的双向访问就无法模拟。要让流变直并不平凡：若 $v$ 诱导直通量，它必须满足无粘 Burgers 方程

$$\partial_t v + (\partial_z v)\,v = 0 .$$

对任意连续可微过程 $Z=\{Z_t\}$，定义**直线度（straightness）**

$$S(Z) = \int_0^1 \mathbb{E}\Big[\big\|(Z_1 - Z_0) - \dot Z_t\big\|^2\Big]\,dt .
\tag{3}$$

$S(Z)=0$ 即完全笔直；$S(Z)$ 小意味着路径近乎笔直，可用很少的离散步数精确模拟。

**理论结果一览**（编号与原文一致；全部在"可整流（rectifiable）"假设下）：

| 结果 | 内容 | 解读 |
|---|---|---|
| Def 3.1 / 3.2 | $v_X(x,t)=\mathbb{E}[\dot X_t\mid X_t=x]$；若 $v_X$ 局部有界且积分方程 $Z_t = Z_0 + \int_0^t v_X(Z_s,s)ds$ 解存在唯一，则 $X$ 可整流，$Z$ 为其 rectified flow | 理论前提 |
| **Thm 3.3** | $\mathrm{Law}(Z_t) = \mathrm{Law}(X_t),\ \forall t\in[0,1]$ | 对**任意**插值过程的非线性 rectified flow 都成立；证明走连续性方程 $\dot\pi_t + \nabla\cdot(v^X_t \pi_t)=0$。注意整体轨迹的**联合分布**一般不同：$Z$ 把非因果、非马尔可夫的 $X$ "因果化、马尔可夫化、去随机化"，但保留所有时刻的边缘分布 |
| Def 3.4 | $(Z_0,Z_1)=\mathrm{Rectify}((X_0,X_1))$，$Z=\mathrm{RectFlow}((X_0,X_1))$ | 记号 |
| **Thm 3.5** | 对任意凸函数 $c:\mathbb{R}^d\to\mathbb{R}$，$\mathbb{E}[c(Z_1-Z_0)] \le \mathbb{E}[c(X_1-X_0)]$ | 对所有凸代价**同时**不增（Pareto 下降），不针对特定 $c$；证明是两次 Jensen。典型 $c(\cdot)=\|\cdot\|^\alpha,\ \alpha\ge 1$。$c=\|\cdot\|$ 时有几何证明（三角不等式 + 重新接线）。注：若 $X_t=\alpha_t X_1 + (1-\alpha_t)X_0$ 是**变速直线**（$\dot\alpha_t\ge 0$），则对凸且 $m$-齐次（$c(ax)=|a|^m c(x),\ m\in(0,1]$）的 $c$ 不等式仍成立 |
| **Thm 3.6** | $(X_0,X_1)$ 是直线耦合（straight coupling，即 $\mathrm{Rectify}$ 的不动点）$\iff$ 以下四条件等价：(1) 存在严格凸 $c$ 使 $\mathbb{E}[c(Z_1-Z_0)]=\mathbb{E}[c(X_1-X_0)]$；(2) $(X_0,X_1)=(Z_0,Z_1)$；(3) $X=Z$；(4) 线性插值路径不相交，即 $V((X_0,X_1))=0$，其中 $V((X_0,X_1)) := \int_0^1 \mathbb{E}\big[\|X_1-X_0-\mathbb{E}[X_1-X_0\mid X_t]\|^2\big]dt$（式 (12)） | "直 $\iff$ 线性插值路径不相交"；$V$ 可看作"交叉程度" |
| **Thm 3.7** | 设 $Z^k$ 为 $(X_0,X_1)$ 的第 $k$ 个 rectified flow 且每个 $(Z^k_0,Z^k_1)\ (k=0,\dots,K)$ 可整流，则 $\sum_{k=0}^{K}\big[S(Z^{k+1}) + V((Z^k_0,Z^k_1))\big] \le \mathbb{E}\big[\|X_1-X_0\|^2\big]$；故当 $\mathbb{E}\|X_1-X_0\|^2<+\infty$ 时 $\min_{k\le K}\big(S(Z^k)+V((Z^k_0,Z^k_1))\big) = O(1/K)$。§2.2 的**非正式**写法为 $\min_{k\in\{0\cdots K\}} S(Z^k) \le \mathbb{E}[\|X_1-X_0\|^2]/K$ | Reflow 以 $O(1/K)$ 直线化；证明：在 Thm 3.5 的证明中取 $c(x)=\|x\|^2$ 得 $\mathbb{E}\|X_1-X_0\|^2-\mathbb{E}\|Z_1-Z_0\|^2=S(Z)+V((X_0,X_1))$，对 $k$ 作望远镜求和（telescoping）（注：提取文本中式 (13) 的平方上标丢失，按上下文应为平方项） |
| **Thm 3.8** | 若可整流耦合 $(X_0,X_1)$ 对某严格凸 $c$ 是 $c$-最优，则它是直线耦合 | 直线性是 $c$-最优的**必要非充分**条件；$d\ge 2$ 时反向不成立（§3.4 正文）：不同 $c$ 一般不共享最优耦合，且 $\mathrm{Rectify}$ 不依赖具体 $c$；只有一维两者重合。文中附注：VP ODE/DDIM 给二次代价最优耦合的猜想 [30] 已被 [39, 78] 否定；[42] 证明把 $v$ 限制为梯度场 $v(x,t)=\nabla f(x,t)$ 时，二次代价最优耦合恰是 $\mathrm{Rectify}$ 的不动点 |
| Lemma 3.9 | $\mathbb{R}$ 上的耦合是直的 $\iff$ 确定且单调 | 一维特例 |
| **Thm 3.10** | 对 $\mathbb{R}$ 上任意 $\pi_0,\pi_1$，要么**不存在**直线耦合，要么**唯一**；若存在，则它确定、单调，且对所有使 $\min\mathbb{E}[c(X_1-X_0)]$ 存在且有限的凸 $c$ 同时最优（原文写 $c:\mathbb{R}^d\to[0,+\infty)$，应理解为 $\mathbb{R}\to[0,+\infty)$） | 一维直线耦合 $\equiv$ 单调耦合 $\equiv$ 联合最优 |

### 2.5 与 PF-ODE / DDIM 的关系：非线性扩展（式 (6)、Proposition 3.11）

**非线性扩展**：把线性插值 $X_t$ 换成任意连接 $X_0,X_1$ 的时间可微随机过程 $X=\{X_t:t\in[0,1]\}$，$\dot X_t$ 为其时间导数，定义

$$dZ_t = v_X(Z_t,t)\,dt,\quad Z_0=X_0,\qquad v_X(z,t)=\mathbb{E}[\dot X_t \mid X_t = z],$$

通过最小化

$$\min_v\ \int_0^1 \mathbb{E}\Big[w_t\big\|v(X_t,t) - \dot X_t\big\|^2\Big]\,dt
\tag{6}$$

估计，其中 $w_t:(0,1)\to(0,+\infty)$ 是正权重（默认 $w_t=1$）；取线性插值时 $\dot X_t=X_1-X_0$，式 (6) 退化为式 (1)。**代价**：Thm 3.3（边缘分布保持）仍成立，但若 $X$ 不直，则**不再保证凸输运代价下降，reflow 也不再直线化**。

**仿射族** $X_t = \alpha_t X_1 + \beta_t X_0$，要求 $\alpha_1=\beta_0=1,\ \alpha_0=\beta_1=0$，此时 $\dot X_t = \dot\alpha_t X_1 + \dot\beta_t X_0$：
- 若 $\beta_t = 1-\alpha_t$：路径是直线但**非匀速**，可视为典范情形 $X_t=tX_1+(1-t)X_0$ 把 $t$ 重参数化为 $\alpha_t$；
- 若 $\beta_t \ne 1-\alpha_t$：除特殊情形外路径不是直线。

**PF-ODE / DDIM 回顾与归位**：

- 去噪扩散学习 SDE $dU_t = b(U_t,t)\,dt + \sigma_t\,dW_t,\ U_0\sim\pi_0$（式 (14)），先加噪坍缩（多为 OU 过程）再学习其时间反演；等价训练目标形如式 (15)：$V_t=\alpha_t X_1+\beta_t\xi_t$，$Y_t = -\eta_t V_t - \frac{\sigma_t^2}{\beta_t}\xi_t$，$\alpha_t=\exp(\int_t^1\eta_s ds)$，$\beta_t^2=\int_t^1\exp(2\int_t^s\eta_r dr)\sigma_s^2 ds$（式 (16)）。
- 由 Fokker–Planck 性质可转成同边缘分布的 ODE（式 (17)）：$dZ_t = \tilde b(Z_t,t)\,dt$，$\tilde b(z,t)=\frac12(b(z,t)-\eta_t z)$，初值 $Z_0=U_0=\alpha_0X_1+\beta_0\xi_0$；等价于式 (18) 的回归目标 $\tilde Y_t = -\eta_t V_t - \frac{\sigma_t^2}{2\beta_t}\xi_t$（与式 (15) 只差第二项系数 $1/2$）。
- **VP ODE**：$\beta_t=\sqrt{1-\alpha_t^2}$；**sub-VP ODE**：$\beta_t=1-\alpha_t^2$；两者共享 $\alpha_t = \exp\big(-\tfrac14 a(1-t)^2 - \tfrac12 b(1-t)\big)$，默认 $a=19.9,\ b=0.1$（式 (7)(8)，使 $\alpha_t^2+\beta_t^2=1$，匹配 DDIM/DDPM 的连续时间极限），$\pi_0$ 取 $\mathcal{N}(0,I)$。
- **VE ODE**：$\alpha_t=1$，$\beta_t = \sigma_{\min}\sqrt{r^{2(1-t)}-1}$，$\sigma_{\min}=0.01$，$r$ 取使 $\sigma_{\max}:=r\sigma_{\min}$ 不小于训练数据点间最大欧氏距离；$X_0=X_1+\beta_0\xi\approx\sigma_{\max}\xi$，$\pi_0=\mathcal{N}(0,\sigma_{\max}^2 I)$。其 $X_t$ 路径确为直线（$\dot X_t=\dot\beta_t\xi$ 方向恒为 $\xi$），但同样非匀速。
- **Proposition 3.11**：所有 PF-ODE 变体都是式 (6) 在 $X_t=\alpha_t X_1+\beta_t\xi$（$\alpha_1=1,\ \beta_1=0,\ \xi\sim\mathcal{N}(0,I)$）下的特例。这里用 $\xi$ 替代 $X_0$，是因为 [73, 70, 23] 的 $\alpha_t,\beta_t$ 不满足边界条件 $\alpha_0=0,\ \beta_0=1$、于是 $X_0\ne\xi$；这些方法隐式定义 $X_0=\alpha_0 X_1+\beta_0\xi$，并用 $\alpha_0X_1\ll\beta_0\xi$ 近似为 $X_0\approx\beta_0\xi$，故 $\pi_0$ 被设为 $\mathcal{N}(0,\beta_0^2 I)$。证明核心是验证 $\dot X_t=\tilde Y_t$，用到 $\eta_t=-\dot\alpha_t/\alpha_t$ 与 $\sigma_t^2=2\beta_t^2(\dot\alpha_t/\alpha_t-\dot\beta_t/\beta_t)$。

**作者由此给出三条批评**（针对由 SDE 推导带来的设计约束）：

1. **路径不直**：$\beta_t$ 的取法使 VP/sub-VP ODE 轨迹一般弯曲，且 **reflow 也无法拉直**（Fig. 4）；应取 $\beta_t=1-\alpha_t$ 才有直线路径。
2. **速度不均匀**：指数型 $\alpha_t$ 是 OU 过程的产物，对 ODE 没有明显好处；$\alpha_t,\beta_t$ 在 $t\lessapprox 0.5$ 变化慢，流在前期慢、大部分更新集中在 $t\gtrapprox 0.5$（Fig. 5），使大步长下表现次优；把 $\alpha_t$ 换成线性的 $\alpha_t=t$ 可在保持同一连续时间轨迹的同时获得均匀速度（Fig. 5 末列）。
3. **初始分布限制不必要**：没有理由把 $\xi$ 限为 $\mathcal{N}(0,\beta_0^2 I)$，也没有理由不直接取 $\alpha_0=0,\beta_0=1$。

**四条结论**：① 学 ODE 可直接、独立进行，无需借助扩散/SDE；② 学到的 ODE 路径可由 $X_0,X_1$ 的任意光滑插值曲线指定；③ $\pi_0$ 可任取，与插值选择解耦；④ **推荐典范线性插值 $X_t=tX_1+(1-t)X_0$ 作为默认**（非线性插值仅在需要非欧几何结构或路径约束时有用，留作未来工作）。

### 2.6 玩具示例中的估计器与观察

- 玩具实验（Fig. 2–5、7）用式 (5) 的非参数估计器，并在一组样本上做 kNN 近似：$v_{X,h}(z,t)\approx \sum_{i\in\mathrm{knn}(z,m)}\frac{x_1^{(i)}-z}{1-t}\omega_h(x_t^{(i)},z) \big/ \sum_{i\in\mathrm{knn}(z,m)}\omega_h(x_t^{(i)},z)$；默认 $h=1,\ m=100$，结果对 $m,h$ 不敏感（Fig. 7）；默认 Euler、$N=100$ 步。
- 神经网络估计器（2 隐藏层 × 64 神经元）对分段线性插值轨迹拟合不完美；**增大 L2 正则提高平滑度有助于把流拉直**（额外于整流效应，Fig. 7）。
- Fig. 3(d)：直线度按式 (3) 经验估计、相对 $L_2$ 输运代价按"模拟所得 $(z_0,z_1)$ 的 $\|z_1-z_0\|^2$ 与离散 $L_2$ 最优分配之差"计算（$h=0.1$），二者都随 reflow 步数下降。作者警告：**该相对代价指标只适合低维**，高维下即使把 $v_X$ 换成随机神经网络它也几乎恒为零——正是这个误导性现象让 [30] 提出"DDIM 给出 $L_2$ 最优传输"的错误猜想。
- Fig. 5：1-RF 单 Euler 步生成的是 $\pi_1$ 的**均值**，$N=2$ 在玩具上已足够覆盖整个 $\pi_1$；VP/sub-VP ODE 前期慢、后期快。

---

## 3. 实验设置与关键结果

### 3.1 CIFAR-10 无条件生成（Table 1）

**设置**：$\pi_0=\mathcal{N}(0,I)$，$\pi_1=$ CIFAR-10（32×32）；网络用 [73] 的 DDPM++ U-Net，基线 (sub-)VP ODE 用**同一架构**；EMA 比 0.999999，Adam、lr $2\times10^{-4}$、dropout 0.15；默认 Euler 定步长 $1/N$ 解 $N$ 步，或 SciPy 的 RK45 自适应求解（容差参数与 [73] 相同）；指标 FID、IS、Recall [38]；**NFE = 推理时调用主网络的次数，对 ODE/SDE 模型等于离散步数 $N$**。

**Table 1(a)（DDPM++ 架构）**——括号内为 `+Distill`（蒸馏为单步模型）：

| 组 | 方法 | NFE | IS ↑ | FID ↓ | Recall ↑ |
|---|---|---|---|---|---|
| 单步（Euler, $N=1$） | 1-Rectified Flow | 1 | 1.13 (9.08) | 378 (6.18) | 0.0 (0.45) |
| | 2-Rectified Flow | 1 | 8.08 (9.01) | 12.21 (**4.85**) | 0.34 (0.50) |
| | 3-Rectified Flow | 1 | 8.47 (8.79) | 8.15 (5.21) | 0.41 (0.51) |
| | VP ODE [73] | 1 | 1.20 (8.73) | 451 (16.23) | 0.0 (0.29) |
| | sub-VP ODE [73] | 1 | 1.21 (8.80) | 451 (14.32) | 0.0 (0.35) |
| 全解（RK45, 自适应 $N$） | 1-Rectified Flow | **127** | 9.60 | **2.58** | **0.57** |
| | 2-Rectified Flow | 110 | 9.24 | 3.36 | 0.54 |
| | 3-Rectified Flow | 104 | 9.01 | 3.96 | 0.53 |
| | VP ODE [73] | 140 | 9.37 | 3.93 | 0.51 |
| | sub-VP ODE [73] | 146 | 9.46 | 3.16 | 0.55 |
| 全解 SDE（Euler, $N=2000$） | VP SDE [73] | 2000 | 9.58 | 2.55 | 0.58 |
| | sub-VP SDE [73] | 2000 | 9.56 | 2.61 | 0.58 |

**Table 1(b)（文献中其他架构，节选）**：

| 类别 | 方法 | NFE | IS | FID | Recall |
|---|---|---|---|---|---|
| GAN 单步 | SNGAN [52] | 1 | 8.22 | 21.7 | 0.44 |
| | StyleGAN2 [28] | 1 | 9.18 | 8.32 | 0.41 |
| | StyleGAN-XL [66] | 1 | − | 1.85 | 0.47 |
| | StyleGAN2 + ADA [28] | 1 | 9.40 | 2.92 | 0.49 |
| | StyleGAN2 + DiffAug [98] | 1 | 9.40 | 5.79 | 0.42 |
| | TransGAN + DiffAug [26] | 1 | 9.02 | 9.26 | 0.41 |
| GAN+U-Net 单步 | TDPM ($T=1$) [99] | 1 | 8.65 | 8.91 | 0.46 |
| | Denoising Diffusion GAN ($T=1$) [91] | 1 | 8.93 | 14.6 | 0.19 |
| ODE 单步 | DDIM Distillation [47] | 1 | 8.36 | 9.36 | 0.51 |
| | NCSN++ (VE ODE) [73] (+Distill) | 1 | 1.18 (2.57) | 461 (254) | 0.0 (0.0) |
| ODE 全解（RK45） | NCSN++ (VE ODE) [73] | 176 | 9.35 | 5.38 | 0.56 |
| SDE 全解 | DDPM [23] | 1000 | 9.46 | 3.21 | 0.57 |
| | NCSN++ (VE SDE) [73] | 2000 | 9.83 | 2.38 | 0.59 |

**解读**：

1. **全解（RK45）**：1-RF 的 FID **2.58**、Recall **0.57** 是所有 ODE 方法中最低/最高的；同样 RK45 下 reflow 后 NFE 更少（2-RF 110、3-RF 104 vs 1-RF 127、VP 140、sub-VP 146、VE 176）；质量与全解 (sub-)VP SDE（FID 2.55/2.61，Recall 0.58，但 NFE 2000）可比，而模拟成本低一个量级。注意：全解时 2-RF（3.36）/3-RF（3.96）的 FID 反而**差于** 1-RF（2.58），Recall 也略降（0.54/0.53）——reflow 是用"全解精度"换"路径直度 / 少步精度"。
2. **单步与蒸馏**：1-RF 不蒸馏单步 FID **378**、Recall 0.0（IS 1.13），与 VP/sub-VP ODE（451）同属"不可用"档；一次 reflow 后 2-RF 12.21/0.34、3-RF 8.15/0.41；蒸馏后 1-RF 6.18/0.45、**2-RF 4.85/0.50**、3-RF 5.21/0.51，大幅优于 VP ODE+蒸馏（16.23/0.29）与 sub-VP ODE+蒸馏（14.32/0.35）。
3. **与 GAN / 其他单步模型对比**：作者称蒸馏的 2-RF 以 FID **4.85** 击败已知最好的 U-Net 架构单步生成模型 TDPM（8.91）；2-RF（0.50）与 3-RF（0.51）的 Recall 超过最好的 GAN 结果 StyleGAN2+ADA（0.49）；引言处把结果概括为 CIFAR-10 单步 FID **4.85** / Recall **0.51**。同时作者提醒：GAN 结果经 ADA 等专门优化，而 rectified flow 是**朴素实现、无数据增强**，配合增强或与 GAN 类方法（TDPM、DDGAN）结合仍有提升空间。
4. **少步 vs 大步（Fig. 8）**：reflow 在小步区间（原文 "e.g. $N \lessapprox 80$"）显著改善 FID 与 Recall，但在**大步区间反而变差**，原因是 $v_X$ 估计误差的累积；每次 reflow 都带来可见提升（Fig. 8(b)）；蒸馏（Fig. 8(a) 中的星号，$k$-Distilled = 从 $k$-RF 蒸馏的单步模型）进一步提升 $N=1$。
5. **直线化的直接证据**：Fig. 9 显示 CIFAR-10 上 reflow 使直线度度量下降；Fig. 10（AFHQ Cat）与 Fig. 19（CIFAR-10）用终点外推 $\hat z^t_1 = z_t + (1-t)\,v(z_t,t)$：若轨迹是直线，沿同一路径改变 $t$ 时 $\hat z^t_1$ 应不变——2-RF 的 $\hat z^t_1$ 几乎与 $t$ 无关；1-RF 虽不直，但在很早（$t\approx 0.1$）就能外推出可辨认的清晰图像，而 sub-VP ODE 要到 $t\approx 0.6$。
6. **少步时的视觉退化**（Fig. 16）：1-RF 用 1、2、3 步只能生成**模糊**图像；2-RF 用 1、2、3 步即可生成清晰图像。
7. **高分辨率与潜空间**（附录定性）：1-RF 在 256×256 的 LSUN Bedroom、LSUN Church、CelebA-HQ、AFHQ Cat 上生成高质量结果（Fig. 11）；Fig. 12 用 1-RF 做图像编辑——把两张猫图上下拼接得非自然图像 $z_1$，反向解得潜码 $z_0$，再在 $\pi_0=\mathcal{N}(0,I)$ 下提高其似然（确定性 $z'_0=\alpha z_0,\ \alpha\in(0,1)$，或 Langevin $z'_0=\alpha z_0+\sqrt{1-\alpha^2}\xi$），前向解码得自然变体；Fig. 17–20：$\sqrt{\alpha}z_0+\sqrt{1-\alpha}z_1$ 的潜空间插值平滑，$N=1$ 时 2-RF 仍可给出可辨认的插值而 1-RF 不行，蒸馏单步模型也能连续插值，2-RF 单步反向编码 / 前向重建均可得到有意义结果。

### 3.2 域自适应（Table 2）

**设置**：域偏移下把新域（$\pi_0$）输运到训练域（$\pi_1$）——先把训练与测试数据映射到预训练模型**最后隐藏层**的潜表示，再在潜表示上构建 rectified flow（DDPM++ 架构）；推理用均匀离散的 100 步；评估指标为"在训练域训练的判别模型对迁移后测试数据的预测准确率"。数据：DomainNet（6 个域、345 类，取自 DomainBed [20]）、Office-Home（4 个域、65 类）。训练：AdamW、batch 16、50k 迭代、lr $10^{-4}$、weight decay 0.1、OneCycle 学习率调度。

**Table 2（准确率 %，越高越好）**：

| 数据集 | ERM | IRM | ARM | Mixup | MLDG | CORAL | **Ours** |
|---|---|---|---|---|---|---|---|
| OfficeHome | 66.5 ± 0.3 | 64.3 ± 2.2 | 64.8 ± 0.3 | 68.1 ± 0.3 | 66.8 ± 0.6 | 68.7 ± 0.3 | **69.2 ± 0.5** |
| DomainNet | 40.9 ± 0.1 | 33.9 ± 2.8 | 35.5 ± 0.2 | 39.2 ± 0.1 | 41.2 ± 0.1 | 41.5 ± 0.2 | 41.4 ± 0.1 |

**解读**：OfficeHome 上 69.2 比 CORAL（68.7）高 0.5、比 ERM（66.5）高 2.7；DomainNet 上 41.4 比 ERM 高 0.5、比 IRM 高 7.5，但比 CORAL（41.5）**低 0.1**。原文的表述是"在 DomainNet 与 OfficeHome 上达到 SOTA，与之前最好的 Deep CORAL 相比**更好或持平**（better or on par）"——严格读表，DomainNet 上是"持平略低"，不宜转述为全面超过（见 §3.5）。

### 3.3 无配对图像翻译（定性）

**方法**：无配对的两组图像集合 $\pi_0,\pi_1$。构造 rectified flow 即可完成翻译：**无需对抗优化，也无需循环一致性正则**（ODE 可逆性自动满足 cycle consistency）。作者强调目标不是把 $X_0\sim\pi_0$ 忠实输运到严格服从 $\pi_1$ 的 $X_1$，而是**转移风格同时保留主体身份**（例如人脸→猫脸要得到"像原人脸"的混合脸）。为此取特征映射 $h(x)$（表示待迁移的风格），$X_t=tX_1+(1-t)X_0$ 时 $H_t=h(X_t)$ 满足 $dH_t=\nabla h(X_t)^\top(X_1-X_0)dt$，于是改为

$$\min_v\ \int_0^1 \mathbb{E}\Big[\big\|\nabla h(X_t)^\top\big(X_1 - X_0 - v(X_t,t)\big)\big\|_2^2\Big]\,dt,\qquad X_t = tX_1 + (1-t)X_0 .
\tag{20}$$

实践中 $h(x)$ 取"区分两域的判别器"的潜表示（由 ImageNet 预训练模型微调得到）；直观上 $\nabla_x h(x)$ 像显著性分数，重加权坐标，使式 (20) 集中惩罚那些会让 $h$ 显著变化的误差。

**设置**：域对取自 AFHQ [9]（15,000 张 512×512；cat / dog / wild 各 5,000 张）、MetFace [28]（1,336 张 1024×1024 艺术人脸 PNG）、CelebA-HQ [27]（30,000 张 1024×1024）；每套随机取 80% 训练、20% 测试，并**统一 resize 到 512×512**；DDPM++ U-Net；AdamW（$\beta=(0.9,0.999)$）、weight decay 0.1、dropout 0.1、**batch 4、1,000 epochs**、EMA 系数 0.9999；学习率在 $\{5\times10^{-4}, 2\times10^{-4}, 5\times10^{-5}, 2\times10^{-5}, 5\times10^{-6}\}$ 上网格搜索、取训练损失最低者。

**结果（定性为主）**：Fig. 1、13–15、21；1-RF 用 $N=100$ 步可成功转移风格并生成高质量图（例如 cat → wild animals 能生成 fox、lion、tiger、cheetah 等多样动物脸）；**一步 reflow 后 2-RF 用单 Euler 步（$N=1$）即可给出好结果**（Fig. 14 对照 $N=1$ 与 $N=100$）。需注意：**原文没有给出图像翻译任务的 FID / IS 等量化数字**（表 1、表 2 之外无第三张表），结论只建立在样例图上。

### 3.4 复现配置速查（附录 A，与上面各节互补）

| 项 | 值 |
|---|---|
| CIFAR-10 生成 | DDPM++ U-Net；EMA 0.999999；Adam lr $2\times10^{-4}$；dropout 0.15 |
| Reflow | 先生成 **4M 对** $(z_0,z_1)$ 作为新数据集，再微调 $i$-RF 模型 **300,000 步**得到 $(i+1)$-RF |
| 少步蒸馏 | 从 $i$-RF 得 $k$ 步生成器时，微调中 $t$ 从 $\{0, 1/k, \dots, (k-1)/k\}$ 随机采样（而非 $[0,1]$ 均匀）；**$k=1$（单步蒸馏）时把 L2 损失换成 LPIPS 相似度** [96]（经验上更好） |
| 图像翻译 | 见 §3.3 配置；AFHQ / MetFace / CelebA-HQ |
| 域自适应 | AdamW、batch 16、50k 迭代、lr $10^{-4}$、wd 0.1、OneCycle；推理 100 步均匀离散 |
| 玩具 | 非参数 kNN 估计器 $h=1, m=100$（Fig. 3(d) 用 $h=0.1$）；Euler $N=100$；神经网络 2×64 |
| 算力 | 附录未报告 GPU 型号、训练时长与总计算量（精读文本中未见；如需引用请复核原文附录） |

### 3.5 核对说明（与 `reading_notes.md` 第 4 篇的差异）

- Table 1(a)/(b)、Table 2 的全部数字与正文表述已逐项回原文核对，笔记中的数字**无错误**；以下为三处**措辞精度**修订（以原文为准）：
  1. 笔记写"1-RF 蒸馏用 LPIPS"——原文是"蒸馏为 **$k=1$ 步**生成器时把 L2 换成 LPIPS"（适用于从任意 $i$-RF 蒸馏出的单步模型），并非只针对 1-RF；
  2. 笔记把 **Thm 3.7** 记为 $\min_{k\le K} S(Z^k) \le \mathbb{E}\|X_1-X_0\|^2/K$——这是 §2.2 的**非正式**表述；正式 Thm 3.7 是求和形式 $\sum_{k=0}^K [S(Z^{k+1})+V((Z^k_0,Z^k_1))] \le \mathbb{E}\|X_1-X_0\|^2$，推论为 $\min_{k\le K}(S(Z^k)+V((Z^k_0,Z^k_1))) = O(1/K)$，目标里多一个"路径交叉度"$V$ 项；
  3. 笔记写"一维直线耦合唯一且对所有凸 $c$ 同时最优"——Thm 3.10 原文是"要么**不存在**直线耦合，要么**唯一**"，即唯一性以存在为前提（存在时确定、单调、对所有凸 $c$ 联合最优）。
- 其余一致项：Fig. 8 的"$N \lessapprox 80$"（笔记写 $\lesssim 80$）语义相同；图像翻译"FID 文中未给出"经核对属实（全文仅 Table 1、Table 2 两张表）；DomainNet Ours 41.4 略低于 CORAL 41.5，原文自称"on par"。

---

## 4. 意义与局限

### 4.1 意义

1. **统一生成建模与域迁移**：同一个最小二乘目标、同一个 ODE 推断流程，只需把 $\pi_0$ 从高斯换成源域（或源域潜表示）。域迁移不再需要 CycleGAN 式的对抗损失与循环一致性项（ODE 可逆自动满足），扩散式图像翻译也不必借助 SDEdit 类加噪引导或双 PF-ODE 桥。
2. **把"扩散"与"去噪扩散的成功要素"解耦**：作者论证 rectified flow 只用 ODE 就取得可比或更好的结果，因此去噪扩散方法的成功**可能主要来自简单、稳定的优化式训练**（避免 GAN 的不稳定和逐案调参），而不是扩散噪声本身。原文据此给出 ODE 优于 SDE 的六点理由：概念简单与数值更快；时间可逆（前向/后向同样容易，SDE 时间反演理论上更重）；**潜空间**（ODE 耦合确定且低输运代价，是好的潜表示；DDPM/SDE 的耦合随机，对潜表示无用）；训练难度（同一架构下 ODE 与 SDE 损失只差目标量，[73] 设定下二者甚至只差线性重参数化）；表达力（任何 SDE 可转成同边缘分布的 ODE，故 ODE 表达力不弱；SDE 仅在需要更丰富时间相关结构时占优）；流形数据（神经网络漂移的 ODE 输出倾向落入光滑低维流形，SDE 需仔细退火噪声）。
3. **给出"为什么要直线"的完整理论链**：直线 $\iff$ 插值路径不相交（Thm 3.6）；整流对所有凸输运代价同时不增（Thm 3.5）；反复整流以 $O(1/K)$ 把直线度压到零（Thm 3.7）；直线不蕴含 $c$-最优但 $c$-最优必直线（Thm 3.8），所以**直线耦合比最优耦合"更容易找"**，而就快速推理而言所有直线耦合同样好（都能一步 Euler 模拟）。这把早期"找 OT 最优映射"的思路替换为"找直线耦合"的可行目标。
4. **把 PF-ODE / DDIM 收编为特例**：Proposition 3.11 说明 SDE-to-ODE 推导所附带的限制（球高斯初始分布、指数型 $\alpha_t$、$1-\alpha_t^2$ 型 $\beta_t$）并非必要；线性插值 + 任意 $\pi_0$ 才是推荐默认。这对后续 flow matching / rectified flow 系列工作（以及视频生成中的少步采样）是概念基础。
5. **一条通往单步模型的新路线**：reflow + 蒸馏避开了 GAN 的极小极大问题与似然方法的不可解性，给出可扩展的"少步/单步生成"配方（CIFAR-10 单步 FID 4.85 / Recall 0.50–0.51，超过同期 U-Net 单步生成器）。
6. **方法论上诚实**：作者主动指出相对 $L_2$ 输运代价指标在高维会退化到零、并据此纠正了文献中的错误猜想；把"整流"与"蒸馏"的适用阶段分开；承认与 GAN 的比较未用数据增强。

### 4.2 局限（作者自述 + 精读观察）

**作者明确承认的**：

1. **不宜做太多 reflow**：会累积 $v_X$ 的估计误差；大步数区间结果反而变差（Fig. 8），全解 RK45 下 2-RF/3-RF 的 FID 也低于 1-RF。
2. **直线耦合不是 $c$-最优**：高维（$d\ge 2$）下不同 $c$ 不共享最优耦合，$\mathrm{Rectify}$ 不依赖具体 $c$，因此递归整流**不保证**达到给定 $c$ 的最优耦合；要针对特定 $c$ 必须改造流程（把 $v$ 限制为梯度场的做法放在独立工作 [42]，本文未实现）。
3. **非线性扩展丧失两条保证**：一般插值曲线只保留边缘分布保持（Thm 3.3），不再保证凸代价下降与直线化。
4. **图像翻译以定性为主**：无 FID/IS 数字，缺客观量化；作者也说明任务目标是"风格迁移 + 保身份"，不是忠实输运。
5. **理论前提不弱**：需要可整流性（$v_X$ 局部有界、积分方程解存在唯一）；Thm 3.7 还要求 $\mathbb{E}\|X_1-X_0\|^2<+\infty$ 且每个 $(Z^k_0,Z^k_1)$ 可整流；$v_X$ 的正则性依赖 $X_0\mid X_1$ 的条件密度正且连续，否则可能不连续/病态（需加高斯平滑，但那就变成随机映射）；$\pi_1$ 为有限经验点集时精确 $v_X$ 完全过拟合，必须靠光滑近似。

**精读补充观察**：

6. **单步质量仍不及多步/SDE**：最好的单步结果 2-RF+蒸馏 FID 4.85，与全解 VP SDE（2.55）/1-RF（2.58）仍有明显差距；1-RF 不蒸馏单步 FID 378、Recall 0.0，说明"直"主要靠 reflow 与蒸馏获得。
7. **实验范围限于图像与潜变量分类特征**：CIFAR-10 32×32、256×256 高分辨率样例、AFHQ/MetFace/CelebA-HQ 512×512 翻译、以及图像分类器的最后隐层特征上的域自适应；**没有任何视频、音频或文本实验**，也**没有条件生成（类条件 / 文生图 / 文生视频）实验**。
8. **指标与实现局限**：高维下相对 $L_2$ 输运代价指标失效（作者自陈）；域自适应仅在潜表示上做且推理固定 100 步；Table 2 中 DomainNet 与 CORAL 持平略低；GAN 对比未用数据增强；单步蒸馏用 LPIPS 感知相似度损失替代 L2（原文引 [96]）。
9. **实际开销未报告**：附录未给出 GPU 型号/训练时长；reflow 需先推 4M 对样本再微调 300k 步，成本结构对资源受限场景需要单独评估（见 §5）。

---

## 5. 对 VideoQC 的启发

> **前提声明**：原文全部实验在图像（及潜变量）上，**没有任何视频实验**；以下均为把结论迁移到视频质量 / 偏好建模的**推断与建议**，凡属推断均标注「推断」。汇总笔记已给出 3 条（步数→质量解释、P3 无参考探针、P4 Best-of-N），这里扩写为可落到仓内对象的具体建议。

### 5.1 采样步数/NFE 必须进入元数据，并做「步数分层」的指标与阈值报告（T1/T2/T4/T6、P1、P3）

- **依据（原文事实）**：路径弯曲（$S(Z)$ 大）导致 ODE 离散化误差；1-RF 单步 FID 378 / Recall 0.0 → 蒸馏后 6.18 / 0.45；2-RF+蒸馏 4.85 / 0.50；1-RF 用 1–3 步图像**模糊**、2-RF 清晰（Fig. 16）；reflow 在 $N\lessapprox 80$ 改善、大步区间变差。
- **推断（视频）**：同一生成器减少 NFE 时，预期退化形态是**帧内模糊/高频伪影（T4.1 sharpness、T4.2 frozen_ratio）+ 帧间不连贯（T1.1 frame_ssim ↓、T1.2 flow_warp_error ↑）+ 运动幅度变小/缺细节（T6.1 flow_magnitude ↓）+ 主体细节漂移（T2.1 帧间 CLIP 相似度分布移动）**。这恰好与 dev10 的两个已知观测互相呼应：`T4.1 sharpness` 与人工 `visual_quality` **负相关（ρ=−0.466）**（噪声/压缩伪影会抬高 Laplacian 方差），`T2.1` 对 `subject_drift` 有区分力（原口径 AUC=0.875，v2 多标签口径 AUC=1.0）。因此"低步数"这个混淆因子会让 T4 和 T2 看起来互相矛盾——不能把 T4 当质量门禁，必须分层看。
- **建议 1**：`data/processed/clips.jsonl` 现有 `source_model`（如 `"ms"`）不足以区分步数；建议在 manifest 与 `ClipReport.meta` 中统一约定字段 `sampling: {nfe, solver, guidance, seed}`（VideoFeedback 无此信息时留 `null`，对自产候选必填）。P1 报告中按 `source_model` × `nfe` 分层给出 T1/T2/T4/T6 分布与 AUC/阈值敏感度——dev10 的 `T2.1 flag_below≈0.97`（v0.3，n=10 临时）只在 10 条上校准，若 60 条来自 10 个不同生成模型（README 称覆盖 10 个来源），不同模型的采样步数差异本身就可能移动帧间相似度，需检查阈值是否被来源构成驱动（**需在扩展标注后实测**）。
- **建议 2**：在 P1 报告里补一张「步数—各维度分」附录曲线（x 轴 NFE，y 轴 T1.1/T1.2/T2.1/T4.1/T6.1 的 mean±std），这是论文 Table 1 + Fig. 8 + Fig. 16 的直接类比；没有可控生成器时，退化为"按 `source_model` 分层的箱线图"。

### 5.2 P2 降质候选生成器：把「少步生成」作为独立降质轴（`videoqc/data/degrade.py`）

- 仓内 `DEGRADATIONS` 已预留 `"fewer_steps"`（注释写着"若保留生成配置：减少采样步数重生成（可选）"），当前全部 `TODO`。本文为该轴提供理论依据：**少步退化不是像素域的"模糊滤镜"，而是路径弯曲引起的 ODE 离散化误差**，因此它与 `"low_res"` / `"noise"` 等像素降质在 T4/T6 上会呈现不同特征签名（前者更可能在帧间运动与细节上同时退化，后者主要是帧内方差变化）。
- **建议 1**：实现 `"fewer_steps"` 时保留生成配置（prompt、seed、solver、原 NFE），为同一 seed 生成一组 $N\in\{1,2,4,8,20,50\}$ 的候选，**作为自动偏好对（低 NFE = loser，高 NFE = winner）**进入 P2 偏好数据；这样得到的偏好对天然对齐作者揭示的"直度—质量"关系，且不依赖人工标注。
- **建议 2**：标注规范（`docs/annotation_guide.md`）可增加一个**可选字段** `artifact_hint ∈ {few_step_blur, blurry, noisy, ...}`——若标注员能看到同 seed 不同步数候选，可直接标注"少步 vs 多步"哪条更好；但注意视频生成（如 Wan2.1-1.3B）在本地不一定可控步数（**需按实际接入的生成器确认**）。
- **建议 3**：降质候选命名/记录沿用 `clip_id` 派生（如 `原 id + "@nfe4"`），保证 P3 特征中能回查 `nfe`，避免 reward 学成"伪影检测器"。

### 5.3 P3 Reward（GBDT + Qwen-VL LoRA）：步数条件化与"步数代理"偏差检查

- **依据（原文事实）**：直线度与少步质量强相关；单步输出在低 NFE 下是"模糊图像"；蒸馏单步与全解仍有 FID 差距（4.85 vs 2.55–2.58）。**推断**：若 P2 训练数据里"低 NFE = 差"占主导，reward 可能把"步数"本身当成质量（学习到"锐利 / 细节多 = 好"的捷径），而这在真实偏好里不成立（高步数也会出糊/伪影，且 dev10 已显示 sharpness 与人工 `visual_quality` 负相关）。
- **建议 1**：GBDT 特征里除 T1–T7 的 `raw/normalized` 外，加入 `nfe_log = log2(nfe+1)` 与 **NFE × 维度**交叉项，或对每个维度做 **按 NFE 分箱的分位数归一化**（在 `configs/metrics.yaml` 里与现有区间/阈值并列管理，不破坏 `norm(...)` 逻辑）。这相当于把分布外（不同步数）的分数映射到可比尺度，呼应论文对所有凸代价"同时不降"的全局性思路。
- **建议 2**：做"步数代理"诊断——固定其它维度特征，只扰动 `nfe` 看 reward 是否单调上升；若单调，说明 reward 在学步数而不是质量。对照实验可用同 seed 不同 NFE 的候选对（来自 §5.2）：理想 reward 应给高 NFE 更高分，但**不能**对"高 NFE 但带压缩伪影/主体漂移"的候选也给高分。这正是 P3 校准里"误放率 / 误拒率"要覆盖的角落。
- **建议 3**：Qwen-VL LoRA（T3.2/T2 辅助）方面，v2 结论是"主体漂移交给 T2.1、8B 用于语义/闪烁/伪影判断"；若把 `nfe` 作为一个轻量结构化输入喂给 VLM rubric prompt（例如"本候选为 4 步采样的低步数结果，请重点检查时序连贯性与细节完整度"），需在 dev10 上验证是否提升 `subject_consistency`（当前 4B AUC 0.625 / 8B 0.500，均不可门禁）——**此条属推测，须实验验证**。

### 5.4 P4 Best-of-N：同 seed 跨 NFE 对照、两阶段筛选、一致性与多样性约束

- **依据（原文事实）**：不同 NFE 是同一生成过程的不同离散步数逼近，低 NFE 候选质量差且与高 NFE 候选"本应一致"；reflow 后的模型能让单步输出接近多步输出（Fig. 14、Fig. 18–20）；蒸馏单步潜空间可连续插值。
- **建议 1（少步粗筛 → 多步复核，两阶段）**：`videoqc/bon/select.py` 目前只有 `select_top_k` 与未实现的 `select_by_strategy`。建议在多策略里增加 `"two_stage"`：第一阶段用低成本评分（T1/T4/T6 像素域 + 轻量 T2.1，不做 VLM）对 $N_{\text{total}}$ 个候选粗筛出 top-$k$；第二阶段对 top-$k$ 用完整 pipeline（含 T3.2 VLM，或对同一 prompt 用更高 NFE 重新生成复核）重排。这与原文"直线路径允许粗时间离散化准确模拟、但大步区间会因 $v_X$ 估计误差变差"是同一逻辑：**粗筛可用，最终判定要细**。
- **建议 2（跨步数一致性惩罚）**：把"同一 seed、相邻 NFE 两个候选"成对送入评估，计算跨步数不一致度（例如帧级 SSIM / CLIP 特征距离的均值），作为选择目标中的正则项：$\text{score} = \text{reward} - \lambda \cdot \text{inconsistency} - \mu \cdot \text{divergence}$。前者防"选了锐利但少步伪影的候选"，后者（跨 seed 多样性）防 reward hacking 导致的模式塌缩。权重 $\lambda,\mu$ 需在 P4 小规模实验中扫。
- **建议 3（记录与可复现）**：Best-of-N 的每个候选记录 `seed`、`nfe`、`solver`；报告中给出"选出候选的 NFE 分布"，若集中到最高 NFE 且 reward 随 NFE 单调，应先排除 §5.3 的步数代理偏差再下结论。

### 5.5 「直线度」无参考探针：适用边界要写明（T1/T6 诊断）

- 汇总笔记提出用外推终点一致性 $\hat z_1 = z_t + (1-t)v(z_t,t)$ 随 $t$ 的变化衡量直线度（Fig. 10、Fig. 19 的思路）。这里必须明确：**该探针需要访问速度场 $v$ 与初始噪声 $z_0$**，而 VideoQC 的 P1 主评估是对任意来源视频做黑盒打分，拿不到生成器的 $v$。因此：
  - **可用场景**：只在我们自己能跑生成器的诊断实验（如 P2 的 `fewer_steps` 对照、P4 同 seed 候选、或未来若接入可控的 flow/diffusion 视频生成器）中计算 $S(Z)$ 的经验估计（式 (3) 的离散近似：$\frac1n\sum_i \big\|(z_1^{(i)}-z_0^{(i)}) - \dot z^{(i)}_t\big\|^2$ 在采样的 $t$ 上平均，或直接用 $\hat z_1^t$ 对 $t$ 的方差作为替代）——**推断**：可用来验证"少步候选的 $S(Z)$ 更高"，作为 §5.3 步数代理诊断的 ground truth；
  - **不可用场景**：VideoFeedback 等外部数据上的 T1/T6 退化归因，只能用黑盒代理——"同 prompt 多候选的帧间差异分布 / T6 光流模长 / T1.2 flow_warp_error"间接观测，结论要标注为相关性而非因果。
- 另一个诚实的边界：论文的 $O(1/K)$ 直线化保证（Thm 3.7）成立在可整流与平方可积前提下，**视频扩散/flow 模型的步数退化未必全来自"路径不直"**（还有文本条件强度、CFG、VAE 解码等），不要把论文结论套成"视频少步问题就是直线度问题"。

### 5.6 其他可迁移点（低优先级，按需取用）

1. **P3 校准的单调性类比**：Thm 3.10 的一维单调耦合"保序且唯一"与校准中常用的保序回归（isotonic / 单调映射把 reward 映射到人工分）思想同源；VideoQC 的 10 条人工初判若有"自动分更高但人工分更低"的逆序（如 sharpness 的负相关），可用单调性检验/保序校准替代线性缩放（**属类比，不是论文结论**）。
2. **T7 音画 / T5 OCR 的跨域构造**：若未来需要"无配对"构造降质域（如把视频风格化或把字幕文本扰动），rectified flow 的"无需 cycle consistency 的域迁移"给出一种直接用 ODE 可逆性保证双向一致性的构造方法；但原文只做了图像、且刻意不追求忠实输运，视频上需先验证时间一致性（**高不确定性，仅作长期备选**）。
3. **研究报告的写法借鉴**：论文把「理论保证（Thm 3.3/3.5/3.6/3.7）→ toy 可视化（Fig. 2–5）→ 主表（Table 1）→ 曲线（Fig. 8）→ 定性样例（Fig. 10、14、16）」分层给出，且主动报告反直觉结果（大步数变差、DomainNet 仅持平）。VideoQC 的 P1 报告已采用"观察 + 局限 + 待校准"的结构，可继续沿用：**每个结论标注 n、口径（v1/v2 多标签）、是否经人工确认**。

---

## 6. 参考资料

- **论文原文（arXiv:2209.03003）**：<https://arxiv.org/abs/2209.03003>（v1，2022-09-07；本地 PDF：`RectifiedFlow_2209.03003.pdf`）
- **本文引用的原文内编号**：式 (1)–(6)、(7)(8)、(9)–(20)；Algorithm 1（正文）与 Algorithm 2–4（附录）；Def 3.1/3.2/3.4；Thm 3.3/3.5/3.6/3.7/3.8/3.10；Lemma 3.9；Proposition 3.11；Table 1(a)(b)、Table 2；Fig. 1–21；附录 A（Additional Experiment Details）
- **原文内的关键外部引用**（仅列本文正文反复引用的）：DDPM [23]；Score SDE / PF-ODE [73]；DDIM [70]；Neural ODE [6]；CycleGAN [100]；DDIM Distillation [47]；TDPM [99]；StyleGAN2+ADA [28]；Deep CORAL [76]；LPIPS [96]；Kynkäänniemi et al. Recall [38]；rectified flow 与最优耦合的后续工作 [42]（Q. Liu, *On Rectified Flow and Optimal Coupling*, preprint 2022）；否定 DDIM 最优传输猜想的 [39, 78]
- **项目内相关文档**：
  - [`../reading_notes.md`](../reading_notes.md) 第 4 篇（第 128–158 行）：本篇的汇总笔记；同系列 [01 VBench](01_VBench.md)、[03 Flow Matching](03_Flow_Matching.md)、[05 DiT](05_DiT.md)
  - [`../metric_definitions.md`](../metric_definitions.md)：T1–T7 口径（T1 时序、T2 主体、T3 语义、T4 画质、T5 OCR、T6 运动、T7 音画）
  - [`../metric_glossary.md`](../metric_glossary.md)：FID / IS / FVD / CLIPSIM 等语料级指标与 VideoQC 实例级指标的边界
  - [`../../README.md`](../../README.md)：项目现状与 dev10 结论（T2.1 AUC、T3.1/T3.2 结果）
