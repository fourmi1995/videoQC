# Flow-GRPO：用在线强化学习训练 Flow Matching 模型

> 论文：*Flow-GRPO: Training Flow Matching Models via Online RL*
> arXiv:2505.05470v5（cs.CV，2025-10-27）· NeurIPS 2025（第 39 届 Conference on Neural Information Processing Systems）
> 机构：1 MMLab, CUHK · 2 Tsinghua University · 3 Kling Team, Kuaishou Technology · 4 Nanjing University · 5 Shanghai AI Laboratory
> 作者：Jie Liu（* 共同一作）、Gongye Liu（* 共同一作）、Jiajun Liang、Yangguang Li、Jiaheng Liu、Xintao Wang、Pengfei Wan、Di Zhang、Wanli Ouyang（† 通讯）
> 文件：`FlowGRPO_2505.05470.pdf`· 代码：<https://github.com/yifan123/flow_grpo>
> **单篇精读文档**，项目总览与其他论文笔记见 [reading_notes.md](../reading_notes.md)（第 7 篇）。
> 核对口径：公式编号按原文正文（Eq 1–9）与附录 A（Eq 10–29，Eq 29 与正文 Eq 9 同式重复）；实验数字均回到 Table 1–7、Figure 1/4/5/7/8/9/10/11/12 与 Appendix B–D 核对。原文内部不一致或未写明的项（Figure 2 的 KL 记号、FLUX.1-Dev 的 Fig 11 与 Table 7 数值差、Eq 9 的 Δt 符号、LoRA 注入模块/学习率等）已就地标注「需复核」。

---

## 1. 背景与问题

### 1.1 两个并行的进展 + 一个空位

- **Flow matching 已主导图像/视频生成**：凭借连续时间向量场回归与只需少量 ODE 步的确定性采样，Rectified Flow 系模型（SD3.5、FLUX.1、Kling、Wan、HunyuanVideo 等，原文 §2 引用 [4,5,24,25,26,27]）成为当前 SOTA 生成的主干；但它们在**复杂组合**（多物体、属性、关系）与**文字渲染**上仍弱。
- **在线 RL 已在 LLM 推理上验证有效**：PPO / 无价值网络的 GRPO（DeepSeek-R1、o1、DeepSeekMath [10,11,16]）显著提升推理能力。
- **空位**：此前 RL 多用于早期扩散模型（DDPO [12]），而对 flow 模型主要用离线 RL（Flow-DPO 等 [14,39]）；**在线 RL 如何用于 flow matching 基本未被探索**。GRPO 相比 PPO 去掉了价值网络，显存更省，因此本文选 GRPO。

### 1.2 为什么「照搬」不行：三个挑战

| 挑战 | 原文表述（§1、§4） | 后果 |
|---|---|---|
| ① 确定性 vs 探索 | flow 模型推理是确定性 ODE，除初始 seed 外无随机性；RL 需要随机采样来探索 | 探索不足，训练效率大幅下降（§5.3 噪声消融证实） |
| ② 重要性比 $r_t^i$ 算不出 | Eq 5 的 $\frac{p_\theta(x_{t-1}\mid x_t,c)}{p_{\theta_{\text{old}}}(x_{t-1}\mid x_t,c)}$ 需要 $p(x_{t-1}\mid x_t,c)$，确定性动力学下要算散度，计算昂贵 | 策略梯度无法直接落地 |
| ③ 在线采样贵 | 在线 RL 每轮都要采样；flow 尤其大模型需要很多去噪步，单样本成本高 | 图像/视频生成场景下在线 RL 不实用 |

### 1.3 两个关键策略与贡献（§1、§4）

1. **ODE→SDE**：把确定性 ODE 转成**在所有时间步边缘分布都与原模型等价**的 SDE，引入随机性，且使每步策略成为各向同性高斯，$r_t^i$ 与 KL 都有闭式。
2. **Denoising Reduction**：训练采样用 $T=10$ 步、推理仍用原始 $T=40$ 步，显著降低采样成本而不牺牲测试性能。
3. **KL 约束抑制 reward hacking**：KL 正则**不等价于早停**——带合适 KL 可在更长训练后达到无 KL 版本同等奖励，同时保住画质/多样性。

> 本文**只做 T2I**（组合生成 GenEval、文字渲染 OCR、人类偏好 PickScore），视频方向仅在 Limitation 中列为未来工作。

---

## 2. 核心方法

### 2.1 预备：Rectified Flow 与「去噪即 MDP」

**Flow Matching（§3，Eq 1–2）**：令 $x_0\sim\mathcal X_0$ 为数据样本、$x_1\sim\mathcal X_1$ 为噪声样本（原文约定：$t=0$ 是数据、$t=1$ 是噪声，去噪方向为 $t:1\to 0$），Rectified Flow 定义

$$x_t=(1-t)\,x_0+t\,x_1,\qquad t\in[0,1]\qquad\text{(Eq 1)}$$

模型回归速度场 $v_\theta(x_t,t)$，目标为

$$\mathcal L(\theta)=\mathbb E_{t,\,x_0\sim\mathcal X_0,\,x_1\sim\mathcal X_1}\big[\|v-v_\theta(x_t,t)\|^2\big],\qquad v=x_1-x_0\qquad\text{(Eq 2)}$$

**去噪作为 MDP（§3，沿用 DDPO [12] 的建模）**：五元组 $(\mathcal S,\mathcal A,\rho_0,P,R)$：

- 状态 $s_t\triangleq(c,\,t,\,x_t)$，$c$ 为文本 prompt；
- 动作 $a_t\triangleq x_{t-1}$（模型预测的下一步去噪样本）；
- 策略 $\pi(a_t\mid s_t)\triangleq p_\theta(x_{t-1}\mid x_t,c)$；
- 转移确定性：$P(s_{t+1}\mid s_t,a_t)\triangleq(\delta_c,\delta_{t-1},\delta_{x_{t-1}})$，$\delta_y$ 为以 $y$ 为中心的 Dirac 分布；
- 初始状态 $\rho_0(s_0)\triangleq\big(p(c),\,\delta_T,\,\mathcal N(0,I)\big)$（原文记号把初始状态写成 $s_0$ 而时间分量为 $\delta_T$，照录；按 Figure 2 轨迹为 $s_T\to\cdots\to s_1\to x_0$）；
- **奖励只在最后一步给**：$R(s_t,a_t)\triangleq r(x_0,c)$ 若 $t=0$，否则 $0$。

### 2.2 GRPO 目标与组内标准化优势（Eq 3–5）

带 KL 正则的 RL 目标（Eq 3）：

$$\max_\theta\ \mathbb E_{(s_0,a_0,\dots,s_T,a_T)\sim\pi_\theta}\Big[\sum_{t=0}^{T}\Big(R(s_t,a_t)-\beta\,D_{\mathrm{KL}}\big(\pi_\theta(\cdot\mid s_t)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid s_t)\big)\Big)\Big]$$

符号：$\beta$ 为 KL 系数（原文也算作「KL ratio」）；$\pi_{\mathrm{ref}}$ 为参考策略（预训练模型）。

**组内标准化优势（Eq 4）**：对同一 prompt $c$，策略采样 $G$ 个样本 $\{x_0^i\}_{i=1}^G$ 及其反向轨迹 $\{(x_T^i,\dots,x_0^i)\}_{i=1}^G$，第 $i$ 个样本的优势为

$$\hat A_t^i=\frac{R(x_0^i,c)-\mathrm{mean}\big(\{R(x_0^j,c)\}_{j=1}^G\big)}{\mathrm{std}\big(\{R(x_0^j,c)\}_{j=1}^G\big)}$$

注意：右侧与 $t$ 无关，原文仍写作 $\hat A_t^i$（同一组内所有时间步共用同一优势值）。

**Flow-GRPO 目标（Eq 5）**：

$$\mathcal J_{\text{Flow-GRPO}}(\theta)=\mathbb E_{c\sim\mathcal C,\ \{x^i\}\sim\pi_{\theta_{\text{old}}}(\cdot\mid c)}\,f(r,\hat A,\theta,\varepsilon,\beta)$$

$$f=\frac{1}{G}\sum_{i=1}^G\frac{1}{T}\sum_{t=0}^{T-1}\Big(\min\big(r_t^i(\theta)\hat A_t^i,\ \mathrm{clip}(r_t^i(\theta),1-\varepsilon,1+\varepsilon)\hat A_t^i\big)-\beta\,D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})\Big)$$

$$r_t^i(\theta)=\frac{p_\theta(x_{t-1}^i\mid x_t^i,c)}{p_{\theta_{\text{old}}}(x_{t-1}^i\mid x_t^i,c)}$$

要点：① 无价值网络，优势全靠**同 prompt 组内对比**；② 裁剪重要性比 + 对时间步取平均；③ 每步罚 `−β·KL(π_θ‖π_ref)`；④ 采样策略是「旧策略」$\pi_{\theta_{\text{old}}}$，在线更新。

> 需复核：Figure 2 的文本提取把 KL 项写成 $D_{\mathrm{KL}}(\pi_\theta\|\pi_{\theta_{\text{old}}})$ 样貌，与 Eq 5 的 $\pi_{\mathrm{ref}}$ 不一致；以正文 Eq 5 与 §4 闭式推导（对 $\pi_{\mathrm{ref}}$）为准，Figure 2 原图待复核。

### 2.3 从 ODE 到 SDE：为什么必须随机化、怎么等价（Eq 6–9，附录 A Eq 10–29）

**为什么**（§4）：Eq 5 的两项都依赖随机性——① $r_t^i$ 需要 $p(x_{t-1}\mid x_t,c)$，确定性动力学下只能靠散度估计（贵）；② RL 需要探索，§5.3 的噪声消融显示随机性降低会显著拖慢训练。

**等价的构造（附录 A）**：

1. 一般 SDE $dx_t=f_{\mathrm{SDE}}(x_t,t)\,dt+\sigma_t\,dw$（Eq 11），其边缘密度 $p_t(x)$ 服从 Fokker–Planck 方程（Eq 12）
   $$\partial_t p_t(x)=-\nabla\!\cdot\!\big[f_{\mathrm{SDE}}\,p_t(x)\big]+\tfrac12\nabla^2\big[\sigma_t^2 p_t(x)\big]$$
   而 ODE $dx_t=v_t\,dt$（Eq 6）对应的连续性方程为 $\partial_t p_t(x)=-\nabla\!\cdot\!\big[v_t(x,t)p_t(x)\big]$（Eq 13）。
2. 令两者相等（Eq 14），用 $\nabla^2[\sigma_t^2 p_t]=\sigma_t^2\nabla\!\cdot\!(p_t\nabla\log p_t)$（Eq 15）得前向 SDE 漂移 $f_{\mathrm{SDE}}=v_t+\frac{\sigma_t^2}{2}\nabla\log p_t(x)$（Eq 16–17）。
3. 按 Anderson / Song 等的「前向 $dx=f\,dt+g\,dw$ ⇒ 反向 $dx=[f-g^2\nabla\log p_t]dt+g\,dw$」（Eq 18–19）取 $g=\sigma_t$，得反向 SDE 一般式（Eq 21 = 正文 Eq 7）：
   $$dx_t=\Big(v_t(x_t)-\frac{\sigma_t^2}{2}\nabla\log p_t(x_t)\Big)dt+\sigma_t\,dw$$
4. **Rectified Flow 下 score 可由速度场解析表示**：对 $x_t=\alpha_t x_0+\beta_t x_1$（$\alpha_t=1-t,\ \beta_t=t$），条件分布 $p_{t\mid 0}=\mathcal N(x_t\mid\alpha_t x_0,\beta_t^2 I)$（Eq 22），$\nabla\log p_t(x)=-\frac1{\beta_t}\mathbb E[x_1\mid x_t]$（Eq 24）；再用 $v_t=\dot\alpha_t\mathbb E[x_0\mid x_t]+\dot\beta_t\mathbb E[x_1\mid x_t]$ 消去 $\mathbb E[x_1\mid x_t]$（Eq 25–26），解得（Eq 27）
   $$\nabla\log p_t(x)=-\frac{x}{t}-\frac{1-t}{t}v_t(x)$$
   （校验：$t\to1$ 时 $p_t\to\mathcal N(0,I)$，score $=-x$，与 Eq 27 一致。）
5. 代入得最终反向 SDE（Eq 28 = 正文 Eq 8）：
   $$dx_t=\Big[v_t(x_t)+\frac{\sigma_t^2}{2t}\big(x_t+(1-t)v_t(x_t)\big)\Big]dt+\sigma_t\,dw$$
6. Euler–Maruyama 离散（Eq 29 = 正文 Eq 9）：
   $$x_{t+\Delta t}=x_t+\Big[v_\theta(x_t,t)+\frac{\sigma_t^2}{2t}\big(x_t+(1-t)v_\theta(x_t,t)\big)\Big]\Delta t+\sigma_t\sqrt{\Delta t}\,\epsilon,\qquad \epsilon\sim\mathcal N(0,I)$$
   并取
   $$\sigma_t=a\sqrt{\frac{t}{1-t}}$$
   $a$ 为标量超参，控制噪声/探索强度（$t\to1$ 时发散，$t\to0$ 时趋 0）。$\epsilon$ 注入随机性。

> 需复核：Eq 9 只写 $t+\Delta t$，未显式说明去噪方向下 $\Delta t$ 的符号、离散步与 $t$ 的取点（原文附录 B.3 仅给出 $T=10$ 采样、$T=40$ 评估），具体实现需对照官方代码。

### 2.4 闭式 KL（Eq 9 之后）

由 Eq 9，$\pi_\theta(x_{t-1}\mid x_t,c)$ 是**各向同性高斯**（均值由 $v_\theta$ 决定、方差 $\sigma_t^2\Delta t\,I$），于是与 $\pi_{\mathrm{ref}}$ 的 KL 有闭式（原文未标 Eq 号，位于 Eq 9 后、§4 Denoising Reduction 前）：

$$D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})=\frac{\|x_{t+\Delta t,\theta}-x_{t+\Delta t,\mathrm{ref}}\|^2}{2\sigma_t^2\Delta t}=\frac{\Delta t}{2}\Big(\frac{\sigma_t(1-t)}{2t}+\frac{1}{\sigma_t}\Big)^2\big\|v_\theta(x_t,t)-v_{\mathrm{ref}}(x_t,t)\big\|^2$$

含义：KL 就是**同一 $(x_t,t)$ 处速度场之差的加权平方**，权重只依赖 $t$ 与 $a$；因此 KL 惩罚不需要额外网络、不需要采样参考轨迹，直接在速度场层面把策略拉向预训练模型。这也解释了为什么 `β` 能以「让训练全程 KL 小且近似恒定」的方式调（§5.3）。

### 2.5 Denoising Reduction（§4 末）

- 训练时**采样**用 $T=10$ 步；**推理/评估**仍用 SD3.5-M 原始默认 $T=40$ 步。
- 动机：在线 RL 每轮都要重新采样，少步即省时；作者发现大时间步数对「在线 RL 训练」并非必要。
- 副作用（附录 D，Fig 19）：$T=10/5$ 的 SDE 样本出现**色偏（color drift）与细节模糊**；40 步 ODE 与 40 步 SDE 视觉上不可区分。但低质样本**不拖慢、反而加速**优化——因为 Flow-GRPO 只用组内**相对偏好**，仍能提取有效奖励信号，而短轨迹显著省时。

### 2.6 训练设置与奖励函数（§5.1、附录 B.1–B.4）

**固定超参（附录 B.3）**：除 $\beta$ 外各任务统一——

| 项 | 取值 |
|---|---|
| 底座 | SD3.5-M（`stabilityai/stable-diffusion-3.5-medium`）+ LoRA（$\alpha=64$，$r=32$） |
| 采样/评估时间步 | 采样 $T=10$，评估 $T=40$ |
| 组大小 | $G=24$ |
| 噪声水平 | $a=0.7$（即 $\sigma_t=a\sqrt{t/(1-t)}$） |
| 图像分辨率 | 512 |
| KL 系数 $\beta$ | GenEval / 文字渲染 $0.04$；PickScore $0.01$ |
| 算力 | 24×NVIDIA A800 |
| 学习率 / batch size / 优化器 / LoRA 注入模块 | **原文未给出**（需复核原文附录或官方代码） |

**三类任务与奖励（§5.1）**：

| 任务 | 数据 | 奖励 |
|---|---|---|
| 组合生成（GenEval [17]） | 官方脚本按模板随机生成训练 prompt；测试集严格去重（只差物体顺序的 prompt 视为同一并移出训练集）；按底座初始准确率设 prompt 配比 Position : Counting : Attribute Binding : Colors : Two Objects : Single Object = **7 : 5 : 3 : 1 : 1 : 0** | 规则奖励：(1) Counting：$r=1-\lvert N_{\mathrm{gen}}-N_{\mathrm{ref}}\rvert/N_{\mathrm{ref}}$；(2) Position / Color：物体数量正确先给部分奖励，位置或颜色也正确时给余下部分 |
| 文字渲染 [8] | 模板 “A sign that says "text"”，GPT-4o 生成 **20K 训练 / 1K 测试** prompt | $r=\max(1-N_e/N_{\mathrm{ref}},0)$，$N_e$ 为渲染文本与目标文本的最小编辑距离，$N_{\mathrm{ref}}$ 为引号内字符数；该奖励同时作文本准确率指标 |
| 人类偏好（PickScore [19]） | 同 prompt 成对人工偏好训练出的打分模型 | 直接用 PickScore 作标量奖励 |

**Reward hacking 的检测口径（§5.2 末）**：在 **DrawBench [1]** 上算 4 个与任务无关的自动画质指标——Aesthetic Score [59]（CLIP 线性回归）、DeQA [60]（多模态 LLM 的 IQA 模型）、ImageReward [32]（通用 T2I 偏好奖励）、UnifiedReward [61]（统一多模态奖励，7B v1.5），另报 PickScore 本身作为偏好分。

---

## 3. 实验设置与关键结果

### 3.1 GenEval：组合生成（Table 1）

| 模型 | Overall | Single Obj. | Two Obj. | Counting | Colors | Position | Attr. Binding |
|---|---|---|---|---|---|---|---|
| SD3.5-M（底座） | 0.63 | 0.98 | 0.78 | 0.50 | 0.81 | 0.24 | 0.52 |
| **SD3.5-M + Flow-GRPO** | **0.95** | **1.00** | **0.99** | **0.95** | **0.92** | **0.99** | **0.86** |
| GPT-4o [18] | 0.84 | 0.99 | 0.92 | 0.85 | 0.92 | 0.75 | 0.61 |
| SANA-1.5 4.8B [70] | 0.81 | 0.99 | 0.93 | 0.86 | 0.84 | 0.59 | 0.65 |
| Janus-Pro-7B [69] | 0.80 | 0.99 | 0.89 | 0.59 | 0.90 | 0.79 | 0.66 |
| SD3.5-L [4] | 0.71 | 0.98 | 0.89 | 0.73 | 0.83 | 0.34 | 0.47 |
| DALL-E 3 [65] | 0.67 | 0.96 | 0.87 | 0.47 | 0.83 | 0.43 | 0.45 |
| FLUX.1 Dev [5] | 0.66 | 0.98 | 0.81 | 0.74 | 0.79 | 0.22 | 0.45 |

（其余 Diffusion/AR 基线：LDM 0.37、SD1.5 0.43、SD2.1 0.50、SD-XL 0.55、DALL-E 2 0.52、Show-o 0.53、Emu3-Gen 0.54、JanusFlow 0.63，见原文 Table 1。）

**解读**：提升最大的是最弱的 Position（0.24→0.99，+0.75）与 Counting（0.50→0.95，+0.45）、Attr. Binding（0.52→0.86，+0.34）；Overall 0.63→0.95 超过 GPT-4o 的 0.84 与 SANA-1.5 4.8B 的 0.81；底座原有强项 Colors 0.81→0.92、Single Obj. 0.98→1.00 也同步小幅提升。Figure 1(a) 显示训练全程稳步上升；Figure 3 为定性对比。

### 3.2 三任务主结果 × KL 有无（Table 2）

| 任务 / 设置 | 任务指标 | Aesthetic | DeQA | ImgRwd | PickScore(偏好) | UniRwd |
|---|---|---|---|---|---|---|
| SD3.5-M（底座，未训练） | GenEval 0.63 / OCR 0.59 / PickScore 21.72 | 5.39 | 4.07 | 0.87 | 22.34 | 3.33 |
| 组合生成 w/o KL | GenEval **0.95** | 4.93 | 2.77 | 0.44 | 21.16 | 2.94 |
| 组合生成 w/ KL | GenEval **0.95** | 5.25 | 4.01 | 1.03 | 22.37 | 3.51 |
| 文字渲染 w/o KL | OCR Acc. **0.93** | 5.13 | 3.66 | 0.58 | 21.79 | 3.15 |
| 文字渲染 w/ KL | OCR Acc. **0.92** | 5.32 | 4.06 | 0.95 | 22.44 | 3.42 |
| 人类偏好 w/o KL | PickScore **23.41** | 6.15 | 4.16 | 1.24 | 23.56 | 3.57 |
| 人类偏好 w/ KL | PickScore **23.31** | 5.92 | 4.22 | 1.28 | 23.53 | 3.66 |

（OCR 列：Table 2 里无 KL 0.93 略高于有 KL 0.92；摘要/引言采用 0.59→**92%** 的口径。PickScore 任务列的 21.72/23.41/23.31 是测试 prompt 上的任务奖励，Image Quality/Preference 两栏的 PickScore 是 DrawBench 上的评估分，二者口径不同。）

**解读**：

- **w/o KL 的代价在组合生成/文字渲染上很明显**：GenEval 任务虽同样 0.95，但 DeQA 4.07→**2.77**、ImageReward 0.87→**0.44**、Aesthetic 5.39→4.93、DrawBench 偏好 PickScore 22.34→21.16、UniRwd 3.33→2.94；OCR w/o KL 下 ImgRwd 0.87→0.58、DeQA 4.07→3.66。加上 KL 后 DeQA 4.01、ImgRwd 1.03（**高于底座**）、PickScore 22.37、UniRwd 3.51，任务指标不掉。
- **w/ KL 的代价是训练更久**（Figure 12：KL 拖慢早期训练，Figure 7(a) GenEval w/ KL 曲线到 5000 步）；且 KL **不等价于早停**——无 KL 版本的任务奖励持续更高但画质/多样性持续劣化，带 KL 可最终达到同等奖励并保住画质。
- **PickScore 任务的 hack 形态不同**：w/o KL 画质指标不降反升（Aesthetic 6.15 > 5.92、PickScore 偏好 23.56 > 23.53），但**视觉多样性塌缩**——输出收敛到单一风格、不同 seed 结果近乎相同（§5.3、Figure 6）。加 KL 后多样性恢复（Preference 23.53、UniRwd 3.66、DeQA 4.22）。

### 3.3 与其他对齐方法比较（Fig 4、Fig 8、Table 5–6）

- **对照方法**：SFT（组内选最高奖励样本微调）、Flow-RWR（组内 reward softmax 加权似然）、Flow-DPO（组内最高为 chosen、最低为 rejected 做 DPO）、各自离线/在线变体（**离线**用固定预训练模型采数；**在线**每 40 步更新采数模型）；另加 DDPO、ReFL、ORW。除更新规则外，每组图像与 Flow-GRPO 同组大小生成。
- **结果**：Flow-GRPO 一致显著优于全部基线（Figure 4 组合生成；Figure 8 人类偏好）。Flow-RWR 不涨（与 [12] 发现一致）；Online DPO 优于 Offline DPO（与 [15] 一致），但**在线 DPO 的 β 过小会导致训练塌缩**。
- **DDPO**（用本文 ODE→SDE 适配到 flow）：奖励上涨慢于 Flow-GRPO，后期**塌缩**；Flow-GRPO 稳定持续提升。
- **ReFL** [32]（可微奖励反传到随机晚时间步 $t\in[30,40]$）：GRPO 即使在奖励可微时也优于 ReFL，且**不要求奖励可微**（可直接用 VLM/规则作 reward）。
- **ORW** [35]（在线 RWR + Wasserstein-2 正则，$\beta=0.5,\alpha=1$，`steps_per_epoch` 从 20/40/100/400 选优）：

| Table | 方法 | Step 0 | 240 | 480 | 720 | 960 |
|---|---|---|---|---|---|---|
| 5（测试集奖励） | SD3.5-M + ORW | 28.79 | 29.05 | 29.15 | **27.58** | **23.05** |
| 5（测试集奖励） | SD3.5-M + Flow-GRPO | 28.79 | 29.10 | 29.17 | **29.51** | **29.89** |

| Table 6（50 条 DrawBench prompt × 64 张） | CLIP Score ↑ | Diversity Score ↑ |
|---|---|---|
| SD3.5-M | 27.99 | 0.96 |
| SD3.5-M + ORW | 28.40 | 0.97 |
| SD3.5-M + Flow-GRPO | **30.18** | **1.02** |

（ORW Table 5 数值 28.79 量级与其自报口径一致，原文照录；与 Table 2 的 PickScore 21.72 不同口径，不可直接比。）

### 3.4 消融（Figure 5、7、9、10）

| 消融 | 设置 | 结果（原文） |
|---|---|---|
| **Denoising Reduction**（Fig 7(a)、Fig 9） | 采数步数 40 → 10 | 三任务均 **>4× 加速**（40/10），**最终奖励不降**；GenEval 在 GPU Hours 轴上更快到 1.0 附近；OCR/PickScore 曲线（Fig 9）同结论。该消融**不带 KL**。 |
| | 40 → 5 | 不再稳定提速、有时反而更慢 → 最终选 10 |
| **噪声水平 $a$**（Fig 7(b)，OCR 任务） | $a=$ 0.1 / 0.4 / 0.7 / 1.0 | $a=0.1$ 探索不足、奖励升得慢；增大到 0.7 探索充分、升得最快；0.7→1.0 无额外收益；再大则画质劣化 → **零奖励、训练失败** |
| **组大小 $G$**（Fig 5，PickScore 任务） | $G=$ 24 / 12 / 6 | $G=24$ 全程稳定；$G=12$、$G=6$ 训练不稳并最终**塌缩**（优势估计不准、方差增大，与 [71,72] 现象一致） |
| **初始噪声**（Fig 10，附录 C.3） | 每个 rollout 用**不同**随机初始噪声 vs **相同**初始噪声 | 不同初始噪声持续获得更高奖励 |

### 3.5 泛化（Table 3、Table 4）

**T2I-CompBench++（Table 3，用 Table 1 同一个在 GenEval 数据上训练的模型；与 GenEval 风格差别很大的开放世界组合基准）**：

| 模型 | Color | Shape | Texture | 2D-Spatial | 3D-Spatial | Numeracy | Non-Spatial |
|---|---|---|---|---|---|---|---|
| SD3.5-M | 0.7994 | 0.5669 | 0.7338 | 0.2850 | 0.3739 | 0.5927 | 0.3146 |
| SD3.5-M + Flow-GRPO | **0.8379** | **0.6130** | 0.7236 | **0.5447** | **0.4471** | **0.6752** | **0.3195** |

解读：2D-Spatial +0.26、Numeracy +0.08、Shape +0.05、3D-Spatial +0.07 均涨；**Texture 0.7338→0.7236 小幅下降**（原文未解释）；Non-Spatial 基本持平（+0.005）。

**未见场景（Table 4）**：Unseen Objects = 训练 60 类物体、测 20 个未见类；Unseen Counting = 训练只渲染 2/3/4 个物体，测 5–6 个与 12 个。

| 模型 | Unseen Objects（Overall / Single / Two / Counting / Colors / Position / Attr.） | Unseen Counting 5–6 | Unseen Counting 12 |
|---|---|---|---|
| SD3.5-M | 0.64 / 0.96 / 0.73 / 0.53 / 0.87 / 0.26 / 0.47 | 0.13 | 0.02 |
| SD3.5-M + Flow-GRPO | **0.90 / 1.00 / 0.94 / 0.86 / 0.97 / 0.84 / 0.77** | **0.48** | **0.12** |

解读：未见物体上 Position 0.26→0.84、Attr. Binding 0.47→0.77 泛化明显；计数外推到 5–6 个 0.13→0.48，但外推到 12 个仅 0.02→0.12——**大幅外推仍弱**。

### 3.6 FLUX.1-Dev（Fig 11、Table 7，附录 C.4）

以 PickScore 为奖励在 FLUX.1-Dev 上跑 Flow-GRPO：Figure 11 报训练曲线 PickScore Eval **21.94 → 23.43**；Table 7 报 DrawBench 上：

| 模型 | Aesthetic | DeQA | ImageReward | PickScore | UnifiedReward |
|---|---|---|---|---|---|
| FLUX.1-Dev | 5.71 | 4.31 | 0.85 | 22.62 | 3.65 |
| FLUX.1-Dev + Flow-GRPO | 6.02 | 4.24 | 1.32 | 23.97 | 3.81 |

> 需复核：Fig 11 的 PickScore（21.94→23.43）与 Table 7 的 PickScore（22.62→23.97）起点与终点均不同，原文未说明两者口径差异（训练曲线实时评估 vs DrawBench 固定评测？）；DeQA 小幅下降 4.31→4.24。Quote 时勿混用两组数。

### 3.7 定性现象（Figure 6、13–19）

- Figure 6：w/o KL 出现两类假象——GenEval/OCR 的**画质劣化**、PickScore 的**多样性下降**；w/ KL 均被抑制。
- Figure 13–18：GenEval/OCR/PickScore 三任务训练过程中的样例演化（可视化统一用 40 步 ODE 采样）。
- Figure 19：40 步 ODE / 40 步 SDE 视觉不可区分；10/5 步 SDE 色偏、细节糊。

---

## 4. 意义与局限

### 4.1 意义

1. **把在线策略梯度 RL 落到 flow matching 的完整闭环**：ODE→SDE 一次解决「探索随机性」「$p(x_{t-1}\mid x_t)$ 可算」「KL 闭式」三个问题，且**不改模型结构、不重训底座**（对比并发工作 [56] 需预测速度的均值+方差并重训预训练模型）。
2. **Denoising Reduction 是工程上的关键发现**：online RL 的训练采样不必用满推理步数；训练 $T=10$ / 推理 $T=40$ 的「训推步数解耦」，让在线 RL 的采样成本降到可接受；且「低质样本仍可用于相对偏好优化」这一结论对任何做组内偏好/排序的场景都适用。
3. **KL 的可操作定位**：给出了闭式 KL（速度场差的加权平方），实证 KL 是**抑制 reward hacking 的有效手段而非等价于早停**；并给出调法——把 $\beta$ 调到让训练全程 KL「小且近似恒定」。
4. **对「不可微奖励」友好**：GRPO 只需要标量奖励，规则（GenEval 检测框计数/颜色/位置）、编辑距离（OCR）、VLM/偏好打分（PickScore）都能直接用；原文明确指出可直接用 VLM 作 reward，且 VLM 进步即「免费升级」。
5. **在线 > 离线的实证**：在组合生成与人类偏好两个任务上，在线版本的 GRPO/DPO 均优于对应离线版本（与 [15] 一致）；SFT/RWR/DPO/DDPO/ReFL/ORW 全部被超越或稳定性被压过。

### 4.2 局限

**作者自述（Limitations & Future Work，§6）**：

1. **仅 T2I**：方法有潜力用于视频生成（引 [25,27]），但未验证。
2. **奖励设计**：视频上简单的启发式规则（物体检测器/跟踪器作规则奖励）可鼓励物理真实与时序一致，但**需要更强的高级奖励模型**。
3. **多目标平衡**：视频需同时优化真实感（realism）、平滑（smoothness）、连贯（coherence），彼此竞争，平衡仍难、需仔细调参。
4. **规模化**：视频远比 T2I 耗资源，规模化需要更高效的数据采集与训练管线。
5. **Reward hacking 未根除**：KL 帮助显著但需更长训练，**某些 prompt 上仍偶发 reward hacking**。

**笔者补注（原文数据/表述暴露的限制，非作者原话）**：

- **只验证了 SD3.5-M（+FLUX.1-Dev）；LoRA-only**（$\alpha=64, r=32$），未验证全参微调/更大底座。
- 文字渲染 20K 训练 prompt、GenEval 按配比大规模生成 prompt——**数据量级远高于本地小数据集**，且规则奖励依赖「渲染文本可被 OCR 读出并算编辑距离」这一强假设。
- 提升强依赖组内对比：$G$ 小（12/6）就塌缩；$G$ 的探索上限、初始噪声多样性、$a$ 的探索强度都需要固定并报告。
- 泛化到远超训练分布的计数（12 个物体 0.02→0.12）仍很弱；T2I-CompBench++ 的 Texture 轻微回退。
- 算力 24×A800、训练小时级别到数千 GPU·h（Fig 7(a) 横轴至 4000 GPU 小时；Fig 12(a) GenEval 至 5000 步），个人本地设备（VideoQC 的 12GB 单卡假设）**不可复现在线 RL 训练生成模型**。

---

## 5. 对 VideoQC 的启发

> 前提：VideoQC 不训练图像/视频生成模型，而是做**本地视频质量评分 + 偏好 reward**：P2 偏好数据（60 条 VideoFeedback 子集，人工初判 10 条 v2 复评 usable 5 / bad 5）、P3 GBDT + Qwen-VL LoRA、P4 Best-of-N。已知 dev10：T2.1（CLIP ViT-B/32）`subject_drift` vs `usable` AUC=0.875；T3.1 CLIP-I 无效；T3.2 Qwen2.5-VL-3B 4-bit 不可靠（AUC=0.50），Qwen3-VL-4B/8B 明显改善（4B `prompt_alignment` AUC=1.0、`5000831` 检出、usable 无误杀，但主体一致性 AUC=0.625 仍弱）。因此不照搬 Eq 5 与 Eq 9，而迁移其**失败机理、度量口径与工程取舍**。

### 5.1 主题一：KL / 参考锚定与 reward hacking 的度量（→ P3、P4）

- **为什么必须设锚定**：原文最刺眼的数据是 w/o KL 的 GenEval 0.95 与底座/无 KL 版一致，但 DeQA 4.07→2.77、ImageReward 0.87→0.44；PickScore 任务 w/o KL 更「隐蔽」——Aesthetic 6.15、偏好 23.56 都高于 w/ KL，**所有自动指标都看不出坏，但多样性已塌缩**。映射到 VideoQC：**当 reward 与护栏指标来自同一族模型（都是 VLM/CLIP/偏好模型）时，指标会「共谋」而集体失真**；所以 T1（SSIM/flow warp/jitter/flicker）、T4（sharpness/frozen/exposure）、T6（光流）这类**异源像素域指标**必须独立于 T3.2 的 Qwen-VL rubric 单独留存并作为硬护栏，不能只看 Qwen-VL 给的总分。
- **落地为具体动作（P3：Qwen3-VL LoRA）**：
  1. 训练目标加 KL 代理。最贴近原文闭式 KL 的做法：对同一 prompt/同一帧组，约束 LoRA 适配后的输出分布（rubric 分 / evidence 文本的 token 对数似然）相对冻结底座（零初始化 LoRA，即 $\pi_{\mathrm{ref}}$）的偏移，权重 $\beta$ 网格扫。原文调法可借用：**把 $\beta$ 调到训练全程「KL 小且近似恒定」**——对应 VideoQC 可用 `mean |s_θ − s_ref|` 对 60 条固定子集（类比 DrawBench）监测，曲线漂移变大即加大 $\beta$。
  2. 固定「DrawBench 类比集」= 60 条 VideoFeedback 子集（或其中未参与训练的 hold-out），每轮在**相同采样条件**下报告：任务指标（dev10 与人工初判一致率 / 分标签 F1 / AUC）+ 七维分项（T1–T7）+ **多样性**（不同 seed/不同解码温度下的 rubric 分布方差、T3.2 文本输出多样性）。原文 Table 2 的结构就是「任务指标一栏 + 画质/偏好五栏」，VideoQC 可直接做成七维报告表。
  3. 警惕「指标全涨 = 安全」：PickScore 任务的 w/o KL 就是反例；因此需**人工抽检 10 条**作为最后一道异源验证，并保留 w/o KL 对照跑（对照用来验证护栏是否灵敏）。
  4. KL 的代价是**慢启动**（Fig 12）：前几百步一致率可能低于无 KL 版，不要过早掐掉；同时原文坦言 KL **不能根除** hack（某些 prompt 仍偶发）——P4 仍要保留人工/规则兜底。
- **落地为具体动作（P4：Best-of-N）**：BoN 是推理时选择，没有参数更新，**不会**发生「训练后策略漂移式」hack，但有同族的「选择偏差」——reward 单调最大化会系统性偏向 reward 高但在 T1/T4/T7 上差的候选（对应 w/o KL 的 GenEval 0.95 / DeQA 2.77）。故 P4 的排序应带**参考锚定**：用「与规则/像素域基线一致的阈值约束」替代训练时的 KL。

### 5.2 主题二：多奖励平衡——分层门槛 + 部分奖励（→ T1–T7、P2、P4）

- **原文明确表态**：视频需同时优化 realism / smoothness / coherence，物体检测器、跟踪器这类简单规则能「鼓励」物理真实与时序一致，但**不够**，需要更强的奖励模型（Limitations (1)(2)）。映射：VideoQC 的 T1 时序、T2 主体、T4 画质、T6 运动、T7 音画正是这些竞争维度；**不能用一个加权总分把它们混为一谈**。
- **借 GenEval 奖励的「部分奖励」结构**：原文 Position/Color 奖励是「物体数量正确先给部分分，位置/颜色也正确再给余下部分」。VideoQC 的 P2 标注 rubric 与 P3 目标可照此分层：
  - 第一层（硬门槛，先判失败）：T2.1 `subject_drift`、T4.2 `frozen_ratio`、T1.4 `flicker`、T3.2 `prompt_alignment≤2` 等 flag → 任一触发即标为坏样本，不给「部分偏好」；
  - 第二层（软打分）：在通过硬门槛的候选内，再按 T3 语义、T5 OCR、T6 运动、T7 音画细分打分；
  - 这样避免「GenEval 0.95 但 DeQA 2.77」式的总分掩盖维度崩塌。
- **分层加权 + 最低阈值**：P4 用「先过滤后排序」的两段式——T1/T2/T4/T7 各设最低阈值（阈值从 60 条 + 10 条人工校准，而不是拍脑袋），通过者再按 GBDT/Qwen-VL 总分排序；并画 **多维 Pareto 前沿**（如 T1 vs T4 vs T3）而不是只报 Top-1 总分。
- **T7（音画）与 T5（OCR）的空白提示**：原文明确指出「视频奖励不够」；VideoQC 60 条来自 VideoFeedback（多为无声/单模态），T7 目前只能是占位——若后续要做 T7，需专门的音画同步检测器/奖励（如 lip-sync、音轨-画面事件对齐），不能靠 T1–T6 代理。「检测器/跟踪器规则不够」也提醒：T6 光流模长 ≠ 运动自然，T1 时序平滑 ≠ 物理合理，规则类指标只能作护栏/特征，不能单独作 reward 主项。

### 5.3 主题三：步数偏差与两阶段筛选（→ P4、T1/T2/T4/T5）

- **原文事实**：训练 $T=10$ / 推理 $T=40$；10/5 步 SDE 有色偏（color drift）与细节模糊（App D, Fig 19）；但相对偏好仍可用、优化更快；再减到 5 步不更快。
- **映射到视频**：视频生成/重采样常见的少步解码会同时影响多处——色偏/曝光偏移 → 拉低 T4.3 exposure 与 T2.2/T3 颜色相关判定；细节糊 → 砸 T4.1 sharpness 与 **T5 OCR**（文字锐度下降使 OCR 编辑距离变大，T5 会系统性偏低）。因此：
  1. **步数必须作为元数据登记**（每候选记录 NFE、采样器、seed、帧数），与 VideoQC 的「reward 需要记录 NFE」（reading_notes 总览第 3 条）一致；
  2. **阈值不可跨步数复用**：T4 exposure / T4 sharpness / T5 OCR 的阈值应分步数档校准；GBDT 要把 NFE 当显式特征；
  3. **组内同条件**：原文 GRPO 组内标准化要求同一 prompt、同一噪声条件；P4 的候选组必须「同步数、同分辨率、同帧数」才可比——跨步数候选只做分层排序，不混在一张榜里；
  4. **两阶段筛选**：少步粗筛 + 全步复核（与 Rectified Flow 笔记、reading_notes 第 3 条一致）。原文「低质样本仍能提供有效相对信号」给出理论依据：粗筛不必用最贵指标；VideoQC 可先用廉价像素域 T1/T4/T6 粗筛掉明显坏片，再对幸存者跑 T3.2（Qwen3-VL-4B/8B 12 帧 3 采样，60 条要 40 分钟量级，成本高）——把昂贵 VLM 留给少数候选。
  5. **固定并报告 $a$、$G$、初始噪声、seed 数**：原文的噪声消融（$a=0.1$ vs 0.7 vs 1.0）与初始噪声消融（Fig 10）本质是「探索方差」的实验；P4 不做 RL，但「用多少个不同 seed / 多少个候选（$N$ 类比 $G$）」决定排序的统计可靠性——$N$ 太小则分差落在噪声里，**不能把 seed 方差当质量提升**。

### 5.4 补充：组内相对优势、$G$ 与在线迭代的其他迁移点

- **组内标准化优势（Eq 4）→ P2/P3 的配对统计**：原文的优势不含绝对值，只用同 prompt 组内 z-score；这意味着 **reward 的绝对尺度不重要，同 prompt 下的相对排序才重要**。VideoQC 只有 10 条人工初判时，P3 训练目标宜采用**同 prompt 两两比较 / 组内排序**（类似 DPO/GRPO 的相对信号，见 [06_Diffusion_DPO.md](06_Diffusion_DPO.md) §5.1），而非拟合绝对 1–5 分；GBDT 也宜用 pairwise 排序目标作补充。
- **$G=24$ vs 12 vs 6 的塌缩 → 组大小/候选数下限**：$G$ 小 → 优势估计方差大 → 训练崩。VideoQC 的组规模更小（60 条、10 条人工），在做任何「组内归一化」或 BoN 排序时，需用 bootstrap 估出「组内排序稳定所需的最小候选数 $N_{\min}$」，并把它作为 P4 默认 $N$ 的下限；低于下限只报分不排序。
- **在线 vs 离线（Fig 4/8）→ P2 数据刷新策略**：原文在线变体每 40 步更新采数模型，显著优于离线固定采数；RWR 不涨、DDPO 后期崩、在线 DPO 的 $\beta$ 过小会崩。映射到 P2：伪标注/偏好数据应**迭代刷新**（用更新中的评分器给 60 条重新配对、淘汰过时对），而不是一次性生成后冻结；同时 $\beta$ 类正则不要设得太小（原文警告「$\beta$ 过小导致 collapse」）。
- **VLM 可作 reward（无需可微）**：原文 §C.1 明确 GRPO 不要求奖励可微，可直接用 VLM 作 reward；VideoQC 的 T3.2（Qwen3-VL rubric）天然可作不可微 reward——但须配合 §5.1 的异源护栏（T1/T4/T6 + 人工抽检）防同源共谋。
- **算力现实**：原文 24×A800、数千 GPU·h（Fig 7(a) 4000 GPU 小时、Fig 12(a) 5000 步）。VideoQC 本地 12GB 单卡定位应是「**评测 + 推理时排序（P4 BoN）**」，而非复现「在线 RL 训练生成模型」；Flow-GRPO 的价值对 VideoQC 是**方法论与失败模式**，不是要实现的算法。

### 5.5 不应外推的内容（明确边界）

- 原文**未在视频上验证**：T1/T6/T7 等时序/音频维的 reward 设计与平衡在文中只是「未来工作」；
- 原文奖励全为**图像级**（检测器计数/颜色/位置、OCR 编辑距离、PickScore），对视频「瞬时质量 ≠ 序列质量」「某一帧违规」无对应实验；
- 原文数据量级（GenEval 配比生成、OCR 20K prompt）**远大于** VideoQC 的 60 条/10 条人工，任何「照搬超参（$G=24$、$a=0.7$、$\beta=0.04/0.01$、LoRA $r=32/\alpha=64$）」的尝试都不能假设同效，需在本地 hold-out 上重校准；
- Figure 6/19 的视觉结论（多样性塌缩、色偏）是定性示例，VideoQC 若引用应改为**可量化口径**（跨 seed rubric 方差、T4.3 exposure 漂移）后自行验证。

---

## 6. 参考资料

- 原文：[Flow-GRPO: Training Flow Matching Models via Online RL（arXiv:2505.05470v5）](https://arxiv.org/abs/2505.05470) · 文件 `FlowGRPO_2505.05470.pdf` · 代码：<https://github.com/yifan123/flow_grpo>
- 项目内汇总：[reading_notes.md](../reading_notes.md) 第 238–269 行（第 7 篇）· 项目 README：[README.md](../../README.md) · 同目录：[06_Diffusion_DPO.md](06_Diffusion_DPO.md)、[03_Flow_Matching.md](03_Flow_Matching.md)
- 原文引用的关键前置/并发工作（编号沿用原文参考文献）：
  - [2] Lipman et al., *Flow Matching for Generative Modeling*（arXiv:2210.02747）；[3] Liu et al., *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*（arXiv:2209.03003）
  - [4] Esser et al., *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*（SD3，ICML 2024）；[5] Black Forest Labs, *FLUX*（2024）
  - [16] Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*（GRPO 出处，arXiv:2402.03300）；[10] DeepSeek-R1（arXiv:2501.12948）
  - [12] Black et al., *Training Diffusion Models with Reinforcement Learning*（DDPO，arXiv:2305.13301）；[32] Xu et al., *ImageReward*（NeurIPS 2024，ReFL）
  - [14] Liu et al., *Improving Video Generation with Human Feedback*（Flow-DPO/RWR，arXiv:2501.13918）；[35] Fan et al., *Online Reward-Weighted Fine-Tuning of Flow Matching with Wasserstein Regularization*（ORW，ICLR 2025）；[39] Wallace et al., *Diffusion Model Alignment Using Direct Preference Optimization*（Diffusion-DPO，CVPR 2024）
  - [17] Ghosh et al., *GenEval: An Object-Focused Framework for Evaluating Text-to-Image Alignment*（NeurIPS 2023）；[6] Huang et al., *T2I-CompBench*（NeurIPS 2023）；[73] *T2I-CompBench++*（TPAMI 2025）
  - [19] Kirstain et al., *Pick-a-Pic*（NeurIPS 2023）；[1] Saharia et al., *Imagen / DrawBench*（NeurIPS 2022）；[8] Chen et al., *TextDiffuser*（NeurIPS 2023）
  - [59] LAION Aesthetics；[60] You et al., *DeQA*（arXiv:2501.11561）；[61] Wang et al., *UnifiedReward*（arXiv:2503.05236）
  - [23] Song et al., *Score-Based Generative Modeling through Stochastic Differential Equations*（ICLR 2021）；[28] Albergo et al., *Stochastic Interpolants*（arXiv:2303.08797）；[29] Domingo-Enrich et al., *Adjoint Matching*（arXiv:2409.08861）；[75] Anderson, *Reverse-Time Diffusion Equation Models*（1982）
  - 并发工作：[56] Sun et al., *F5R-TTS*（arXiv:2504.02407，对 TTS flow 模型用 GRPO，但通过预测速度均值+方差引入随机性、需重训）；[57] Kim et al., *Inference-Time Scaling for Flow Models via Stochastic Generation*（arXiv:2503.19385，推理时扩展）
