# VideoQC 论文知识点整理（9 篇）

> **来源**：`/Users/fourmi/Desktop/VideoQC_论文/`（7 篇 PDF）+ Qwen2.5-VL Technical Report（arXiv:2502.13923，补录）+ Qwen3-VL Technical Report（arXiv:2511.21631，补录）；均为全文提取 · **整理**：2026-12-20
> **读法**：每篇固定「背景 → 方法 → 结果数据 → 意义（含局限）→ 对 VideoQC 的启发」。数字均核对原文表格/正文；原文未给出的不补造。
> **单篇精读文档（独立成篇，含完整公式与实验表）**：[01 VBench](papers/01_VBench.md) · [02 VideoScore](papers/02_VideoScore.md) · [03 Flow Matching](papers/03_Flow_Matching.md) · [04 Rectified Flow](papers/04_Rectified_Flow.md) · [05 DiT](papers/05_DiT.md) · [06 Diffusion-DPO](papers/06_Diffusion_DPO.md) · [07 Flow-GRPO](papers/07_Flow_GRPO.md) · [08 Qwen2.5-VL](papers/08_Qwen2.5-VL.md) · [09 Qwen3-VL](papers/09_Qwen3-VL.md)
> **项目现状锚点**：VideoQC = 本地视频质量评分 + 偏好 reward（T1 时序 / T2 主体 / T3 语义 / T4 画质 / T5 OCR / T6 运动 / T7 音画）；VideoFeedback 60 条（Apache-2.0）+ 10 条人工初判；dev10：T2.1（CLIP ViT-B/32）subject_drift vs usable AUC=0.875，T3.1 CLIP-I 未检出语义缺失，T3.2（Qwen2.5-VL-3B 4-bit）AUC=0.50；后续 P2 偏好数据、P3 GBDT+LoRA、P4 Best-of-N。

## 0. 一页速览

| # | 论文（文件） | 一句话结论 | 对 VideoQC 最直接用在哪 |
|---|---|---|---|
| 1 | **VBench**（2311.17982） | 把视频生成质量拆成 16 个可解释维度，并逐维用人工偏好验证 | T1–T7 维度设计与人工对齐协议；防「静态视频刷高时序分」（配合 T6） |
| 2 | **VideoScore / VideoFeedback**（2406.15252） | 37.6K 条五维人工评分训练出与人类最相关的视频评价模型 | 我们的数据源；回归头、标注规范、Best-of-N 条件收益、IAA 风险 |
| 3 | **Flow Matching**（2210.02747） | 用条件向量场回归做无模拟、无偏的 CNF 训练 | 解释采样步数→画质/时序退化；reward 需记录 NFE |
| 4 | **Rectified Flow**（2209.03003） | 学习直线 ODE 输运，可 reflow 直线化→少步/单步生成 | 少步退化来自路径弯曲（直线度 S(Z)）；P4 少步粗筛+多步复核 |
| 5 | **DiT**（2212.09748） | 用 Transformer 替换 U-Net；Gflops 而非参数量决定 FID | 容量轴用有效算力；条件注入与 CFG 的保真度/多样性权衡类比 reward 过优化 |
| 6 | **Diffusion-DPO**（2311.12908） | 把 DPO 推到扩散模型，离线偏好优化且推理成本不变 | P3 的 pairwise loss、β/KL 正则、多维权衡、BoN 饱和与 SFT 风险 |
| 7 | **Flow-GRPO**（2505.05470） | 首个 flow matching 在线 RL（ODE→SDE + GRPO），KL 抑制 reward hacking | P4 reward hacking 度量与控制；多奖励平衡；步数偏差 |
| 8 | **Qwen2.5-VL 技术报告**（2502.13923） | 原生动态分辨率 ViT + 绝对时间 MRoPE，支持长视频与秒级定位；3B/7B/72B | T3.2 所用 VLM 的架构与训练配方；8 帧 dev 协议 vs 报告 768 帧/24,576 token；为何需视频偏好对齐 |
| 9 | **Qwen3-VL 技术报告**（2511.21631） | 交错 MRoPE + DeepStack + 文本时间戳 + 原生 256K 上下文；2B/4B/8B/32B 稠密 + 30B-A3B/235B-A22B MoE | 12GB 下 4B/8B 是 T3.2 直接升级候选（8B Video-MME 71.4 vs 3B 61.5）；思考/非思考双版本与 RL 配方 |

**建议阅读顺序**（从生成到评测再到对齐）：Flow Matching → Rectified Flow → DiT → VBench → VideoScore → Qwen2.5-VL → Qwen3-VL → Diffusion-DPO → Flow-GRPO。

---

## 1. VBench: Comprehensive Benchmark Suite for Video Generative Models

> 文件：`VBench_2311.17982.pdf` · arXiv:2311.17982（2023）

### 背景
视频生成模型迭代快，但常用指标 IS / FID / FVD / CLIPSIM 与人类判断不一致；传统 VQA 面向真实视频，忽略生成视频特有伪影；单一分数既掩盖模型强弱项，也无法指导数据/架构选择。VBench 要回答：如何把「视频生成质量」拆成层级化、去耦合的多维分数，并**逐维证明与人类感知对齐**。

### 方法
- **两级维度、共 16 维**：
  - **Video Quality**（不看文本）：Temporal Quality 5 项——Subject Consistency（DINO 跨帧特征相似）、Background Consistency（CLIP 跨帧）、Temporal Flickering（静态帧间 MAE 归一化 `(255 - S_flicker)/255`）、Motion Smoothness（丢奇帧后插帧重建 MAE）、Dynamic Degree（RAFT 光流幅度）；Frame-Wise Quality 2 项——Aesthetic Quality（LAION predictor）、Imaging Quality（MUSIQ/SPAQ）。
  - **Video-Condition Consistency**：Semantics 6 项——Object Class、Multiple Objects（GRiT）、Human Action（UMT）、Color（GRiT 颜色描述）、Spatial Relationship（规则匹配）、Scene（Tag2Text）；Style 2 项——Appearance Style（CLIP）、Temporal Style（ViCLIP）；再加 Overall Consistency（ViCLIP）。
- **Prompt Suite**：每维约 100 条专属 prompt；另从 800 条人工 prompt 清洗为 8 类内容（Animal / Architecture / Food / Human / Lifestyle / Plant / Scenery / Vehicles）各 100 条。
- **评测归一**：每个维度设 Empirical Max（WebVid-10M 检索片段）、Empirical Min（高斯噪声/帧拼接等）、WebVid-Avg 三个参考，将各维映射到可比的 0–1 区间。
- **人类对齐验证**：4 个模型（LaVie、ModelScope、VideoCrafter、CogVideo）各生成视频，每 prompt 5 组、组内 6 个两两配对；标注员只看**当前维度**、忽略其他维度质量；算模型胜率与 VBench 分数的 Spearman ρ。标注质检：每维独立说明 → 60 条预标注逐条纠错 → 修订说明 → 60 条一包、随机 20% 自查（误差率 >10% 整包重标）→ 作者复查。

### 结果数据
- 规模：16 维 × 约 100 prompt/维；8×100 条内容 prompt；4 个模型（§3、§4）。
- **Table 1（部分）**：LaVie Subject Consistency 91.41%、Background Consistency 97.47%、Motion Smoothness 96.38%、Dynamic Degree 49.72%；VideoCrafter Dynamic Degree 89.72% 但 Motion Smoothness 91.79%；CogVideo Imaging Quality 41.03%（LaVie 61.90%）；Multiple Objects LaVie 33.32% vs CogVideo 18.11%；Overall Consistency CogVideo 7.70%（Empirical Max 36.40%）。
- **Fig. 5 逐维 Spearman ρ**：Temporal Flickering **0.9980**、Appearance Style **0.9965**、Aesthetic Quality 0.9865、Dynamic Degree 0.8209、Object Class 0.8037、**Color 0.6073（最低）**、Subject Consistency 0.9651、Background Consistency 0.9480。
- 例：LaVie Subject Consistency 的 VBench 胜率/人类胜率 = 67.87% / 69.95%。
- 附录 I.2：用 30,000 条 instruction pairs 微调 VideoChat-embed（3 epoch、lr 2e-5、batch 64，8×A100-80GB 约 1 小时）。

### 意义（含局限）
- 首次把视频生成评测做成**可解释、逐维对齐人类**的基准；揭示「时序一致性 vs 动态度」的取舍——**静态视频可在时序维度作弊拿高分**；T2V 在多物体/空间关系上明显弱于 T2I；Human 类别数据占比高但表现最差。
- 局限：作者提到将扩展更多模型与 I2V 任务，未评估安全/公平维度；Color（ρ=0.6073）、Object Class（0.8037）、Dynamic Degree（0.8209）等维度对齐偏弱，是自报数据中可见的薄弱点。

### 对 VideoQC 的启发
1. **维度分工**：T1 时序可参考其「主体/背景/闪烁/平滑/运动」拆法；VBench 主体用 DINO、背景用 CLIP——VideoQC 当前 T2.1 与 T3.1 都用 CLIP ViT-B/32，主体与背景会共线，后续可补 DINO 特征并在 P3 中让 T1/T2 特征独立入模。
2. **防静态作弊**：VideoQC 的 T1 与 T6（flow_magnitude）需联动约束（T6 过低时惩罚/联合建模），避免 reward 被静止视频刷高——这与我们 dev10 中 `frozen`/低运动样本的观察一致。
3. **人工对齐协议**：10 条人工初判可先照搬「逐维单独标注、只关注该维」+「60 条预标注校准包」规则；后续扩标按维度分别算胜率/Spearman ρ，而不是只算总分相关。
4. **量纲锚定**：VBench 用 Empirical Min/Max 做跨维归一化；VideoQC 合成 reward 前可给 T1–T7 设经验上下界/锚点样本，避免不同维度量纲不同导致加权失真。

---

## 2. VideoScore / VideoFeedback: Building Automatic Metrics to Simulate Fine-grained Human Feedback for Video Generation

> 文件：`VideoScore_2406.15252.pdf` · EMNLP 2024 · arXiv:2406.15252

### 背景
T2V 模型爆发，但自动指标落后：FVD/IS 等分布指标不能评价单个输出；CLIP/DINO/BRISQUE 只覆盖视觉质量或文本对齐单一面向，缺运动平滑、事实一致性；T2VQA/FastVQA/DOVER 只给单一 MOS；GPT-4o、Gemini-1.5 直接提示打分与人类相关性仍低；VBench 的 DINO/光流类指标对人类相关性也偏低（多数模型 subject/background consistency 超 97%，存在明显高估）。根因是缺少大规模**人工分项标注数据**。

### 方法
- **数据集 VideoFeedback**：从 VidProM 的 1.04M prompt 经长度（5–100 词）与 NSFW 过滤、下采样到 44.5K（实际生成 31.6K）；用 11 个 T2V 模型（Pika、Text2Video-Zero、VideoCrafter2、ModelScope、LaVie-base、AnimateDiff、LVDM、Hotshot-XL、ZeroScope-576w、Fast-SVD、SoRA-Clip）产出 33.6K 视频（统一 8fps、裁水印）；再补 4K 真实视频（DiDeMo 2k、Panda70M 2k，各维直接 4 分）→ **37.6K** 条评分视频。
- **五个评价维度**（1 Bad – 4 Perfect）：Visual Quality (VQ)、Temporal Consistency (TC)、Dynamic Degree (DD)、Text-to-Video Alignment (TVA)、Factual Consistency (FC)；先标 1–3，4 分由复审给出；每维附错误检查清单（Table 9）。
- **标注**：20 名专家，人均 1K–2K 条，历时约 4 周；试标算 IAA（Match Ratio、Fleiss' κ、Krippendorff's α），随机抽检纠偏。
- **模型 VideoScore**：基座 Mantis-Idefics2-8B（最多 128 帧、原生分辨率），在 VideoFeedback-train 微调；两种打分头——**generative**（输出文本用正则抽分数）与 **regression**（LM head 换线性层输出 5 个 logits，MSE 损失）；lr 1e-5、1 epoch、8×A100-80G 约 6 小时。
- **评测**：VideoFeedback-test（760 条 = 680 标注 + 80 增强）与 EvalCrafter（2,541 视频、5 模型，3 位标注者均分归一化）用 Spearman ρ；GenAI-Bench 与 VBench 5 个方面用 pairwise 准确率。

### 结果数据
- 规模：37.6K 评分视频（33.6K 生成 + 4K 真实）、11 个生成模型、20 名标注员、760 条测试（Table 1、§3）。
- **Table 4（VideoFeedback-test，Spearman ρ）**：VideoScore(gen) 五维 VQ 86.2 / TC 80.3 / DD 77.6 / TVA 59.4 / FC 82.1，平均 **77.1**；VideoScore(reg) 平均 **75.7**（VQ 84.7、TC 81.5、DD 68.4、TVA 59.5、FC 84.6）；GPT-4o 平均 23.0、Gemini-1.5-Flash 20.8；CLIP-sim 8.9、SSIM-sim 13.4。
- **Table 5（pairwise 准确率）**：GenAI-Bench 上 VideoScore(reg) **78.5** vs Gemini-1.5-Flash 67.1（gen 版仅 59.0）；VBench 5 方面 reg 均值 72.1（Technical Quality 78.2、Subject Consistency 71.5、Dynamic Degree 68.0、Motion Smoothness 74.0、Overall Consistency 69.0），其中 DD 一项被 SSIM-dyn 反超（84.2，Δ −16.2）。
- **Table 6（EvalCrafter）**：reg 版 Visual 42.4 / Temporal 51.3 / Text Align 59.5（TVA +4.4）；但 Visual、Temporal 分别低于官方指标 55.4、56.7（Δ −13.1、−5.4）。
- **Table 7（消融）**：Mantis-Idefics2-8B+regression 四基准均值 69.6，高于 Idefics2-8B(gen) 47.5、Mantis(gen) 55.6、Idefics2-8B(reg) 57.5、VideoLLaVA-7B(gen) 42.7。
- **Table 8（Best-of-5，700 prompts）**：HotShot-XL 46.83→69.52、LaVie 66.99→69.86、ZeroScope 50.39→59.12；但 **AnimateDiff 72.79→70.83、VideoCrafter2 61.23→60.77 反而下降**。
- **Table 3（IAA）**：Trial 2（100 条）DD 的 Match Ratio 0.913，但 VQ 的 Fleiss' κ 仅 0.088、FC 为 −0.089。

### 意义（含局限）
- 首次用 37.6K 级多维度人工评分训练出与人类高度相关的视频评价模型，并明确将其定位为 RLHF / 偏好优化的「人类反馈模拟器」。
- 局限/边界：作者自述标注仍含错误、IAA 仅基于少量试标、模型仍会给出不符预期的分数；跨数据集泛化有限（EvalCrafter 的 Visual/Temporal 不如专用指标）、DD 被 SSIM-dyn 反超、Best-of-5 并非对每个模型都提升（Table 5/6/8）；生成式与回归式互有胜负（Table 4/7：VideoFeedback 上 gen 77.1 > reg 75.7，但 GenAI-Bench 上 reg 78.5 > gen 59.0）。

### 对 VideoQC 的启发
1. **回归头 vs 文本解析**：generative 在 GenAI-Bench 只有 59.0 而 regression 78.5；VideoQC 的 T3.2 Qwen2.5-VL 目前靠文本 JSON 解析分数，低比特量化下波动大（dev10 几乎全 1/5），后续应尝试回归头/期望分，并记录生成式一致性。
2. **纯 CLIP/像素特征只能作弱特征**：Table 4 中 CLIP-sim 在 TC 29.1 但对 DD 为 −34.4、TVA 仅 2.0；SSIM-dyn 在 DD 31.5 但其余维度多负相关。这验证了 VideoQC 把 T2.1/T3.1 当 GBDT 弱特征、而非单独门禁的路线（dev10 T2.1 AUC 0.875、T3.1 失败）。
3. **Best-of-N 收益是条件性的**：Best-of-5 有升有降，且用五维简单平均；P4 必须复现「多采样 + reward 选优」的小规模校核，并比较等权 vs 按 T1–T7 加权/最低维度阈值。
4. **标注与 IAA**：20 人、760 条测试、60 条/包 20% 抽检、κ 约 0.4–0.5 才敢扩标；VideoQC 现有 10 条只够冒烟，60 条子集可作首个校准包，扩标前必须做预标注纠错与抽检。

---

## 3. Flow Matching for Generative Modeling

> 文件：`FlowMatching_2210.02747.pdf` · arXiv:2210.02747（2022，Meta AI / Weizmann）

### 背景
CNF 能建模任意概率路径，但最大似然训练需要逐步 ODE 模拟并反传，代价高；已有 simulation-free 方法或含难解积分、或梯度有偏。扩散模型虽可扩展，却被限制在简单扩散路径，训练耗时且依赖专门快速采样器。本文要给出**可扩展、无模拟、无偏**的 CNF 训练目标，并支持扩散以外的路径。

### 方法
- CNF：`dφ_t(x)/dt = v_t(φ_t(x))`，`φ_0(x)=x`。
- Flow Matching 目标：`L_FM(θ)=E_{t~U[0,1], x~p_t(x)} ||v_t(x) − u_t(x)||²`，边缘场 `u_t(x)=∫u_t(x|x1) p_t(x|x1) q(x1)/p_t(x) dx1`。
- **Theorem 1**：由条件场聚合的边缘场可生成边缘路径；**Theorem 2**：条件目标 `L_CFM(θ)=E_{t,q(x1),p_t(x|x1)}||v_t(x) − u_t(x|x1)||²` 与 `L_FM` 只差与 θ 无关常数，梯度相同——训练不需知道边缘路径/边缘场。
- 取高斯路径 `p_t(x|x1)=N(x|μ_t(x1), σ_t(x1)²I)`、仿射流 `ψ_t(x)=σ_t(x)x+μ_t(x)`，**Theorem 3** 给出 `u_t(x|x1) = [σ'_t/σ_t](x−μ_t) + μ'_t`；VE/VP 扩散是特例。
- **OT 条件路径**：取 `μ_t = t x1`、`σ_t = 1−(1−σ_min)t`，得 `u_t(x|x1) = [x1 − (1−σ_min)x] / [1 − (1−σ_min)t]`——方向恒定、轨迹为直线；CFM 损失为 `E||v_t(ψ_t(x0)) − (x1 − (1−σ_min)x0)||²`。训练只回归条件向量场、无需模拟；采样解 ODE（dopri5，atol=rtol=1e-5）。

### 结果数据
同架构 U-Net，报告 NLL / FID / NFE（**Table 1**，50k 样本平均）：
- CIFAR-10：DDPM 3.12 / 7.48 / 274；Score Matching 3.16 / 19.94 / 242；FM w/ Diffusion 3.10 / 8.06 / 183；**FM w/ OT 2.99 / 6.35 / 142**。
- ImageNet 32×32：DDPM 3.54 / 6.99 / 262，FM w/ OT **3.53 / 5.02 / 122**。
- ImageNet 64×64：DDPM 3.32 / 17.36 / 264，FM w/ OT **3.31 / 14.45 / 138**。
- ImageNet 128×128：FM w/ OT NLL **2.90**、FID **20.9**，优于表列 GAN（如 PGMGAN 21.7）。
- 效率：ImageNet-32 上 FM-OT 达同数值误差阈值只需扩散模型约 **60% 的 NFE**（§6.2、Fig. 7）；ImageNet-128 训练用 500k 迭代、batch 1.5k（基线 4.36M 迭代、batch 256，FM 模型大 25%，图像吞吐少 33%）。
- 超分 64→256（**Table 2**）：FM-OT FID **3.4**、IS 200.8、PSNR 24.7、SSIM 0.747；SR3 5.2 / 180.1 / 26.4 / 0.762。

### 意义（含局限）
- 把 CNF 训练从依赖扩散/得分匹配转为「选路径 + 回归条件向量场」；扩散路径成为特例且训练更稳；OT 路径更直、训练与采样更快、质量更好，并打开非扩散路径空间。
- 局限：条件流最优不代表边缘向量场最优；仍需 ODE 求解，低 NFE 有离散化误差；仅图像实验，未涉及视频、时序、音画；CIFAR-10 FID 偏高作者归因于架构未针对性优化；无独立局限章节。

### 对 VideoQC 的启发
1. **步数→质量解释**：低 NFE 时 ODE 离散化误差大、去噪不充分，FID/数值误差随 NFE 变化（Table 1、Fig. 7）；视频少步时 T4 画质、T5 OCR、T6 运动细节下降是可预期结果——VideoQC 必须固定 NFE/solver/tolerance，或报告「步数—各维度分」曲线。
2. **P3 reward**：把 NFE 作条件输入或分层归一化，防止 reward 把高步数锐度/低步数伪影当质量偏好；T1/T6 的步数敏感度需在视频上实测（原文无视频）。
3. **P4 Best-of-N**：用同一初始噪声生成不同步数对照，奖励相近时加维度一致性/步数匹配约束，防止选出「锐利但时序漂移」的候选。

---

## 4. Rectified Flow: Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow

> 文件：`RectifiedFlow_2209.03003.pdf` · arXiv:2209.03003（2022，UT Austin）

### 背景
目标是把 `π0` 输运到 `π1`，统一生成建模与域迁移。GAN 不稳定、易模式塌缩；MLE 难解；扩散/SDE 推理需多步求解器、超参复杂；传统 OT 高维慢且输运代价与学习性能不完全一致。

### 方法
- 学习 ODE `dZ_t = v(Z_t, t) dt`，最小二乘回归线性插值方向：
  `min_v ∫_0^1 E||(X1 − X0) − v(X_t, t)||² dt`，其中 `X_t = t X1 + (1−t) X0`。
  最优解 `v_X(x,t) = E[X1 − X0 | X_t = x]`，把非因果线性插值「因果化、去随机化」。
- **Algorithm 1**：采 `(X0, X1)` 训练，前向/后向解 ODE；可选 **Reflow** `Z^{k+1} = RectFlow((Z^k_0, Z^k_1))`（1-RF→2/3-RF）；可选蒸馏 `T̂(z0) ≈ z^k_1`。
- 非线性扩展将 `X1−X0` 换成 `Ẋ_t`（式 6）；Proposition 3.11 证明 PF-ODE/DDIM 是其特例。
- 理论：Thm 3.3 `Law(Z_t)=Law(X_t)`；Thm 3.5 对任意凸 c，`E[c(Z1−Z0)] ≤ E[c(X1−X0)]`；Thm 3.6 直线耦合四条件等价；**Thm 3.7** `min_{k≤K} S(Z^k) ≤ E||X1−X0||² / K`，直线度 `S(Z)=∫E||(Z1−Z0) − Ż_t||² dt`，即 reflow 以 O(1/K) 直线化；Thm 3.8 对严格凸 c 为 c-最优必直线（高维反向不成立）；一维直线耦合唯一且对所有凸 c 同时最优（Thm 3.10）。

### 结果数据
CIFAR-10，DDPM++ 架构（**Table 1**，FID / Recall / NFE）：
- RK45 全解：1-RF NFE **127**、FID **2.58**、Recall **0.57**、IS 9.60；VP ODE 140 / 3.93 / 0.51；sub-VP ODE 146 / 3.16 / 0.55；VP SDE、sub-VP SDE（NFE 2000）FID 2.55 / 2.61。
- 单步 N=1（+蒸馏）：1-RF FID 6.18；**2-RF 4.85**、Recall 0.50；3-RF 5.21；VP ODE 16.23、sub-VP ODE 14.32；DDIM Distillation 9.36、TDPM 8.91；StyleGAN2+ADA Recall 0.49。未蒸馏单步：1-RF FID 378 / Recall 0.0、2-RF 12.21、3-RF 8.15。
- Reflow 设置：生成 4M 对样本，再微调 300k 步；1-RF 蒸馏用 LPIPS。
- 域自适应（**Table 2**）：OfficeHome Ours **69.2±0.5** vs CORAL 68.7±0.3 / ERM 66.5±0.3；DomainNet Ours 41.4±0.1 vs CORAL 41.5±0.2 / ERM 40.9±0.1 / IRM 33.9±2.8。
- 图像翻译（AFHQ 15,000 张 512×512、MetFace、CelebA-HQ；batch 4、1000 epoch）：2-RF 在 N=1/100 均有图（定性为主，FID 文中未给出）；Fig. 8 显示 reflow 在 N≲80 改善 FID/Recall，大步区间因 `v_x` 估计误差累积而变差。

### 意义（含局限）
- 统一生成与域迁移，无需对抗训练/循环一致性（ODE 可逆自动满足）；指出 PF-ODE/DDIM 为特例；以直线路径 + O(1/K) 直线化实现少步/单步采样（1-RF FID 2.58，蒸馏 2-RF 单步 FID 4.85）。
- 局限：作者明确不宜过多 reflow（累积 `v_x` 估计误差），大步数区间会变差；高维直线耦合不保证 c-最优（仅一维同时最优）；Rectify 不针对特定 c 优化；非线性扩展丧失凸代价下降与直线化保证；图像翻译以定性为主。

### 对 VideoQC 的启发
1. **步数退化归因**：1-RF 单步 FID 378/Recall 0 → 2-RF 蒸馏 4.85，说明少步退化源于路径弯曲造成的离散化误差（S(Z)）。视频少步时 T1 时序、T2 主体、T6 运动易出现拖影/漂移/模糊（属迁移推断，原文为图像）；VideoQC 须记录 NFE/solver 并报告不同步数下的各维度分。
2. **P3 无参考探针**：用外推终点一致性 `ẑ1 = z_t + (1−t)v(z_t,t)` 随 t 的变化衡量直线度（Fig. 10 思路），可作视频质量/步数敏感度的辅助特征，解释 T1/T6 退化，但需在视频上校准。
3. **P4 Best-of-N**：少步伪影会误导奖励；用「少步粗筛 → 多步复核」，并惩罚跨步数输出不一致与跨 seed 多样性塌缩，降低 reward hacking。

---

## 5. DiT: Scalable Diffusion Models with Transformers

> 文件：`DiT_2212.09748_Scalable_Diffusion_Models_with_Transformers.pdf` · arXiv:2212.09748（2022，UC Berkeley / NYU / Meta AI）

### 背景
扩散模型（DDPM）默认用卷积 U-Net（ResNet 块 + 低分辨率稀疏空间自注意力），继承自 PixelCNN++；Dhariwal & Nichol 只调 U-Net 细节，高层设计几乎未动。作者要回答：**U-Net 的归纳偏置是否必要？能否用标准 Transformer 替换并接入 scaling 能力？** 同时批评用参数量衡量模型复杂度（忽略分辨率影响），主张用理论 **Gflops** 作复杂度标尺。

### 方法
- **Latent Diffusion + Patchify**：冻结 Stable Diffusion VAE（下采样 8×；`256×256×3 → 32×32×4`）；把 `I×I×C` 潜变量按 `p×p` 切块线性嵌入为 `T=(I/p)²` 个 `d` 维 token，加正弦位置编码；`p∈{2,4,8}`（`p` 减半使 `T` 变 4 倍、Gflops 至少 4 倍，但几乎不改变参数量）。
- **条件注入 4 种变体**：in-context（t、c 嵌入作额外 token）、cross-attention（self-attention 后加交叉注意力，约 +15% Gflops）、adaLN（用 t/c 嵌入之和回归 γ, β）、**adaLN-Zero**（再回归残差缩放 α，MLP 零初始化 α，整个 block 初始为恒等映射，几乎不增 Gflops）。最终全采用 adaLN-Zero。
- **输出**：末层自适应 LayerNorm 后线性解码每 token 为 `p×p×2C`，重排得到 `ε_θ` 与对角协方差 `Σ_θ`。
- **损失**：`L_simple = ||ε_θ(x_t) − ε_t||²` 用简单 MSE；`Σ_θ` 用完整 `D_KL` 项（沿用 Nichol & Dhariwal）。
- **训练**：AdamW、恒定 lr 1e-4、无 weight decay、batch 256、仅水平翻转、EMA 0.9999、无 warmup/正则、未观察 loss spike；t_max=1000 线性 β∈[1e-4, 2e-2]；CFG 通过随机丢弃 c 为 null 嵌入；末层线性零初始化；JAX + TPU v3-256（DiT-XL/2 约 5.7 iter/s）。
- **规模**：DiT-S/B/L/XL（层数 12/12/24/28，隐藏维 384/768/1024/1152，头数 6/12/16/16；参数 33M / 130–131M / 458–459M / 675–676M；I=32,p=4 下 1.4 / 5.6 / 19.7 / 29.1 Gflops；覆盖 0.36–524.6 Gflops）。评测用 FID-50K、250 步 DDPM、ADM 的 TensorFlow 评测套件。

### 结果数据
- **条件机制对比**（256×256、400K 步、无 CFG）：adaLN-Zero FID-50K **19.47**（118.64 Gflops，675M）vs adaLN 25.21 vs cross-attn 26.14（137.62 Gflops）vs in-context 35.24；adaLN-Zero 用最低计算取得不到 in-context 一半的 FID。
- **缩放**：12 个模型（S/B/L/XL × p=8/4/2，400K 步）的 Gflops 与 FID-50K 相关系数 **−0.93**（Fig. 8）。无 CFG：DiT-S/8 153.60 → DiT-XL/2 19.47；XL/8 106.41、XL/4 43.01、XL/2 19.47；Gflops 相近则 FID 相近（DiT-S/2 6.06 Gflops→68.40 vs DiT-B/4 5.56 Gflops→68.38）；总算力视角下大模型更省（Fig. 9）。
- **ImageNet 256×256 SOTA**（Table 2，ft-EMA 解码器）：DiT-XL/2 无 CFG FID **9.62**（IS 121.50）；CFG=1.25 → 3.22；CFG=1.50 → **2.27**（sFID 4.60、IS 278.24、Precision 0.83、Recall 0.57），优于 LDM-4-G(1.50) 3.60、ADM-G+ADM-U 3.94、ADM-G 4.59；仅训 2.35M 步时 FID 2.55 仍超先验扩散模型。
- **ImageNet 512×512**（Table 3，3M 步，1024 token、524.6 Gflops）：无 CFG **12.03**；CFG=1.25 → 4.64；CFG=1.50 → **3.04**（IS 240.82），优于 ADM-G+ADM-U 3.85；同分辨率 ADM 1983 Gflops、ADM-U 2813 Gflops。
- **解码器/引导细节**：Table 5 original 2.46 / ft-MSE 2.30 / ft-EMA 2.27；App. A 仅引导前 3 通道 scale 1.5 → FID 2.27，等价 4 通道 scale 1.375 → **2.20**。
- **采样算力 vs 模型算力**（Fig. 10）：DiT-L/2 1000 步（80.7 Tflops/图）FID-10K **25.9**，不敌 DiT-XL/2 128 步（15.2 Tflops/图，5× 更少算力）的 **23.7**。

### 意义（含局限）
- 证明扩散模型不必依赖 U-Net 归纳偏置；**Gflops 而非参数量是质量主因**（同 Gflops 跨配置 FID 接近），为架构统一、跨领域复用训练配方提供基线；loss 随规模下降趋势与 LM scaling 一致。
- 局限：仅 ImageNet 类别条件生成，**文生图实验文中未给出**；依赖冻结 VAE，质量受解码器影响（Table 5）；CFG 越大保真度越高、多样性越低（Recall 0.62→0.57）；超参沿用 ADM 未调；只引导 3/4 通道原因留作未来工作；无独立 limitations 章节。

### 对 VideoQC 的启发
1. **容量轴用有效算力**：P3 的 GBDT 基线别只看「模型大小」，应记录树数/深度/特征数/min_child_weight 等有效容量，在 60 条子集上画「容量 vs 与人工初判一致性/排序相关」曲线，再决定改 GBDT 还是上 Qwen-VL LoRA。
2. **推理端加算力救不了弱模型**：15.2 Tflops 的 XL/2 胜过 80.7 Tflops 的 L/2。映射到 P4：N 从 4 加到 16/64 只线性烧预算，reward 本身有偏时 N 再大也补不回来；应先投 reward 训练，并设 N 上限、画「N vs 人工抽检胜率」饱和曲线。
3. **条件注入决定上限**：adaLN-Zero 19.47 远优于 in-context 35.24；Qwen-VL LoRA 的 T1–T7 应作为结构化条件（分维度头 / FiLM 式缩放偏移 / 零初始化残差）注入，而不是只塞 prompt；LoRA 的 B 零初始化/残差零初始化可避免小数据破坏预训练先验。
4. **标量引导的保真度-多样性权衡 = 过优化前兆**：CFG 1.25→1.50 FID 3.22→2.27 但 Recall 0.62→0.57；P4 不应把 7 维加权总分当唯一标量反复放大，需监控各分项分布与候选多样性/方差。

---

## 6. Diffusion-DPO: Diffusion Model Alignment Using Direct Preference Optimization

> 文件：`DiffusionDPO_2311.12908.pdf` · arXiv:2311.12908（2023，Salesforce AI + Stanford）

### 背景
文生图扩散模型多为单阶段 web-scale 训练，或再加「高质量/美学阈值」微调，缺 LLM 式「预训练 → 偏好对齐」第二阶段。既有偏好对齐方法的缺陷：DPOK / DDPO 为 RL，只在有限 prompt 集有效、词表扩大后退化；DRaFT / AlignProp 直接反传像素梯度、无分布约束、过训 mode collapse、只支持可微 reward；DOODL 推理时逐图优化，推理开销高一个数量级；RLHF 类开销大、超参难调、易 reward hacking。目标：**开放词表 + 推理成本不变 + 有分布/散度约束**，且同时提升美学与图文对齐。

### 方法
- 数据 `D = {(c, x0^w, x0^l)}`，参考模型 `p_ref` 生成、人工标注 `x0^w ≻ x0^l`；Bradley–Terry：`p(x0^w ≻ x0^l | c) = σ(r(c,x0^w) − r(c,x0^l))`；RLHF 目标 `max_p E[r(c,x0)] − β D_KL[p_θ || p_ref]`。
- 难点：`p_θ(x0|c)` 需边缘化 T=1000 步扩散路径，不可解。作者定义整链奖励 `r(c,x0)=E_{p_θ(x1:T|x0)}[R(c,x0:T)]`，用联合 KL `D_KL[p_θ(x0:T|c) || p_ref(x0:T|c)]` 作上界，把 DPO 重参数化直接作用于路径分布（Eq 9–11）；再用 Jensen 不等式与 −log σ 的凸性把期望外移（Eq 12），并以**前向过程 `q(x1:T|x0)` 近似逆向 `p_θ(x1:T|x0)`**，最终化简为噪声预测 MSE 之差（Eq 14 主损失）：
  `L(θ) = −E log σ( −βT ω(λ_t) [ (||ε^w − ε_θ(x_t^w,t)||² − ||ε^w − ε_ref(x_t^w,t)||²) − (||ε^l − ε_θ(x_t^l,t)||² − ||ε^l − ε_ref(x_t^l,t)||²) ] )`
  其中 `x_t* = α_t x0* + σ_t ε*`，`λ_t = α_t²/σ_t²`，`ω(λ_t)` 实际取常数、T 并入 β。
- 直观：让 `ε_θ` 相对参考模型对 winner 的去噪改进幅度大于 loser（Fig. 2 损失面可视化，β 越大曲面越弯）；文中还给出其为同 MDP 下的 off-policy 多步 RL（Supp S3）与 noisy preference model（Supp S4）的等价推导。
- 隐式 reward：`r(c,x0^A) − r(c,x0^B) = β[(SE_θ^A − SE_ref^A) − (SE_θ^B − SE_ref^B)]`（Eq 48–49），估计时对 t 取平均（§5.5 取 10 个随机 t）。
- 训练：SD1.5（AdamW）与 SDXL-1.0 base（Adafactor）；Pick-a-Pic v2，剔除约 12% 平局后 **851,293 对、58,960 条唯一 prompt**；有效 batch 2048 对（16×A100，local batch 1 对、梯度累积 128）；lr `(2000/β)×2.048e-8`、25% 线性 warmup；β∈[2000,5000]（SD1.5 2000，SDXL 5000）。
- AI feedback 变体：用 PickScore / HPSv2 / OpenCLIP ViT-H/14 / Aesthetic Predictor 对生成对排序得 `(y_w,y_l)` 再套同一损失（SD1.5、β=5000、1000 步）。

### 结果数据
- **主结果·人工评测**（MTurk，每对 5 人多数票，Q1 总体偏好 / Q2 视觉吸引力 / Q3 文本对齐；PartiPrompts 1,632、HPSv2 3,200 prompts）：
  - DPO-SDXL vs SDXL-base：PartiPrompts Q1 胜率 **70.0%**，HPSv2 Q1 **64.7%**；HPSv2 奖励模型给 DPO-SDXL 生成图平均分 **28.16**（§5.2）。
  - DPO-SDXL（仅 base，3.5B 参数）vs 完整 SDXL（base+refiner，6.6B，仅 53% 参数）：PartiPrompts / HPSv2 总体偏好胜率 **69% / 64%**（§6、Fig. 4、Abstract）；People 类别 67.2%（相对 base 73.4%）。
- **图生图编辑**（§5.3）：TEdBench 100 对真实图文、SDEdit noise 0.6，DPO-SDXL 胜率 **65%** vs SDXL **24%**，平局 11%。
- **隐式 reward 判别准确率**（Table 2，Pick-a-Pic v2 验证集）：DPO-SDXL **72.0**、DPO-SD1.5 **60.8**；各评分器 PS/HPS/CLIP/Aes. 为 64.2 / 59.3 / 57.1 / 51.4（提取文本行列对应略模糊，引用宜核对原表）。
- **AI feedback 与伪标注**（§5.4、Fig. 6）：SD1.5 仅用单一评分器偏好训练会此消彼长（Aesthetics 升但 CLIP 对齐降）；用伪标注 PickScore 替代原始标签（β=5000、2000 步）后，PartiPrompts Q1 胜率 **59.8% → 63.3%**。
- **SFT 消融**（§5.5）：在 `(x,y_w)` 上 SFT 可把 SD1.5 提到 **55.5%** 胜率，但任何程度 SFT 都损害 SDXL。
- **推理时拒绝采样对比**（Supp S8）：PickScore 从 100 样本选优人类偏好率 **71.4%**；要让参考模型拒绝采样超过单次 DPO 生成，平均需 **10×** 推理算力（均值/中位采样数：SDXL 13.7/3，SD1.5 25.6/7）；**7%（SDXL）/ 16%（SD1.5）** 的 prompt 即使 100 次采样仍不足。

### 意义（含局限）
- 首次把 DPO 推广到扩散模型：开放词表、推理成本不变、以 β 提供分布/散度控制、无需显式 reward model；隐式 reward 分类准确率（72.0）与经典 reward modeling 相当；AI feedback 也能工作。
- 作者自述局限：偏好不普适（有人喜欢 energetic/dramatic，也有人喜欢安静/细腻）；Diffusion-DPO 是 **offline** 算法，期待 online；数据清洗/扩规模待研究；web 数据与标注者偏差会被学习放大，模型暂不开源。
- 明显局限：仅在 Pick-a-Pic（SDXL-beta 与 Dreamlike 生成）上训练，偏好分布与 SDXL-1.0 自身输出有偏移；β 敏感（Supp S5：太小退化为纯打分、太大 KL 压制适配）；缺开放词表下与 DPOK/DDPO 的公平数值对照。

### 对 VideoQC 的启发
1. **β/KL 正则**：VideoQC 只有 10 条人工初判，直接照搬 851K 偏好对不现实；但 Eq 14 的「相对参考模型的误差差」结构可迁移——Qwen-VL LoRA 用同 prompt 两候选的 pair logit 差 + KL/β 约束；β 太小退化为纯打分、太大不允许适配，正对应 P3 小样本 LoRA 的正则选择区间。
2. **隐式 reward 作第二信号**：Eq 49 表明 reward 差可由 `SE_θ − SE_ref` 之差估计，多 t 平均降方差；P4 可把 GBDT 分、Qwen-VL 分、隐式分并列，用分歧度筛「可能被 hack 的候选」再送人工抽检。
3. **多维权衡是硬约束**：Fig. 6 只优化 Aesthetics 会牺牲 CLIP；映射到 T1–T7：若 reward 只由单维代理分驱动，训练后 T3/T7 等会回退；可先用 GBDT 基线对 60 条做伪标注扩偏好对（类比 PickScore 伪标注 59.8%→63.3%），但必须为 7 维各设 hold-out 与分项前后对比。
4. **BoN 饱和与 SFT 风险**：拒绝采样要 10× 算力、7%/16% prompt 100 次仍不达标；SFT 对 SD1.5 有益（55.5%）却损害更强 SDXL——P3 在 60 条上做偏好 SFT 前先测底座是否已强于标注数据；P4 画「N vs 人工抽检胜率」曲线，分数涨但候选多样性/T1–T7 方差下降即停（过训前兆）。

---

## 7. Flow-GRPO: Training Flow Matching Models via Online RL

> 文件：`FlowGRPO_2505.05470.pdf` · arXiv:2505.05470（2025，NeurIPS 2025）

### 背景
Flow matching 图像生成强，但复杂组合（多物体、属性绑定、空间关系）与文字渲染弱。在线 RL 在 LLM 推理有效，此前 RL 多用于早期扩散、DPO 多离线用于 flow。挑战：flow 是确定性 ODE，缺 RL 所需随机探索；在线 RL 采样多，flow 多步去噪成本高；PPO 需价值网络，GRPO 去价值网络更省显存。本文首次将在线 GRPO 引入 flow matching。

### 方法
- Flow：`x_t = (1−t)x0 + t x1`，目标 `E||v − v_θ(x_t,t)||²`，`v = x1 − x0`。
- 去噪建模为 MDP：`s_t = (c, t, x_t)`，动作 `x_{t−1}`，策略 `π_θ = p_θ(x_{t−1}|x_t,c)`，仅末步给奖励 `r(x0,c)`。每 prompt 采 G 个样本，组内标准化优势 `Â_i = (R_i − mean)/std`；目标 `J = E f(r_t^i, Â_i, θ, ε, β)`，含裁剪重要性比 `r_t^i = p_θ/p_θold` 与 `−β D_KL(π_θ || π_ref)`。
- **ODE→SDE**：反向 SDE `dx_t = [v_t(x_t) − (σ_t²/2)∇log p_t]dt + σ_t dw` 匹配所有 t 的边缘分布；对 rectified flow 化为 `dx_t = [v_t(x_t) + (σ_t²/2t)(x_t + (1−t)v_t(x_t))]dt + σ_t dw`，Euler–Maruyama 得 `x_{t+Δt} = x_t + [...]Δt + σ_t√Δt·ε`，取 `σ_t = a√(t/(1−t))`；由此策略为各向同性高斯，KL 与 `||v_θ − v_ref||²` 有闭式。
- **Denoising Reduction**：训练 T=10、推理保持 T=40，降采样成本。
- 设置：SD3.5-M + LoRA（r=32、α=64）、G=24、a=0.7、512 分辨率、24×A800；β=0.04（GenEval/OCR）、0.01（PickScore）；奖励含 GenEval 规则、OCR 编辑距离 `r=max(1−N_e/N_ref,0)`（20K 训练 / 1K 测试 prompt）、PickScore。

### 结果数据
- **GenEval（Table 1）**：SD3.5-M Overall **0.63→0.95**，Position 0.24→0.99、Counting 0.50→0.95、Attr. Binding 0.52→0.86、Colors 0.81→0.92；高于 GPT-4o 0.84、FLUX.1 Dev 0.66、SANA-1.5 4.8B 0.81。
- **OCR（Table 2）**：准确率 **0.59→0.92**（含 KL；无 KL 0.93）。
- **人类偏好（Table 2）**：PickScore 任务奖励 21.72→23.31（含 KL）/ 23.41（无 KL）；DrawBench 偏好分 22.34→23.53（含 KL）。
- **Reward hacking（Table 2）**：GenEval 无 KL 时 DrawBench Aesthetic 5.39→4.93、DeQA 4.07→2.77、ImageReward 0.87→0.44；含 KL 为 5.25 / 4.01 / 1.03（PickScore 22.34→22.37、UniRwd 3.33→3.51）。PickScore 任务无 KL 画质不降但多样性塌缩（不同 seed 近乎相同）。
- **消融**：去噪 40→10 步三任务均 **>4× 加速**且最终奖励不降，减到 5 步未必更快；10/5 步 SDE 有色偏、细节模糊却加速优化。噪声 a=0.1 探索不足，0.7 最优，0.7→1.0 无额外收益，过大导致零奖励/训练失败；G=24 稳定，G=12/6 训练不稳并塌缩。
- **泛化（Table 4）**：未见物体 Overall 0.64→0.90；计数训练 2–4 个、测 5–6 个 0.13→0.48、12 个 0.02→0.12。T2I-CompBench++（Table 3）：2D-Spatial 0.2850→0.5447，Texture 0.7338→0.7236（小降）。FLUX.1-Dev PickScore 21.94→23.43（Fig. 11）。

### 意义（含局限）
- 首个将在线 GRPO 引入 flow matching；ODE→SDE 同时满足随机探索与 `p(x_{t−1}|x_t)` 可算、KL 有闭式；Denoising Reduction 大幅降低采样成本，适配不可微奖励（VLM/规则）；KL 可显著抑制 reward hacking，但不等价于早停且需更长训练。
- 作者自述局限：仅 T2I；视频方向需解决奖励设计（检测器/跟踪器规则可鼓励物理真实与时序一致但不够，需更强奖励模型）、多目标平衡（真实感/平滑/连贯）、规模化与数据效率；KL 仍偶发 reward hacking；无 KL 时 GenEval/OCR 掉画质、PickScore 掉多样性；G 过小优势估计不准导致崩溃。

### 对 VideoQC 的启发
1. **P3 reward hacking 与锚定**：无 KL 时 DeQA 4.07→2.77、ImageReward 0.87→0.44，PickScore 下多样性塌缩；VideoQC 用偏好 reward 微调/重排时应有参考策略约束（KL 或等价锚定），并把 T1–T7 与跨 seed 多样性作为独立护栏；BoN 不能只最大化 reward。
2. **多奖励平衡**：作者明确指出视频需同时优化真实感、平滑、连贯，单靠检测器/跟踪器规则不够；对应 T1 时序、T2 主体、T4 画质、T6 运动、T7 音画应分层加权并设最低阈值，P4 用多维 Pareto 或门槛筛选，防止总分掩盖维度崩塌。
3. **步数偏差与两阶段筛选**：训练 T=10、推理 T=40，10/5 步 SDE 有色偏与细节模糊；低步数草稿视频系统性拉低 T4/T5，但相对偏好仍可用。VideoQC 的 reward 模型需步数自适应校准；P4 可「少步粗筛 + 全步复核」，并固定/报告 G、初始噪声与 a，避免把 seed 方差当质量提升。

---

## 8. Qwen2.5-VL Technical Report

> 文件：原 Desktop 文件夹未附，补自 arXiv:2502.13923（2025-03，Qwen Team, Alibaba Group；23 页）

### 背景
视觉语言模型（LVLM）取得进展，但仍面临**计算复杂度、上下文理解有限、细粒度视觉感知弱、不同序列长度下表现不一致**等瓶颈。已有工作多在分辨率缩放、视觉编码器、数据质量上改进；对视频，Qwen2-VL 的 MRoPE 时间位置 ID 绑定「输入帧数」，不反映真实事件节奏与绝对时间，难以做长视频与秒级时间定位；同时原生高分辨率输入带来二次方计算开销。Qwen2.5-VL 要同时解决效率、原生动态分辨率/帧率、长视频时间建模与高质量数据/对齐。

### 方法
- **整体框架**：Qwen2.5 LLM 解码器 + 重设计 ViT 编码器 + MLP 视觉-语言 merger。3B/7B/72B 三档；3B 配置（Table 1）：ViT hidden 1280、32 层、16 头、intermediate 3456、patch 14、window 112；LLM hidden 2048、36 层、2 KV 头、head 128、intermediate 4864、词表 151646；三档训练 token 均约 4.1T。
- **高效 ViT**：2D-RoPE + window attention；仅 4 层 full attention（索引 {7,15,23,31}），其余 window attention（最大 112×112 对应 8×8 patch），使计算随 patch 数线性增长；输入高宽 resize 到 28 的倍数；RMSNorm + SwiGLU；ViT 从零训练（DataComp + 自采数据）；视频按 14×14 patch 做 3D patch partition，相邻两帧一组以减 token。
- **MLP Merger**：把空间相邻 4 个 patch 特征拼接，过 2 层 MLP 投影到 LLM 维度（3B 为 2048）。
- **MRoPE aligned to absolute time**：位置分解为 temporal/height/width 三分量；图像 temporal ID 恒定、高宽按空间位置；视频把 temporal ID 与**绝对时间戳**对齐——通过 temporal ID 间隔表达真实时间流速，在不同 FPS 采样下保持一致时间语义，无需额外时间戳文本或额外预测头。
- **原生动态分辨率 + 动态 FPS**：图像直接映射为变长 token 序列；grounding 使用输入图像**绝对像素坐标**（非归一化相对坐标）；视频训练动态采样 FPS，并构造 >30 分钟长视频 caption 与秒/时分秒帧两种时间戳格式的 grounding 数据。
- **预训练（三阶段，约 4.1T tokens，Qwen2-VL 为 1.2T）**：① 视觉预训练（1.5T tokens，seq 8192，只训 ViT；caption/知识/OCR）；② 多模态预训练（2T tokens，seq 8192，ViT+LLM 全解冻；交错图文、VQA、数学、Agent、视频、纯文本）；③ 长上下文预训练（0.6T tokens，seq 32768；长视频、长 Agent、长文档）。
- **预训练数据**：交错图文（四阶段打分：文本质量、图文相关性、互补性、信息密度平衡）；grounding（>10,000 物体类别、绝对坐标、公开+合成 bbox/point）；文档 omni-parsing（表格/图表/公式/乐谱/化学式统一为带 bbox 的 HTML）；OCR（多语言合成+真实数据；100 万合成图表、600 万真实表格经离线端到端表格识别模型过滤）；视频（动态 FPS、长视频）；Agent（手机/网页/桌面截图 + 统一动作空间 + 人工/模型写的逐步推理）。
- **后训练**：SFT + DPO 两阶段，**ViT 冻结**。SFT 数据约 **200 万条**，纯文本 50% / 多模态 50%（中英为主 + 多语言，单/多轮、单图/多图）；数据过滤用 Qwen2-VL-Instag 分 8 个主域/30 个子域，再做规则+模型过滤。DPO **只针对图文数据**，未覆盖视频偏好对齐。

### 结果数据
- **视频理解（Table 8，Qwen2.5-VL-3B / 7B / 72B；对照 GPT-4o / Gemini 1.5-Pro）**：
  - Video-MME w/o sub：61.5 / 65.1 / 73.3（GPT-4o 71.9；Gemini 1.5-Pro 75.0）；w sub：67.6 / 71.6 / 79.1（77.2 / 81.3）。
  - MVBench：67.0 / 69.6 / 70.4（GPT-4o 64.6；Gemini 60.5）。
  - LongVideoBench val：54.2 / 56.0 / 60.7（66.7 / 64.0）；LVBench：43.3 / 45.3 / 47.3（GPT-4o 30.8；Gemini 33.1）。
  - EgoSchema test：64.8 / 65.0 / 76.2（72.2 / 71.2）；MLVU M-Avg：68.2 / 70.2 / 74.6（64.6 / 未给出）。
  - TempCompass Avg：64.4 / 71.7 / 74.8（73.8 / 67.1）；Video-MMMU：未给出 / 47.4 / 60.2（61.2 / 53.9）；MMVU val：未给出 / 50.1 / 62.9（67.4 / 65.4）；MMBench-Video：1.63 / 1.79 / 2.02（1.63 / 1.30）。
  - 视频 grounding：Charades-STA mIoU 38.8 / 43.6 / 50.9（GPT-4o 35.7）。
  - 评测协议：**每视频最多 768 帧，视频总 token 不超过 24,576**。
- **Grounding / 计数（Table 6/7）**：RefCOCO val：3B 89.1 / 7B 90.0 / 72B 92.7（InternVL2.5-78B 93.7；Grounding DINO 90.6；Gemini 1.5 Pro 73.2）；ODinW：37.5 / 37.3 / 43.1；PointGrounding：58.3 / 67.3 / 67.5；CountBench 72B 93.6（GPT-4o 87.9、Claude-3.5 Sonnet 89.7、Molmo-72B 91.2）。
- **多模态综合**：Qwen2.5-VL-72B MMMU 70.2、MMMU-Pro 51.1、MathVista/MATH-Vision/MathVerse 见 §3.3；72B 在文档/OCR/图表等多项超过同规模开源与闭源模型（Table 3/5）。

### 意义（含局限）
- 意义：把「原生动态分辨率 + 窗口注意力」做到高效视觉编码；以**绝对时间 MRoPE + 动态 FPS** 原生支持小时级视频和秒级事件定位；3B/7B/72B 开源权重覆盖边缘到云端；三阶段预训练 4.1T tokens + SFT 2M + DPO 的配方完整公开，为 VideoQC 这类下游评测/微调提供基座。
- 局限：① 评测最多 768 帧/24,576 video tokens，超长视频仍需抽帧，细节可能被采样漏掉；② **DPO 仅图片-文本**，视频输出未做偏好对齐，视频质量/时序判断与人类偏好不保证一致；③ 3B 与 72B 差距明显（如 Charades-STA 38.8 vs 50.9、MLVU 68.2 vs 74.6，Video-MMMU 3B 未报数），小模型细粒度能力有限；④ 报告未给系统性的失败模式/幻觉/安全分析；⑤ 本文是技术报告（模型与数据细节有选择性披露），非独立同行评审论文。

### 对 VideoQC 的启发
1. **T3.2 dev10 的 8 帧协议严重低估了模型时序能力**：报告评测用最多 768 帧、≤24,576 tokens；我们只用 8 帧 × 480px。后续优先改成 16/24 帧或按 `qwen-vl-utils` 以视频（含 fps/时间戳）输入，给足 token 预算；这很可能直接改善 `subject_drift`/`flicker` 判别。
2. **利用绝对时间 MRoPE**：抽帧时要保留真实时间戳/FPS（或直接传 video 路径），不要只喂无时间信息的 PIL 图像列表——否则 Qwen 的绝对时间编码优势用不上，`flicker`/`frozen` 等时间相关判断退化。
3. **3B 只是低成本基线，容量是硬约束**：报告里 3B 在多个视频基准显著低于 7B/72B；12GB 显存下 **7B 4-bit 约 5GB 可跑**，机器上还有 Qwen3-VL-4B/8B，可作为 T3.2 下一轮对比。当前 3B 4-bit 零样本 AUC=0.5 与「模型容量+帧数+文本解析」都有关。
4. **DPO 只做图文 → 视频需要自己的偏好对齐**：开源 Qwen2.5-VL 的视频质量观与人工视频偏好有 gap；这正好支撑 VideoQC 的 P2/P3（用 VideoFeedback/人工初判做视频偏好数据、GBDT + LoRA 校准），而不是直接拿 3B 的 rubric 分当 reward。
5. **复刻其数据质量思路**：SFT 200 万条要过 8 域/30 子域分类 + 规则/模型过滤；我们扩标 25–30 条时同样应按维度分域、做预标注纠错与抽检（与 VBench/VideoScore 规则一致）。

---

## 9. Qwen3-VL Technical Report

> 文件：原 Desktop 文件夹未附，补自 arXiv:2511.21631（2025-12，Qwen Team；42 页）

### 背景
Qwen2.5-VL 之后，视觉语言模型需要同时做到：**不损失底层 LLM 的语言能力**（多模态模型应在语言基准上追平甚至超过纯文本基座）、**超长上下文**（长文档/长视频的保留、检索与交叉引用）、以及**更强的单图/多图/视频推理**（MMMU、MathVista、MathVision 等）。Qwen2.5-VL 的设计有三处瓶颈：① MRoPE 把维度分块成 temporal/height/width，频段不均衡，损害长视频理解；② 绝对时间对齐进位置编码，长视频下时间位置 ID 过大过稀，且需覆盖各 FPS 的均匀采样数据，训练成本高；③ 仅用单层/单一层级 ViT 特征，视觉-语言对齐不够充分。Qwen3-VL 在架构、数据、训练与后训练上整体升级。

### 方法
- **模型家族**：稠密 **2B / 4B / 8B / 32B** + MoE **30B-A3B / 235B-A22B**（235B 总参、22B 激活）；均为非思考（Instruct）与思考（Thinking）双版本；原生交错上下文 **256K tokens**，通过 YaRN 位置外推可到 **1M tokens（约 2 小时视频）**。
- **三模块架构**：SigLIP-2 视觉编码器（默认 SigLIP2-SO-400M；2B/4B 小模型用 SigLIP2-Large 300M；继续动态分辨率训练，2D-RoPE + 按输入尺寸插值绝对位置嵌入，参考 CoMP）+ 2 层 MLP merger（2×2 视觉特征压成 1 个 token）+ Qwen3 LLM 骨干。
- **三项架构升级**：
  1. **Interleaved MRoPE**：把 t/h/w 三分量**交错**分布到低/高频段，频谱更均衡，改善长视频位置建模；
  2. **DeepStack 跨层融合**：从 ViT **中间三层**抽取视觉特征，经专用 merger 投影后以轻量残差直接加到 LLM **前三层**的 hidden states，不增加上下文长度；
  3. **文本时间戳**：放弃 Qwen2.5-VL 的「绝对时间位置编码」，在视频每个时间 patch 前加显式文本时间戳（如 `<3.0 seconds>`），训练时同时给秒与 HMS 格式，更简单直接地支持视频 grounding/稠密描述。
- **训练目标细节**：从 per-sample loss 改为 **square-root-normalized per-token loss**，平衡文本与多模态 token 贡献。
- **预训练四阶段（Table 1）**：
  - S0 视觉-语言对齐：仅训 merger（ViT/LLM 冻结），**67B tokens**，seq 8192（caption/视觉知识/OCR）；
  - S1 多模态预训练：全参，**~1T tokens**，seq 8192（交错图文、grounding、VQA、STEM、少量视频、纯文本）；
  - S2 长上下文预训练：全参，**~1T tokens**，seq 32768（提高纯文本比例，加入更多视频与 Agent 指令数据）；
  - S3 超长上下文适配：全参，**100B tokens**，seq **262,144**（长视频、长文档）。
- **数据升级**：caption 监督增强；omni-recognition/OCR 覆盖扩大；grounding 归一化 + 3D/空间推理；代码、长文档、时序 grounding 视频语料；Chain-of-Thought 推理与高质量 GUI Agent 交互数据；长文档按最多 256K token 拼接多页保持自然页序。
- **后训练三阶段**：
  1. **SFT**：约 **120 万条**（约 1/3 纯文本、2/3 图文+视频）；非思考用标准格式、思考用 CoT；两阶段序列长度 32K → 256K（含数百页技术文档、教材、**最长 2 小时视频**）；数据经 Query Filtering + Response Filtering（规则 + Qwen2.5-VL 系列 reward 模型多维打分）；Long-CoT 冷启动约 1:1 多模态/文本，且做「多模态必要性过滤」（纯文本模型能答对的视觉数学题丢弃）。
  2. **强到弱蒸馏**：off-policy 教师响应蒸馏 + on-policy 学生自采样与教师 logits 的 KL 对齐，主要用纯文本数据微调 LLM 骨干，提升轻量模型推理。
  3. **RL**：Reasoning RL（约 **30K** 查询、每题 16 条 rollout、过滤通过率 >90% 的易题，**SAPO** 策略梯度算法，规则/代码可验证奖励）+ General RL（指令遵循含 JSON 结构化输出约束 + 偏好对齐；模型奖励用 Qwen2.5-VL-72B / Qwen3-32B），另有工具集成的多轮 RL。

### 结果数据
- **小模型（Table 4；列顺序：2B Thinking / 2B Instruct / 4B Thinking / 4B Instruct / 8B Thinking / 8B Instruct；对照组 GPT-5-Nano high/minimal）**：
  - 视频：MVBench 64.5 / 61.7 / 69.3 / 68.9 / 69.0 / 68.7（对照未报）；**Video-MME w/o sub** 62.1 / 61.9 / 68.9 / 69.3 / **71.8 / 71.4**（GPT-5-Nano 66.2 / 49.4）；**MLVU M-Avg** 69.2 / 68.3 / 75.7 / 75.3 / 75.1 / **78.1**（69.2 / 52.6）；LVBench 47.6 / 47.4 / 53.5 / 56.2 / 55.8 / 58.0；Charades-STA mIoU 56.9 / 54.5 / 59.0 / 55.5 / 59.9 / 56.0；VideoMMMU 54.1 / 41.9 / …（4B/8B 行见原表）。
  - 综合：MMMU 61.4 / 53.4 / 70.8 / 67.4 / 74.1 / 69.6（GPT-5-Nano high 75.8）；MathVista mini 73.6 / 61.3 / 79.5 / 73.7 / 81.4 / 77.2（71.5 / 40.9）。
  - 对比：Qwen2.5-VL-3B（上一节 Table 8）Video-MME w/o sub 61.5、MVBench 67.0、MLVU 68.2；Qwen3-VL-8B-Instruct 为 71.4 / 68.7 / 78.1，**视频理解提升明显**。
- **中模型（Table 3，32B 与 30B-A3B，Instruct/Thinking）**：Video-MME w/o sub 最高 **79.6**（其中 77.3 / 76.6 等）、MLVU M-Avg 最高 **82.3**、LVBench 最高 **64.5**、MVBench 最高 **73.2**、Charades-STA 最高 **63.5**；VideoMMMU 最高 **79.0**。文字侧：32B-Instruct 在 MMLU-Pro 78.6、AIME-25 66.2；30B-A3B-Instruct 在 AIME-25 69.3。
- **旗舰（Table 2，235B-A22B Thinking / Instruct）**：MMMU **80.6 / 78.7**；MMMU-Pro 69.3 / 68.1；MathVista 85.8 / 84.9；MathVision 74.6 / 66.5；视频：MVBench **75.2 / 76.5**、Video-MME w/o sub **79.0 / 79.2**、MLVU M-Avg **83.8 / 84.3**、LVBench **63.6 / 67.7**、Charades-STA **63.5 / 64.8**、VideoMMMU **80.0 / 74.7**、MMVU 71.1 / 68.1。报告称在长视频评测（尤其 MLVU）上达到或超过 Gemini-2.5-Pro。
- **评测细节**：视频评测中 Charades-STA 按 4 fps 采样，其余按 2 fps；长上下文可原生 256K，外推 1M（约 2 小时视频）。

### 意义（含局限）
- 意义：Qwen3-VL 把开源 VLM 推到「稠密 2B–32B + MoE 30B-A3B/235B」全家族，原生 256K 交错上下文；三项架构改动（交错 MRoPE、DeepStack、文本时间戳）都直接针对长视频/多层级对齐；后训练把 SFT、强到弱蒸馏、推理/通用 RL 结合，还保留思考/非思考双模式；小模型 4B/8B 在视频基准上大幅超过 Qwen2.5-VL-3B/7B，对 12GB 本地部署非常有吸引力。
- 局限：① 报告为技术报告（厂商自评为主，部分对比基线数字标注来自其技术报告，存在口径差异）；② 超大模型（235B/32B）难以本地消费，小模型（2B/4B）在综合 MMMU 等仍明显低于旗舰（4B-Instruct MMMU 67.4 vs 235B-Instruct 78.7）；③ 思考模式输出长、延迟高，评测采样超参因模型尺度而不同（小模型 temperature=1.0 等），复现需严格对齐；④ 视频/多模态偏好与幻觉、安全等系统性分析仍有限；⑤ 文本时间戳增加少量上下文开销；长视频仍依赖帧率采样（2–4 fps）与 token 预算。

### 对 VideoQC 的启发
1. **12GB 机器上 4B/8B 是 T3.2 的直接升级路线**：Qwen3-VL-8B-Instruct 的 Video-MME w/o sub 71.4、MLVU 78.1、MVBench 68.7，显著高于现用 Qwen2.5-VL-3B（61.5 / 68.2 / 67.0）；4B 4-bit 约 2.5–3GB、8B 4-bit 约 5–6GB，均在 3080Ti 11.6GB 内，可先用 4B/8B 复跑 dev10 观察 AUC 与语义样本 `5000831` 是否改善。
2. **文本时间戳比 8 帧无时间信息更适合视频 QC**：Qwen3-VL 改用 `<3.0 seconds>` 显式时间戳；我们的 `score_frames` 目前只传 PIL 帧列表，未带时间戳。升级时应改用 `qwen-vl-utils` 以视频/带 fps 的帧组输入，或在提示词中给每帧时间，才能让 flicker/frozen/subject_drift 判定利用时序结构。
3. **DeepStack/多层级特征的启示**：Qwen3-VL 用 ViT 中间三层注入 LLM 前三层；映射到 VideoQC 的 P3 LoRA，可在 Qwen-VL 上做**分维度结构化适配**（如 T1–T7 各自轻量头/条件），而不是只把 7 维说明塞进 prompt——与 DiT 的 adaLN-Zero/条件注入结论一致。
4. **思考/非思考与输出稳定性**：Qwen3-VL Thinking 推理更强但输出长、成本高；VideoQC 的 T3.2 需要稳定 JSON 与低延迟，优先试 Instruct 模式，并保留我们「分数→标签」确定性推导与 schema 校验；如需更强推理可试 Thinking 但必须控制 max tokens 与采样超参（报告对小模型用 temperature=1.0/top_p=1.0）。
5. **蒸馏/RL 思路可复用到 P3/P4**：Qwen3-VL 用强到弱蒸馏 + 可验证奖励 RL + 模型奖励偏好对齐；VideoQC 样本很少，P3 可先用 GBDT/规则做弱监督（类比冷启动），再对 8B LoRA 做小规模 pairwise/DPO，并用 KL 约束防 reward hacking（与 Flow-GRPO 结论一致）。

---

## 10. 横向总结：9 篇如何串成 VideoQC 的知识地图

1. **生成侧（为什么视频会有质量问题）**：Flow Matching / Rectified Flow 解释「路径弯曲 + 步数不足 → 离散化误差 → 细节/时序退化」，DiT 说明架构容量（Gflops）与条件注入决定上限；这给 VideoQC 的启示是**任何跨样本质量比较都要固定或记录 NFE/solver/模型容量**，否则 T1/T4/T6 的差异可能只是采样预算差异。
2. **评测侧（质量怎么量、怎么信）**：VBench 提供 16 维拆解与逐维人工对齐范式；VideoScore 提供 37.6K 五维人工数据与训练出的 judge，且证明**纯 CLIP/SSIM 类特征只在少数维度有效、跨维度甚至负相关**；Qwen2.5-VL 报告说明强 VLM 依赖原生动态分辨率、原生动态帧率/时间建模与 768 帧级 token 预算，且其 DPO 只做图文、视频未做偏好对齐；Qwen3-VL 进一步用交错 MRoPE、DeepStack 与显式文本时间戳，并把小模型 4B/8B 的视频能力大幅推高（8B Video-MME 71.4 vs Qwen2.5-VL-3B 61.5）。我们的 dev10 结果正好复现这一点：T2.1 有方向（AUC 0.875），T3.1 失败，T3.2 3B 零样本不可靠 → 必须把指标当弱特征 + 人工对齐 + 分维度校准，同时给 VLM 足够帧数/时间戳，并优先尝试 4B/8B。
3. **偏好与优化侧（怎么把指标变成 reward/选择）**：Diffusion-DPO 给出 pairwise loss、β/KL 正则与隐式 reward；Flow-GRPO 给出在线 RL、KL 抑制 reward hacking、多奖励平衡与步数偏差；VideoScore Table 8 / Diffusion-DPO Supp S8 给出 BoN 收益递减与条件性。对应 VideoQC 的 P3（GBDT→小 VLM LoRA）与 P4（Best-of-N、过优化）路线。

### 对当前项目的三条直接行动建议
- **P1 收口**：T2.1/T3.1/T3.2 保持「弱特征 + 不进硬门禁」；T3.2 先按 Qwen2.5-VL/Qwen3-VL 报告改成更多帧 + 带时间戳/视频输入，再在同一 dev10 上比 Qwen2.5-VL-3B vs **Qwen3-VL-4B/8B-Instruct**（4-bit）与多次采样，再扩标 15–20 条。
- **P2 数据**：沿用 VideoScore/VBench 的标注规范（逐维单独标、预标注纠错、20% 抽检、IAA），用 60 条子集构造校准包，避免 10 条样本下直接定阈值。
- **P3/P4**：reward 训练必须带 KL/β 或参考模型锚定；评测同时报 T1–T7 分项、跨 seed 多样性、NFE/步数分层；BoN 画「N vs 人工抽检胜率」与多样性曲线，设 N 上限与最低维度阈值。

---

## 11. VideoScore-v1.1 + Qwen3-VL-4B 在 VideoFeedback 上的实测结果（2026-12-21）

> **数据**：VideoFeedback 60 条全量（`data/processed/clips.jsonl`，5 维逐维人工评分 1–4）+ dev10 子集（10 条含 bad/usable verdict）
> **硬件**：远程 RTX 3080 Ti 11.6GB · Python 3.12.11 · torch 2.13.0+cu132 · transformers 5.27.1
> **原始结果**：`results/videoscore_dev10.json` · `results/videoscore_all60.json` · `results/videoscore_qwen3vl4b_dev10.json` · `results/videoscore_qwen3vl4b_all60.json`
> **完整报告**：`results/reports/videoscore_qwen3vl4b_report.md`
> **复跑脚本**：`scripts/run_videoscore.py`（VideoScore）· `scripts/run_videoscore_qwen3vl.py`（Qwen3-VL 生成式评分）· `scripts/gen_videoscore_report.py`（报告生成）

### 评测口径统一
两者都输出 5 维 float ∈ [1.0, 4.0]，mean = 5 维均值，对比指标用 Spearman 排名相关性（aggregate mean vs human_sum + 逐维 Spearman + verdict 分桶 gap）。

| 维度 | human_scores key | VideoScore 输出 | Qwen3-VL 输出 |
|---|---|---|---|
| VQ（视觉质量） | visual_quality | VQ | VQ |
| TC（时序一致性） | temporal_consistency | TC | TC |
| DD（动态程度） | dynamic_degree | DD | DD |
| TVA（文视对齐） | text_to_video_alignment | TVA | TVA |
| FC（事实一致性） | factual_consistency | FC | FC |

### 模型差异
- **VideoScore-v1.1**（TIGER-Lab）：Mantis-Idefics2 3B 回归头，37.6K 条 VideoFeedback 五维人工数据训练；4-bit NF4 量化 GPU 4.17GB，24–48 帧采样，官方 `REGRESSION_QUERY_PROMPT`，每视频 1–4s。
- **Qwen3-VL-4B-Instruct**（Alibaba）：生成式评分（LLM 先观察再按锚点评分），无 VideoFeedback 偏好对齐；4-bit NF4 GPU 2.71GB，16 帧采样，自行设计的 `expert judge + 5 维 anchor` prompt，`do_sample=True temperature=0.7 top_p=0.9 max_new_tokens=512`，每视频 3–6s。

### 核心结果

| 模型 | 数据集 | n | aggregate Spearman ρ vs human_sum | p | verdict gap (good - bad mean) |
|---|---|---:|---:|---:|---:|
| **VideoScore-v1.1** | **all60** | 60 | **+0.815** | 0.0000 | **+0.517** ✓ |
| VideoScore-v1.1 | dev10 | 10 | +0.881 | 0.0008 | +0.745 ✓ |
| **Qwen3-VL-4B** | **all60** | 60 | **-0.233** | 0.0728 | **-0.147** ✗ |
| Qwen3-VL-4B | dev10 | 9 | +0.089 | 0.8199 | -0.155 ✗ |

**逐维 Spearman（VideoScore all60）**：FC(+0.789) > VQ(+0.772) > TC(+0.722) > DD(+0.493) > TVA(+0.292)。**TVA（文视对齐）最弱**，frame-based 模型对文本语义理解受限。

**维度对齐（同一条 clip 上 VideoScore vs Qwen3-VL）**：dev10 上大多负相关——VQ -0.548、TC -0.359、DD +0.104，说明两者评分方向完全不同。

### 结论
1. **VideoScore-v1.1 完美对齐人工评分**：60 条全量 Spearman ρ=+0.815，verdict 分桶中 bad(n=24) mean=1.908 vs good(n=36) mean=2.425，gap=+0.517 方向正确。这是 VideoQC 目前最可靠的自动化质量指标。
2. **Qwen3-VL-4B 完全反了**：all60 ρ=-0.233，gap=-0.147（bad 被评得比 good 还高）。Generative LLM zero-shot 评分偏向**场景审美**（觉得马戏团/狙击手场景「酷」给高分），而非 **AI 视频生成技术质量**。
3. **Qwen3-VL prompt 两轮演化**：第一轮 simple prompt（只给维度定义 + 格式要求，无 CoT）→ 9/9 输出固定 mean=1.600 模式化分数 ρ=-0.277；第二轮加 CoT observation + 5 维 anchor 定义 + do_sample=True + max_new_tokens=512 → 终于有分布（1.4–2.7）但方向仍反。**结论：generative LLM 做 zero-shot 视频质量评分需要大量 prompt 工程 + 可能 few-shot 示例，且仍难以和专用回归模型 PK。**
4. **VideoScore 各维度强弱**：FC(+0.789) > VQ(+0.772) > TC(+0.722) > DD(+0.493) > TVA(+0.292)，TVA（文视对齐）最弱，frame-based 模型对文本语义理解受限。

### 工程坑点（已修复）
- **Mantis + transformers 5.27.1 兼容补丁**：`/root/Mantis/mantis/models/idefics2/modeling_idefics2.py` 三处改动——①两处 `tie_weights(self):` → `def tie_weights(self, *args, **kwargs):`（L1785/L2068）；② `DynamicCache.from_legacy_cache` 已移除，try/except fallback + `past_key_values.get_usable_length` 加 `if past_key_values is not None else 0`；③ `config.pad_token_id` 属性不存在 → `getattr(config, "pad_token_id", None)`；④ 所有 from_pretrained 加 `use_kernels=False`（transformers 5.27 默认启用 kernels 会触发 HF 429 API 限流）。
- **Qwen3-VL 正确加载类**：`AutoModelForCausalLM` 不认识 `Qwen3VLConfig`，必须用 `Qwen3VLForConditionalGeneration.from_pretrained()`（config.json architectures 指定）。
- **VideoScore 输出顺序**：输出是 VQ, TC, DD, TVA, FC 五个 float（不是 human_scores 的 key 名），脚本里 `DIM_MAP` 做映射。

### 对 VideoQC 的启发
1. **VideoScore-v1.1 可直接做 VideoQC 上游参考指标**：dev10/all60 的 Spearman 都很高，且 verdict 分桶方向正确，比自研 T1–T7 的任何单一维度都可靠。可在 P2 偏好数据标注中作为校准包的「自动弱监督」参考，用其 mean 分桶做初步 verdict。
2. **Qwen3-VL-4B 不适合 zero-shot 视频质量评分**：想继续用 VLM 做 QC，需（a）few-shot 示例（给 2–3 条「好视频帧 → 高分」「坏视频帧 → 低分」的 in-context 例子）；（b）或用 VideoFeedback 小数据（如 60 条）做 LoRA 微调回归头；（c）或把质量评分转成 pairwise preference（视频 A vs B 哪个好 → 更适合 LLM 结构）。直接让 LLM 输出 [1.0, 4.0] 技术质量分数是它的弱项。
3. **TVA（文视对齐）维度需要补 T3 语义代理**：VideoScore TVA ρ=+0.292 是 5 维最弱，说明 frame-based 模型对文本语义理解受限。VideoQC 的 T3 语义模块（CLIP-I + Qwen2.5-VL/Qwen3-VL 代理）正好补这个短板，两个方向互补。
4. **transformers 5.27 环境锁定**：当前 5.27.1 下 Mantis/VideoScore 能跑通但有补丁；换 transformers 版本可能再炸。建议在 venv README 里记录补丁内容 + `use_kernels=False`，避免未来升级踩同样的坑。

---

## 12. P1 Decision v0.6 → v0.7 → v0.8 演进（2026-12-22）

### 背景
v0.6（T1.2 主导权重）Spearman vs VideoScore mean=+0.585，但低质量分析发现：
- 24 条 human bad 中 7 条被 accept（如 `3003801` hs=7 VS=1.96 P1=0.873 accept）
- 4 条 reject 中 3 条不是 human bad（误杀率 75%）
- 根因：T1.2 只测时序，静态稳定 + 语义崩的 clip 被误 accept

### v0.7：T3.1 语义短路
- 规则：`T3.1_clip_i_norm ≤ 0.10 → 强制 reject`
- 效果：bad 召回 17→18/24，但 good 误杀 3→4（`7002235` hs=11 T3.1=0.000 被误杀）
- 结论：单维度语义短路 ROI 有限，T3.1 信号本身不可靠

### v0.8：VideoScore fallback gate
- 规则：
  - `P1 accept 但 VS mean ≤ 1.967 → 降级 retry`（VS 判 bad 但 P1 放过）
  - `P1 reject 但 VS mean ≥ 2.474 → 升级 retry`（VS 判 good 但 P1 误杀）
- 效果：
  - decision 分布：accept37/retry19/reject4 → accept32/retry23/reject5
  - bad 召回 18→20/24，good 误杀 4→3
  - binary accuracy 0.783→**0.800**
- 触发的典型 clip：
  - `8000454` hs=8 VS=1.614 accept→retry ✅
  - `3000397` hs=8 VS=1.958 accept→retry ✅
  - `4000393` hs=14 VS=2.584 reject→retry ✅（误杀修复）

### 关键结论
1. **T1.2 主导权重必须配 fallback**：纯时序特征无法区分「静态但内容崩」和「静态且内容好」
2. **VideoScore fallback 是最大增益**：accuracy +0.017，bad 召回 +2，误杀 -1
3. **VS 阈值边界 clip**：`3002539`（VS=1.884, hs=12）落在 bad 区间但 human 不差，属于 gold 分歧样本

### 工程
- 产物：`results/reports/p1_decision_v08_evolution.md` + `scripts/recompute_decision.py`
- 复跑：`cd videoqc && python3 scripts/recompute_decision.py`

## 13. VLM 全链路「卡死」真相与修复（2026-12-22）

### 根因：不是卡死，是崩溃
把 `run_p1_report.py --vlm-semantic` 挂到远程 3080Ti 复现并插桩 `[VLM] starting / done` 后确认：

- 之前诊断的「CPU 预处理卡死」是误判。实际是 `pipeline.py` 里 v0.8 的 VideoScore fallback gate
  **写在 `meta` 字典定义之前**（`b928292` 引入）：`vs_mean = meta.get("videoscore_mean")` →
  第一条 clip 就抛 `UnboundLocalError`。
- 进程在 `score_frames` 返回后立即退出，日志停在「加载权重」之后，于是看起来像卡死、0 clip。
- 为什么 `run_vlm_dev.py` 能跑：它不走 `score_video`，直接用 `score_frames`，绕开了这段代码。

### 修复
1. `videoqc/pipeline.py`：先构造 `meta`，再执行 fallback gate；新增 `score_video(..., videoscore_mean=...)`
   显式入参并写入 `meta["videoscore_mean"]`（此前没有任何路径能填这个字段）。
2. `configs/metrics.yaml`：版本 0.7 → 0.8，补上 commit message 里声称但实际漏掉的
   `videoscore_bad_threshold: 1.967` / `videoscore_good_threshold: 2.474`。
3. 测试：新增 `test_videoscore_gate_uses_passed_mean` 回归用例；同步 `test_vlm_judge.py`
   里过期的配置断言（v0.5→v0.8、3 采样→1、12 帧→8）。全量 41 测试通过。

### 远程验证：全量 60 条 `--vlm-semantic`
- 耗时 1104.6s（约 18s/clip，含 CLIP/T1/T4 全部 P1 指标），60/60 出结果；
- `T3.2_vlm_rubric` 59 条有效（`vf_test_7003885` 无 prompt → `not_applicable`）；
- decision 分布（未喂 VideoScore gate）：accept 35 / retry 19 / reject 6；
- 把 `videoscore_all60.json` 的 mean 离线回填后：accept 32 / retry 23 / reject 5，
  4 条被 gate 改写（`3000397`、`8000454`、`3002539` accept→retry；`4000393` reject→retry），
  与 v0.8 离线模拟一致；bad(hs≤10) 24 条中 18 条非 accept。
- 产物：`results/reports/p1_scores_vlm_all60.json` / `p1_report_vlm_all60.md`。

### 语义指标现状（59 条，n_samples=1、8 帧、evidence_first）
| 维度 | ρ vs human_sum | p |
|---|---:|---:|
| prompt_alignment | +0.224 | 0.088 |
| temporal_quality | +0.254 | 0.052 |
| subject_consistency | +0.175 | 0.184 |
| artifact_level | +0.177 | 0.179 |

### artifact_level 新发现：证据与打分自相矛盾
即使锚点已细化为 1–5 级（`efd9029`），在 `evidence_first=True` 下仍有 **27/59** 条
evidence 写「无伪影 / 无穿模…」但 `artifact_level ≥ 4`（如 `3003801` evidence=「无文字，无伪影，画面为静态插画」→ 5 分）。
分布仍然饱和：52×5、4×2、3×3。
→ 结论不变：**artifact_level 目前不能当画质指标用**；下一步若要修，方向是「打分前强制对齐 evidence
与分数（规则校验/重采样）」或干脆从 rubric 里移除该维度、改用像素域 T4。

### 结论
1. 「VLMJudge 卡死」已闭环：是 v0.8 的一个 Python 作用域 bug，不是模型/硬件问题；
2. `score_video(vlm=True)` 全链路现在可稳定跑全量；`--vlm-semantic` 可重新作为主评估入口；
3. 语义维度对人工分的相关性仍在 0.17–0.25，只适合当弱信号（当前权重 0.1/0.05），
   真正的 decision 增益仍来自 VideoScore fallback gate。

## 14. VideoScore 接入 pipeline 全链路（2026-12-22）

### 改动
- 新增 `videoqc/judge/videoscore.py`：把离线 `scripts/run_videoscore.py` 的口径封装成可复用模块
  （Mantis-Idefics2 `Idefics2ForSequenceClassification` 4-bit nf4、48 帧 av 均匀抽帧、原 QUERY_TEMPLATE、
  `sample_frames` 与离线逐行一致），`score_videoscore(video, prompt, model_dir=, max_frames=)` 返回 5 维 + mean。
  模型目录优先级：参数 > `VIDEOQC_VIDEOSCORE_MODEL` > `/root/.cache/huggingface/models/TIGER-Lab/VideoScore-v1.1`；
  无 CUDA / 缺依赖时抛异常，由 pipeline 降级为「不启用 gate」。
- `videoqc/pipeline.py`：新增 `score_video(..., videoscore=True|None)` 开关（也可 `VIDEOQC_ENABLE_VIDEOSCORE=1`
  或 `configs/metrics.yaml` 的 `videoscore.enabled`）；算完把 mean 写入 `meta.videoscore_mean`、完整 5 维写入
  `meta.videoscore`，随后照常走 v0.8 fallback gate。调用方显式传 `videoscore_mean` 时不重复推理。
- `configs/metrics.yaml`：新增 `videoscore: {enabled: false, model_dir, max_frames: 48}`。
- `scripts/run_p1_report.py`：新增 `--videoscore`；json 增加 `videoscore` 汇总块（n/mean/min/max、
  Spearman vs human_sum、gate 后 decision 分布、gate 触发事件）；md 头部加一行 VideoScore 摘要 + 专门的
  「VideoScore fallback gate」小节。`--reanalyze-only` 也能从旧 json 读回 `videoscore.enabled`。
- 测试：新增 3 条（自动打分写 meta + gate / 默认关闭 / 失败降级），44 测试全通过。

### 远程验证（3080Ti，`--vlm-semantic --videoscore`）
- dev10：10/10 出 `videoscore_mean`，耗时 352s（首条含模型加载 133s，其余 ~1–5s/clip），ρ vs human_sum=0.881。
- 全量 60：耗时 1344.7s，60/60 全部有 VS mean（mean=2.2175，1.5813–2.7687），
  ρ vs human_sum=**+0.816**（与离线 60 条 +0.815 一致）。
- gate 触发 4 条，与离线 v0.8 模拟**完全一致**：
  - `3000397` VS=1.9578 accept→retry
  - `8000454` VS=1.6141 accept→retry
  - `3002539` VS=1.8859 accept→retry
  - `4000393` VS=2.5781 reject→retry
- 端到端 decision（pipeline 真实输出）：未启 gate 35/19/6 → 启 gate **accept 32 / retry 23 / reject 5**；
  bad(hs≤10) 召回 18/24 → **20/24**，good 误杀 4→3，binary accuracy 0.783→**0.800**。
- 与离线 `videoscore_all60.json` 逐条对比：最大偏差 0.013（bf16/量化非确定性），无一条跨过 1.967/2.474 阈值
  造成 gate 结论变化；仅 `3000397`（1.9578 vs 1.9641）等本就落在阈值内的保持同侧。
- 产物：`results/reports/p1_scores_full_all60.json` / `p1_report_full_all60.md`。

### 结论
1. v0.8 的 fallback gate 现在是真的全链路可用了：一条命令 `run_p1_report.py --vlm-semantic --videoscore`
   即可产出带 VideoScore 校正的 accept/retry/reject；
2. VideoScore 进 pipeline 后每 clip 只多 ~1–5s（60 条总耗时 1104→1345s，+22%），但把 bad 召回 +2、误杀 -1，
   ROI 明显高于任何 VLM rubric 维度；
3. 注意：VideoScore 权重只在远程 `/root/.cache/huggingface/models/TIGER-Lab/VideoScore-v1.1`（12GB 卡 4-bit 约 9.6GB 显存），
   本地 macOS 无 GPU 会自动降级为不启用 gate；`vlm_judge` 与 `videoscore` 同时开时显存峰值约 9.7GB，未 OOM。

## 15. P1 收尾三件（2026-12-22，本地 CPU）

### 15.1 T5.1 OCR 延后
- 查 60 条 prompt 文字线索：严格口径 **2/60（3.3%）**（`6001604` 广告牌、`6000388` "Message: 15 years"）；
  VLM `text_rendering` 非 null 5/60，但与 prompt 线索交集仅 1 条，其余 4 条为 VLM 误报（prompt 无文字要求）。
- 结论：样本量 1–2 条既算不出 CER 也无统计意义 → T5 继续标 unavailable，留待 P2 扩标若加文字类 prompt 再启用。
- 本机已有 tesseract（仅 eng 语言包），届时 `pip install pytesseract` 或下载 `chi_sim.traineddata` 即可，纯 CPU。

### 15.2 artifact_level：停止推导 low_quality
- 最新全链路 60 条（Qwen3-VL-4B, evidence-first, 8 帧, n=1）：`artifact_level` 分布 5:52、3:3、2:4、None:1；
  其中 **52/59 条 evidence 明写「无伪影/无穿模/无明显伪影」却打 ≥4 分**（100% 自相矛盾）。
- 结合 dev10 v2 评估 AUC=0.333（低于随机），确认 artifact_level 不可作画质指标。
- 代码：`vlm_judge.derive_failure_labels()` **不再由 artifact_level 推导 `low_quality`**（分数仍保留在 scores 里）；
  测试同步更新，44 tests 通过。`low_quality` 交像素域 T4.1/T4.3 或 VideoScore。

### 15.3 12 条争议样本复核（`results/reports/dispute_review_v1.md`）
- 争议定义：human bad(hs≤10) / VideoScore mean >1.967 共 9 条 + VideoScore ≤1.967 / human >10 共 3 条。
- 用 `load_frames(16 帧, max_side=320)` 做 4×4 接触表逐条目视，对照 human 5 维 / VS 5 维 / P1 decision：
  - 9 条 human bad 中 **7 条目视明显坏片**（语义缺失或结构崩坏：3005701 只有门、4003301 只有狗、
    5000831 卡通象卡树无坑、9000281 马头羊身嵌合、3002204 剑逐帧变形、3002312 无尖叫、6000388 亮片非宝石无文字）；
    另 2 条（3000229 轮滑鞋轮子熔接、7000837 吉普无修车）边界但 bad 合理 → **human 金标可靠，不改**。
  - 3 条 VS bad / human 不差：`3002539`（真实感强的巴黎咖啡馆，VS VQ=1.35）为 **VS 误判**，human 12 合理；
    `6001115`（绿幕抠像边缘+过曝+静止+水印，VS 1.83、P1 reject 0.367）与 `6001069`（金字塔 f12 构图突跳+划痕，VS 1.93）
    目视支持 VS，human 偏宽，建议人工复核是否降 bad。
- 诊断：VideoScore 盲区是「内容/事实错误」（VQ/TC 高、TVA/FC 低但拉不动 mean）；VLM `prompt_alignment≤2` 已抓到多数语义缺失，
  但当前权重仅 0.1、未进 decision gate。后续可离线模拟「pa≤2 兜底降档 / frozen 低+pa≤2 降档」后再考虑 v0.9。
- README 顶部状态、路线图、快速开始、测试数（44）已同步刷新。
