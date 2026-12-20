# VideoScore / VideoFeedback 精读：用 37.6K 多维人工评分训练视频生成评测器

> **论文全名**：*VideoScore: Building Automatic Metrics to Simulate Fine-grained Human Feedback for Video Generation*（v3 PDF 首行标题为 `VIDEOSCORE: ...`；数据集名 **VideoFeedback**，模型名 **VideoScore**）
> **arXiv**：[2406.15252](https://arxiv.org/abs/2406.15252)（v3，2024-10-14）· **会议/年份**：EMNLP 2024
> **机构**：University of Waterloo、Tsinghua University、Stardust.AI、University of Toronto、AI2（Xuan He、Dongfu Jiang 共同一作；通讯作者 Xuan He、Dongfu Jiang、Wenhu Chen）
> **PDF 文件**：`VideoScore_2406.15252.pdf` · 项目主页：<https://tiger-ai-lab.github.io/VideoScore/>
> **说明**：单篇精读文档，项目总览与 9 篇横向对比见 [`../reading_notes.md`](../reading_notes.md)。所有数字、模型名均回原文 v3 全文核对；与 notes 的差异及原文自身不一致集中在 §4.3。

---

## 1. 背景与问题

### 1.1 现状：生成模型在跑，评测指标没跟上

2023–2024 年 T2V 模型密集出现（Sora、Runway Gen-2、Lumiere、Pika、Luma、Kling、Emu Video、Stable Video Diffusion 等），但生成视频仍普遍存在不自然、不一致、幻觉等伪影，需要**细粒度指标用于评估**和**稳健的 reward 用于 RLHF**。原文 §1 把现有指标的问题归为四类（原文编号里 `(2)` 出现了两次）：

1. **分布级指标不能评单个输出**：FVD、IS 只在分布上比较，无法给单条视频打分。
2. **只覆盖单一面向**：CLIP、DINO、BRISQUE 只评视觉质量或文本对齐，覆盖不了运动平滑度、事实一致性等。
3. **只给单一 MOS**：T2VQA、FastVQA、DOVER 只输出一个总分，没有分项子分。
4. **MLLM 直接提示打分与人类相关性低**：VIEScore / VideoPhy 式地用 GPT-4o、Gemini-1.5 提示打分，实验显示与人类评分一致性很低。

此外原文点名 VBench 的 DINO / 光流类自动指标与人类判断相关性偏低：**多数模型的 subject/background consistency 分数超过 97%**，是对当前 T2V 真实能力的「大幅高估」；EvalCrafter 则靠人工评测。并发工作 T2VQA 也训练了人工评分评估模型，但只有单维评分、数据集规模约为本文的 1/4。

### 1.2 根因与本文立场

原文判断：**根本瓶颈是缺少大规模、分维度的人工标注数据**。人类反馈获取成本极高，因此用模型指标去**逼近人类评分**，把工作拆成两半：

- 建数据集 **VideoFeedback**：37.6K 条视频的 5 维人工评分（1 Bad – 4 Perfect）；
- 训练 **VideoScore**：给定 prompt + 视频帧，自动输出 5 维分数，定位为 (1) 给视频模型排榜追踪进展、(2) 在 RLHF（PPO / DPO）中**模拟细粒度人类反馈**的代理（reward model / feedback simulator），与 HPSv2、ImageReward、T2V-Score、T2V-Turbo 等奖励模型工作同线。

## 2. 核心方法

### 2.1 VideoFeedback：数据构建

**Prompt 来源与过滤（§3.1）**

- 取自 VidProM（1.04M 条去重 prompt，来自真实用户输入）；
- 长度过滤：剔除少于 5 词或多于 100 词的 prompt；再做 NSFW 过滤；
- 过滤后随机下采样得到 **44.5K prompts**，其中 **31.6K** 用于生成视频（允许多个视频共用一个 prompt）。

**视频生成与格式统一（§3.1、附录 E）**

11 个 T2V 模型共产出 **33.6K** 条视频，各模型规模/分辨率/时长见 Table 1：

| 模型 | 来源 | 规模 | 分辨率 | 时长 |
|---|---|---:|---|---|
| Pika | VidProM 预生成 | 4.6k | (768, 480) | 3.0s |
| Text2Video-Zero | VidProM 预生成 | 4.6k | (512, 512) | 2.0s |
| VideoCrafter2 | VidProM 预生成 | 4.9k | (512, 320) | 2.0s |
| ModelScope | VidProM 预生成 | 4.5k | (256, 256) | 2.0s |
| LaVie-base | 自行生成 | 3.2k | (512, 320) | 2.0s |
| AnimateDiff | 自行生成 | 1.4k | (512, 512) | 2.0s |
| LVDM | 自行生成 | 3.1k | (256, 256) | 2.0s |
| Hotshot-XL | 自行生成 | 3.2k | (512, 512) | 1.0s |
| ZeroScope-576w | 自行生成 | 2.2k | (256, 256) | 2.0s |
| Fast-SVD | 自行生成 | 1.0k | (1024, 576) | 3.0s |
| SoRA-Clip | 网络收集 | 0.9k | various | 2.0/3.0s |
| **生成小计** | | **33.6k** | | |
| DiDeMo（真实） | 增强数据 | 2.0k | various | 2.0/3.0s |
| Panda70M（真实） | 增强数据 | 2.0k | various | 2.0/3.0s |

全部统一为 **8 fps**、每条 [1–4] 分（Table 1 题注与 §3.2 口径）。帧率处理（附录 E）：高帧率降采样——Pika 24→8 fps、AnimateDiff 23→8 fps、真实视频 30→8 fps；低帧率插帧——Text2Video-Zero 4→8 fps（RIFE）；另把 Pika 视频从 (1088, 640) 裁到 (768, 480) 去掉 "PIKA-LABS" 水印，使模型间不可区分。

**五个评价维度（Table 2、Table 9）**

| 缩写 | 维度 | 原文定义 |
|---|---|---|
| VQ | Visual Quality | clearness / resolution / brightness / color |
| TC | Temporal Consistency | 视频中物体或人物的一致性 |
| DD | Dynamic Degree | 动态变化的程度 |
| TVA | Text-to-Video Alignment | 文本 prompt 与视频内容的对齐 |
| FC | Factual Consistency | 视频内容与常识、事实知识的一致性 |

每维除定义外还配 **error point 检查清单（Table 9）**，几条对下游很关键的细则：
- **VQ Note**：「Some videos have watermark, we can ignore that.」（水印不扣画质分）
- **TC Note**：几乎静止或动态很小的视频，**只要没有 error point 就应评 good**（静止不归 TC 扣分）；
- **DD Note**：只关注动态程度，不看画质和内容；
- **TVA error point (d)**：prompt 里提到的文字若在视频里没有正确显示（如 "No Smoking" 拼错）要扣分；
- **FC Notes**：若 prompt 本身是虚构的（"a dog plays the guitar in the sky"），只判断视频其余内容是否符合常识。

**标注流程与质量控制（§3.2、附录 D/F）**

- 雇佣 **20 名 expert raters**（多为本科/研究生；附录 D：14 人是本科或研究生并列为作者，其余保证付薪），人均标注 **1K–2K** 条；
- 先做带多维度示例的 pilot training，再经**多轮小规模试标**算 IAA（Table 3：Trial 1 `#=30`、Trial 2 `#=100`），κ/α 大致「around 0.4 or 0.5」后认为一致性足够，进入大规模标注；
- 标注期做 **随机抽检**：发现某 rater「unqualified ratio」超标就沟通并复核该段，例如发现若干 rater **偏宽松**、倾向给不合格视频高分，则介入校准；
- 全程约 **4 周**完成 33.6K 条，结论部分写「IAA match ratio gets more than 60%」；标注时只有 **1 (Bad)、2 (Average)、3 (Good)** 三档，**4 (Perfect) 是后补的**（§3.3）。

**4 分与真实视频增强（§3.3）**

- 专家复审全维 3 分的优秀视频，挑出完美者把**某些维度**提到 4 分（尤其 SoRA 与 FastSVD 视频）；
- 另收 **4k 真实视频**（DiDeMo 2k + Panda70M 2k）：选 <5 秒片段保证视频-文本强匹配，同样统一格式，并用**间隔采样帧间的 SSIM 与 MSE 过滤可能静止的视频**（保证 DD 质量），这些视频**五维全给 4 分**；
- 最终 **37.6K = 33.6K 生成 + 4k 真实**作为训练集；留 **760 条**（= 680 annotated + 80 augmented）作测试集；评分分布除 DD 外较均衡（原文 Figure 2）。

### 2.2 VideoScore：模型与两种打分头

- **基座**：Mantis-Idefics2-8B（多图/视频指令微调模型），最多容纳 **128 帧**、支持**原生分辨率**；输入为 prompt + 全部视频帧。
- **提示模板（Table 10）**：让模型扮演视频质量专家，按 5 维各输出 1–4 整数（1 Bad / 2 Average / 3 Good / 4 Real or Perfect），给一个 5 行示例，再附 `"{text_prompt}"` 与帧序列。

**Generative scoring（生成式）**（§4.3）

- 训练模型输出**固定文本格式**的 5 个整数分，推理时用**正则表达式**从文本中抽分，分数对应人工标注的整数档（1–4）；原文未明写该分支的损失函数与抽取失败的处理（需复核原文/官方代码）。

**Regression scoring（回归式）**（§4.3、附录 G）

- 把**语言模型头（LM head）换成线性层**，输出 **5 个 logits**，分别代表 5 个维度的分数；用 **MSE 损失**训练：

$$
\mathcal{L}_{\text{reg}} \;=\; \frac{1}{5}\sum_{k=1}^{5}\left(\hat{s}_k - s_k\right)^2
$$

  （按原文「MSE loss」写出的通用形式，原文未展开系数，是否对 5 维取平均需复核原文/代码。）
- 附录 G 补充：回归训练时把模板改成要求输出 **1.0–4.0 的浮点数**（Table 11，示例 `visual quality: 2.24` 等）。注意这与正文「替换 LM head 为线性层」的表述**存在出入**，且 Table 11 题注写的是「MLLM prompting baseline 与 VideoScore training」，以哪个为准需复核。

**用于 pairwise 的组合分**（Table 5 题注）：把五维分数**简单平均**作为该视频的总分，分高者胜：

$$
\bar{s}(v) = \frac{1}{5}\sum_{k=1}^{5} \hat{s}_k(v), \qquad
\text{Acc}_{\text{pair}} = \frac{1}{N}\sum_{i=1}^{N}\mathbb{1}\!\left[\bar{s}(v_i^{+}) > \bar{s}(v_i^{-})\right]
$$

（按 Table 5 题注「averaged the five aspect scores … the higher one deemed the winner」写成。）

### 2.3 训练细节（§4.3）

- 基座 Mantis-Idefics2-8B，在 **VideoFeedback-train** 上微调；
- 学习率 **1e-5**，训练 **1 epoch**，**8×A100 (80G)**，约 **6 小时**；
- 统一采用 Table 10 模板（回归式按附录 G 改用 Table 11 的浮点模板，见上）；
- 原文未给 batch size、优化器、帧采样/抽帧策略等细节（需复核原文或官方代码）。

### 2.4 评测协议（§4.2）

| 基准 | 规模/来源 | 指标 | 口径要点 |
|---|---|---|---|
| VideoFeedback-test | 760 条（680 annotated + 80 augmented） | 逐维 Spearman ρ | 原文称同时看 label prediction accuracy 与 ρ，但结果表只报 ρ（需复核原文语句）；每维用同维预测分与人类分算相关 |
| EvalCrafter | 2,541 条视频、5 个模型（Pika、Gen2、Floor33、ModelScope、ZeroScope） | 逐维 Spearman ρ | 人工 3 人打 1–5 分 → 求均 → 归一到 [0,1]；VideoScore 只评 Visual / Temporal / T2V Align 三维，去掉 DD 与 FC |
| GenAI-Bench | GenAI-Arena 用户投票的 video preference 数据 | pairwise accuracy | 两两比较，用五维平均分定胜负 |
| VBench | 4 个模型（ModelScope、CogVideo、VideoCrafter1、LaVie）的人类偏好 | pairwise accuracy | 取 5 个 aspect：Technical Quality、Subject Consistency、Dynamic Degree、Motion Smoothness、Overall Consistency；每个 aspect 子采样 **100 条唯一 prompt**；五维平均分定胜负 |

Spearman 相关按标准定义计算（原文只写 "Spearman's ρ"，未给公式）：

$$
\rho = 1 - \frac{6\sum_i d_i^2}{n(n^2-1)}
$$

**Baselines（Table 4 全表）**

- 特征型 9 个：VQ 用 PIQE、BRISQUE（逐帧算取均值）；TC 用 CLIP-sim、DINO-sim（相邻帧特征余弦）、SSIM-sim（相邻帧 SSIM）；DD 用 MSE-dyn、SSIM-dyn（均匀抽 4 帧，相邻帧 MSE / SSIM 均值）；TVA 用 CLIP-Score（逐帧图文余弦再平均）、X-CLIP-Score（整段视频特征）；FC 没有特征指标。连续输出按 **Table 12** 离散化为 1–4 档，如 CLIP-sim↑：≥0.97 为 4、[0.9,0.97) 为 3、[0.8,0.9) 为 2、其余为 1。
- MLLM prompting：LLaVA-1.5-7B、LLaVA-1.6-7B、Idefics、Gemini-1.5-Flash / Pro、GPT-4o，用 Table 10 模板直接打分；原文称 Idefics2、Fuyu、Kosmos-2、CogVLM、OpenFlamingo 无法给出合理输出而排除（与 Table 4 列名冲突，见 §4.3）。

## 3. 实验设置与关键结果

### 3.1 主结果：VideoFeedback-test 逐维 Spearman ρ（Table 4）

| 方法 | VQ | TC | DD | TVA | FC | 平均 |
|---|---:|---:|---:|---:|---:|---:|
| Random | −3.1 | 0.5 | 0.4 | 1.1 | 2.9 | 0.4 |
| PIQE | −17.7 | −14.5 | 1.2 | −3.4 | −16.0 | −10.1 |
| BRISQUE | −32.4 | −26.4 | −4.9 | −8.6 | −29.1 | −20.3 |
| CLIP-sim | 21.7 | 29.1 | −34.4 | 2.0 | 26.1 | 8.9 |
| DINO-sim | 19.4 | 29.6 | −37.9 | 2.2 | 24.0 | 7.5 |
| SSIM-sim | 33.0 | 30.6 | −31.3 | 4.7 | 30.2 | 13.4 |
| MSE-dyn | −20.3 | −24.7 | 38.0 | 3.3 | −23.9 | −5.5 |
| SSIM-dyn | −31.4 | −29.1 | 31.5 | −5.3 | −30.0 | −12.9 |
| CLIP-Score | −10.9 | −10.0 | −14.7 | −0.3 | −0.3 | −7.2 |
| X-CLIP-Score | −3.2 | −2.7 | −7.3 | 5.9 | −2.0 | −1.9 |
| LLaVA-1.5-7B | 9.4 | 8.0 | −2.2 | 11.4 | 15.8 | 8.5 |
| LLaVA-1.6-7B | −8.0 | −4.1 | −5.7 | 1.4 | 0.8 | −3.1 |
| Idefics2 | 4.2 | 4.5 | 8.9 | 10.3 | 4.6 | 6.5 |
| Gemini-1.5-Flash | 24.1 | 5.0 | 20.9 | 21.3 | 32.9 | 20.8 |
| Gemini-1.5-Pro | 35.2 | −17.2 | 18.2 | 26.7 | 21.6 | 16.9 |
| GPT-4o | 13.6 | 17.6 | 28.2 | 25.7 | 30.2 | 23.0 |
| **VideoScore (gen)** | **86.2** | 80.3 | **77.6** | 59.4 | 82.1 | **77.1** |
| **VideoScore (reg)** | 84.7 | **81.5** | 68.4 | **59.5** | **84.6** | 75.7 |
| Δ over best baseline | +51.0 | +50.9 | +39.6 | +32.8 | +51.7 | +54.1 |

（平均列为五维算术平均，原表直接给出；Δ 行以「两种打分头中的最佳 vs 各维最佳基线」计。）

**解读**

- **对基线是碾压级**：gen 平均 77.1，比最强基线 GPT-4o（23.0）高 **54.1**；reg 平均 75.7。逐个维度看，最佳基线分别是 VQ Gemini-1.5-Pro 35.2、TC SSIM-sim 30.6、DD MSE-dyn 38.0、TVA Gemini-1.5-Pro 26.7、FC Gemini-1.5-Flash 32.9，VideoScore 高出 32.8–51.7。
- **gen 与 reg 各有胜场**：gen 在 VQ（86.2 vs 84.7）与 DD（77.6 vs 68.4）领先，TC 略低（80.3 vs 81.5）；reg 在 TC（81.5 vs 80.3）与 FC（84.6 vs 82.1）领先，TVA 几乎持平（59.5 vs 59.4）。域内逐维相关 gen 平均更高（77.1 vs 75.7），但跨基准排序 reg 全面更好（见 §3.3–3.4）。
- **特征指标是「单维专才」**：CLIP-sim / DINO-sim / SSIM-sim 只在 VQ、TC、FC 上中等正相关（19–33），对 DD 强负相关（−31 至 −38）、对 TVA 几乎为 0（2.0–4.7）；MSE-dyn / SSIM-dyn 只在 DD 上有正相关（38.0 / 31.5），其余维度多数为负；PIQE、BRISQUE、CLIP-Score、X-CLIP-Score 几乎全维负相关。原文据此认为图像质量/传统特征指标难以迁移到视频评测。
- **TVA 是最难的维度**：两个版本都只有 59.4 / 59.5，显著低于其余四维（68–86）；MLLM 直接提示最好也只有 26.7（Gemini-1.5-Pro）。
- **MLLM 提示打分不靠谱**：平均最高 23.0（GPT-4o），Gemini-1.5-Pro 在 TC 上甚至 −17.2；说明「会看图说话」≠「会给人类对齐的分」。

### 3.2 Pairwise 偏好准确率（Table 5，节选关键行）

| 方法 | GenAI-Bench 视频偏好 | VBench TQ | VBench SC | VBench DD | VBench MS | VBench OC |
|---|---:|---:|---:|---:|---:|---:|
| Random | 37.7 | 44.5 | 42.0 | 37.3 | 40.5 | 44.8 |
| DINO-sim | 31.4 | 49.5 | 51.2 | 24.7 | 55.5 | 41.7 |
| SSIM-dyn | 38.5 | 37.5 | 36.3 | **84.2** | 34.7 | 44.5 |
| Gemini-1.5-Flash | 67.1 | 52.3 | 49.2 | 64.5 | 45.5 | 49.9 |
| Gemini-1.5-Pro | 60.9 | 56.7 | 43.3 | 65.2 | 43.0 | 56.3 |
| GPT-4o | 52.0 | 59.3 | 49.3 | 46.8 | 42.0 | 60.8 |
| VideoScore (gen) | 59.0 | 64.2 | 57.7 | 55.5 | 54.3 | 61.5 |
| **VideoScore (reg)** | **78.5** | **78.2** | **71.5** | 68.0 | **74.0** | **69.0** |
| Δ over best baseline | +11.4 | +17.4 | +20.3 | **−16.2** | +18.5 | +8.2 |

（TQ / SC / DD / MS / OC = Technical Quality / Subject Consistency / Dynamic Degree / Motion Smoothness / Overall Consistency；VBench 原表还有 PIQE、BRISQUE、CLIP-Score 等行，此表只列关键行，全表见原文 Table 5。）

**解读**

- **GenAI-Bench 上 reg 78.5**，比第二名 Gemini-1.5-Flash（67.1）高 11.4；**gen 只有 59.0**，明显低于 Gemini-1.5-Flash，仅略高于 GPT-4o（52.0）。这也是「regression 优于 generation」最直接的证据。
- **VBench 5 维均值**：reg 为 **72.1**（原文 §4.4 与摘要口径），5 维中 4 维第一（TQ 78.2、SC 71.5、MS 74.0、OC 69.0）。
- **DD 一项被特征指标反超**：reg 68.0 低于 SSIM-dyn 84.2（Δ −16.2），也低于 MSE-dyn 81.7、BRISQUE 75.5、PIQE 71.0、CLIP-Score 71.3——说明 VBench 的人类偏好里「动得够不够」与 VideoScore 学到的 DD 口径并不一致（也可能等权平均稀释了它）。
- **两个「平均提升」口径要对上**：原文 §4.4 写「4/5 方面最高，平均提升 16.1」，摘要写「超过此前最佳基线 9.6」。用 Δ 行复算：4 个正提升维度的均值为 (17.4+20.3+18.5+8.2)/4 = 16.1；计入 DD 负项后五维净均值为 (17.4+20.3−16.2+18.5+8.2)/5 = 9.64 ≈ 9.6。引用时应注明是哪种口径。

### 3.3 EvalCrafter 跨基准泛化（Table 6，节选关键行）

| 方法 | Visual | Temporal | Text Align |
|---|---:|---:|---:|
| Random | −2.0 | 1.4 | −0.9 |
| EvalCrafter（官方指标） | **55.4** | **56.7** | 32.3 |
| CLIP-sim | 36.0 | 53.5 | 19.2 |
| DINO-sim | 30.6 | 50.3 | 15.3 |
| SSIM-sim（原表拼作 SSIM-im） | 32.4 | 36.9 | 11.4 |
| MSE-dyn / SSIM-dyn | −15.4 / −32.6 | −27.5 / −33.9 | −8.1 / −12.6 |
| CLIP-Score | 18.7 | 11.5 | 35.0 |
| Gemini-1.5-Flash / Pro | 34.9 / 37.8 | −27.8 / −24.1 | 44.8 / **55.1** |
| GPT-4o | 32.9 | 12.5 | 40.7 |
| VideoScore (gen) | 20.8 | 51.3 | 10.7 |
| **VideoScore (reg)** | 42.4 | 51.3 | **59.5** |
| Δ over best baseline | **−13.1** | **−5.4** | +4.4 |

**解读**

- **TVA 胜出**：reg 59.5，比最佳基线 Gemini-1.5-Pro（55.1）高 4.4，也超过 EvalCrafter 官方对齐指标（32.3）——这是摘要把「59.5」与 VideoFeedback-test 的「77.1」并列报告的数字（注意 77.1 来自 gen，59.5 来自 reg）。
- **Visual / Temporal 输给官方指标**：reg 的 Visual 42.4 低于官方 55.4（Δ −13.1）、Temporal 51.3 低于官方 56.7（Δ −5.4）；但 reg 的 Visual 仍高于所有特征/MLLM 基线（最高 Gemini-1.5-Pro 37.8）。
- **gen 在 EvalCrafter 几乎崩掉**：Visual 20.8、Text Align 10.7，只有 Temporal 51.3 与 reg 打平（51.1/51.3 同分），再次说明生成式打分跨分布不稳。
- 跨数据集（5 个模型、2,541 条、不同视频分布）时绝对相关显著低于域内 77.1，是本方法泛化边界的最直接体现。

### 3.4 消融：基座与打分头（Table 7）

| 基座 | 打分类型 | VideoFeedback* | EvalCrafter* | GenAI-Bench | VBench* | 平均 |
|---|---|---:|---:|---:|---:|---:|
| VideoLLaVA-7B | Generation | 71.9 | 9.8 | 42.6 | 46.5 | 42.7 |
| Idefics2-8B | Generation | 73.9 | 11.3 | 50.7 | 53.9 | 47.5 |
| Mantis-Idefics2-8B | Generation | 77.1 | 27.6 | 59.0 | 58.7 | 55.6 |
| Idefics2-8B | Regression | 73.9 | 17.4 | 74.5 | 64.4 | 57.5 |
| **Mantis-Idefics2-8B** | **Regression** | 75.7 | **51.1** | **78.5** | **73.0** | **69.6** |

（`*` 表示该基准多方面的均值：VideoFeedback 为 5 维 Spearman 均值，EvalCrafter 为 3 维均值，VBench 为 5 维均值；GenAI-Bench 本身是单值。）复算校验：71.9/73.9/77.1/73.9/75.7 与 Table 4 的 5 维均值一致；EvalCrafter 的 27.6 = (20.8+51.3+10.7)/3、51.1 ≈ (42.4+51.3+59.5)/3；但 **VBench* 的 73.0 与 Table 5 五维均值复算 72.14（正文 72.1）差 0.86**，需复核原文 Table 7 口径。

**解读**

- **基座**：专门做视频理解的 VideoLLaVA-7B 反而最差（42.7）；换 Mantis-Idefics2-8B 后 gen 从 47.5 提到 55.6（+8.1），reg 从 57.5 提到 69.6（+12.1，即原文摘要的「gain of 12.1」）。原文归因于 Mantis 的多图/多帧能力（128 帧、原生分辨率）。
- **打分头**：同基座下 reg 比 gen 平均高 10.0（Idefics2）和 14.0（Mantis）；但单一 VideoFeedback-test 上 gen 77.1 高于 reg 75.7，而 EvalCrafter（51.1 vs 27.6）、GenAI-Bench（78.5 vs 59.0）、VBench（73.0 vs 58.7）三项 reg 大幅领先。
- 原文解释：回归头能输出**更细粒度的连续分**而不是 4 个离散标签，因此排序/偏好类指标更稳；作者据此选 Mantis + regression 为最终方案。

### 3.5 Best-of-K 采样实验（Table 8）

设置（§4.5）：k = 5，用 EvalCrafter 的 **700 条 prompt** 为每个 T2V 模型各生成 5 个候选，选 **五维 VideoScore 平均分最高**者，再用 EvalCrafter 指标评「随机选 1 条」vs「best 1 条」，700 条均值如下：

| T2V 模型 | random | best-of-5 | 变化 |
|---|---:|---:|---:|
| AnimateDiff | 72.79 | 70.83 | **−1.96** |
| HotShot-XL | 46.83 | 69.52 | +22.69 |
| LaVie-base | 66.99 | 69.86 | +2.87 |
| VideoCrafter2 | 61.23 | 60.77 | **−0.46** |
| VideoCrafter1 | 54.32 | 60.76 | +6.44 |
| ModelScope | 55.09 | 58.17 | +3.08 |
| ZeroScope-576w | 50.39 | 59.12 | +8.73 |
| LVDM | 44.61 | 43.16 | **−1.45** |

（「变化」列由本文复算；「Average」列直接抄自 Table 8，原文未说明其聚合口径——它与 Visual/Temporal/Motion/T2V Align 四项算术均值不一致，例如 HotShot-XL 四项为 53.69/57.56/58.85/51.52 而 Average 记 46.83，需复核原文 Table 8。）

**解读**

- 原文结论是「大多数 EvalCrafter 分数在 best-of-5 后提升」；实际 **8 个模型中 5 升 3 降**：升幅最大的是最弱的 HotShot-XL（+22.69）与 ZeroScope-576w（+8.73），而基线最强的 AnimateDiff（72.79，降 1.96）、VideoCrafter2（降 0.46）以及 LVDM（降 1.45）**反而下降**。
- 选优只依据「五维等权平均」，与 EvalCrafter 的评测维度（Visual / Temporal / Motion / T2V Align）并不一致，且 DD 被等权计入；这给「reward 选优 ≠ 真指标提升」提供了一个早期信号（强模型上尤其明显）。

### 3.6 标注一致性（Table 3）与附录排行榜（Table 13）

**Table 3 IAA（Match Ratio / Fleiss' κ / Krippendorff's α）**

| 轮次 | 指标 | VQ | TC | DD | TVA | FC |
|---|---|---:|---:|---:|---:|---:|
| Trial 1 (`#=30`) | Match Ratio | 0.733 | 0.706 | 0.722 | 0.678 | 0.633 |
| | Kappa | 0.369 | 0.414 | 0.413 | 0.490 | 0.265 |
| | Alpha | 0.481 | 0.453 | 0.498 | 0.540 | 0.365 |
| Trial 2 (`#=100`) | Match Ratio | 0.787 | 0.699 | 0.913 | 0.570 | 0.727 |
| | Kappa | 0.088 | 0.562 | 0.565 | 0.125 | −0.089 |
| | Alpha | 0.078 | 0.579 | 0.620 | 0.205 | −0.106 |

- Match Ratio 在 0.570–0.913 之间，结论「>60%」基本成立，但 **Trial 2 的 TVA 为 0.570** 略低于 60%。
- 真正的一致性问题在 **κ/α**：Trial 1 五维 κ 0.265–0.490、α 0.365–0.540，对得上正文「around 0.4 or 0.5」；但 **Trial 2 的 VQ（κ=0.088、α=0.078）、TVA（κ=0.125、α=0.205）、FC（κ=−0.089、α=−0.106）几乎无一致性**，只有 TC、DD 较稳（κ 0.562 / 0.565，α 0.579 / 0.620）。也就是说「κ 约 0.4–0.5 才扩标」只在 Trial 1 与 TC/DD 成立，画质（VQ）与文本对齐（TVA）、事实性（FC）的高一致性并不成立——但原文 §3.2 仍以「足够一致」推进了大规模标注。

**Table 13 排行榜（附录 J，200 条自采 prompt）**

- 共 18 个模型（表中 19 行，Morph Studio 重复列了一次）：Kling 以 81.83 居首（VQ 84.63、TC 82.49、DD 85.10、TVA 74.29、FC 82.65），OpenSora-v1.2 69.85 次之，VideoCrafter-2 66.23、Gen-2 65.74、PikaLab 65.72，AnimateDiff 57.33、ModelScope 52.45、LVDM 47.20、ZeroScope_576w 44.69 垫底。
- **DD 与其它维的张力**：垫底的 LVDM（DD 72.75）、ZeroScope_576w（DD 73.76）、AnimateDiff（DD 73.46）在 DD 上都高于 PikaLab（65.17）和 VideoCrafter-2（67.04），但 TC/FC 极低（AnimateDiff TC 41.89、FC 40.69；LVDM TC 44.01、FC 27.25；ZeroScope TC 39.65、FC 29.27）。附录 I 的相关分析也显示：**VQ 与 TC 相关 0.6，DD 与其余维度相关都很低**（Figure 6）。

## 4. 意义与局限

### 4.1 贡献（作者自述 + 归纳）

1. **数据**：VideoFeedback 是首个 37.6K 级（33.6K 生成 + 4k 真实）多维人工评分数据集，5 维 1–4 分、11 个生成模型、20 名专家标注，号称比 T2VQA 数据集大 4 倍，且开放训练/测试划分与 IAA/checklist 细节（Table 3/9）。
2. **模型**：VideoScore（Mantis-Idefics2-8B + 生成/回归双打分头）在四个基准上全面领先既有指标与 MLLM 提示法：VideoFeedback-test 平均 77.1（+54.1）、GenAI-Bench 78.5（+11.4）、VBench 五维均值 72.1、EvalCrafter TVA 59.5（+4.4）。
3. **做法上的可复用结论**：多帧基座（Mantis vs Idefics2/VideoLLaVA）显著有效；回归头优于纯文本生成式打分（平均 69.6 vs 55.6）；人工分项标注 + 错误检查清单是让 VLM 评视频可用的关键。
4. **定位**：把评测器明确定位为「人类反馈模拟器 / reward 代理」，服务于 RLHF、DPO、Best-of-N 等偏好优化场景，并给出 leaderboard（Table 13）。

### 4.2 局限与边界

**作者自述（附录 B：Risks and Limitation）**

- 标注仍含错误，可能损害数据集整体质量；IAA 只在少量试标样本（Trial 1 n=30、Trial 2 n=100）上计算，未必代表全量标注的真实一致性；VideoScore 仍可能输出不符合预期的分数（作者列为未来工作）。

**数据/表格体现的边界（归纳）**

- 跨数据集泛化有限：EvalCrafter 的 Visual 42.4 低于官方 55.4、Temporal 51.3 低于 56.7；VBench 的 DD 被 SSIM-dyn 反超（68.0 vs 84.2）；Best-of-5 有 3/8 模型不升反降。
- 生成式与回归式互有胜负：域内逐维相关 gen 更高（77.1 vs 75.7），跨基准排序 reg 更高（GenAI-Bench 78.5 vs 59.0；EvalCrafter 27.6→51.1）；摘要混引了两种打分头的数字（77.1 来自 gen、59.5 来自 reg）。
- TVA 绝对相关仍偏低（≈59.5），说明「文本-视频对齐」远未解决；FC 在域内 84.6 但对应标注本身 κ 为负（Trial 2）。
- 评测依赖的「人类参考」本身噪声不小（IAA 的 κ 在 VQ/TVA/FC 上很低），760 条测试集来自自家标注分布，域内 77.1 与域外 42–60 的落差应一并引用。

**分析（非作者自述）**

- 5 维里 **DD 被当成「越高越好」**：pairwise 用五维简单平均、Best-of-5 用五维简单平均，而 Table 13/Figure 6 显示 DD 与画质/一致性是 trade-off（弱模型 DD 反而高）。这很可能稀释了强模型的优势，也是 Best-of-5 在强模型上退步的候选原因之一。
- 打分头差异可能部分来自「粒度」而非「能力」：gen 只输出 1–4 整数，大量并列会压低 pairwise 准确率；reg 输出连续值减少并列，天然更适合排序。两者在 VideoFeedback-test 上差距只有 1.4（77.1 vs 75.7），提示「gen 不如 reg」主要体现在偏好/排序类指标。
- 原文未报告 reward hacking / 过优化的专门实验（只有 Best-of-5 的 EvalCrafter 分数），把它当 reward 用于 RL 训练时的过优化风险仍是空白；5 维也不覆盖音频/音画同步，不单独覆盖 OCR（文字渲染只作为 TVA 的一个 error point）。

### 4.3 核对备注（与 reading_notes 的差异、原文自身不一致）

1. **「60 条/包、20% 抽检」在原文查无依据**：reading_notes 写「60 条/包 20% 抽检」，但原文只写了 pilot training、两轮试标 IAA（Trial 1 `#=30`、Trial 2 `#=100`）与标注期 "random checks"（未给比例、未给包大小）。扩标建议中不要再引用「60 条/包 20% 抽检」为原文结论。
2. **Table 8 下降的模型不止 2 个**：notes 只列了 AnimateDiff（72.79→70.83）与 VideoCrafter2（61.23→60.77），原文还有 **LVDM（44.61→43.16）** 下降；上升的除 HotShot-XL、LaVie-base、ZeroScope-576w 外，还有 **VideoCrafter1（54.32→60.76）与 ModelScope（55.09→58.17）**。
3. **「κ 约 0.4–0.5 才敢扩标」只在部分成立**：原文写 "values around 0.4 or 0.5"，对应 Trial 1 五维与 Trial 2 的 TC/DD；Trial 2 的 VQ κ=0.088、TVA κ=0.125、FC κ=−0.089（α 0.078 / 0.205 / −0.106）。
4. **原文内部不一致**：
   - §4.1 写 Idefics2 因无法给出合理输出被排除，但 Table 4 的 MLLM Prompting 行仍列有 "Idefics2"（平均 6.5），Table 5/6 列的是 "Idefics1"；需复核原表列名到底指哪一版。
   - Table 7 的 VBench*（Mantis reg）为 73.0，而 Table 5 五维均值复算为 72.14（正文 72.1）。
   - Table 8 的 "Average" 列与四个子维度算术均值不一致，聚合口径原文未说明。
   - 附录 G 说回归训练用 Table 11 的浮点模板，但 Table 11 题注写的是「MLLM prompting baseline 与 VIDEOSCORE training」；正文又说回归是把 LM head 换成线性层——模板到底给谁用需复核。
   - Table 1 中 SoRA-Clip 的引用写作 `(OpenAI, 2024b)`（Sora 博客），疑为笔误，需复核。
5. **许可口径**：原文附录 C 写 VideoFeedback 以 **MIT** 许可发布；项目 README 记录 HuggingFace `TIGER-Lab/VideoFeedback` 标注为 **Apache-2.0**。引入数据时以 HuggingFace 数据卡为准，并留意 VidProM 为 CC BY-NC 4.0、EvalCrafter 未找到许可、GenAI-Bench 为 MIT、VBench 为 Apache 2.0。
6. **标题写法**：v3 PDF 首行标题为 `VIDEOSCORE: Building Automatic Metrics ...`，reading_notes 写作「VideoScore / VideoFeedback: ...」；二者指同一篇，正式引用请用原文标题。

## 5. 对 VideoQC 的启发

> 以下在 reading_notes 的 4 条基础上扩写；每条给出「原文证据 → VideoQC 具体动作（对应 T1–T7 / P0–P4）」。

### 5.1 打分头：T3.2 / P3 应加回归头（或期望分），并对生成式解析做一致性监控

- **证据**：Table 7 四基准均值 Mantis reg 69.6 vs gen 55.6（+14.0），同基座 Idefics2 reg 57.5 vs gen 47.5（+10.0）；GenAI-Bench 78.5 vs 59.0、EvalCrafter 51.1 vs 27.6、VBench 73.0 vs 58.7；但 VideoFeedback-test 逐维相关 gen 77.1 > reg 75.7（仅差 1.4）。原文认为 reg 的优势是「细粒度连续分」，而 gen 只输出 1–4 整数。
- **对应现状**：VideoQC 的 T3.2 现在是「Qwen-VL 输出 JSON → 解析 → 阈值」：Qwen2.5-VL-3B 4-bit 分数几乎只在 1 和 5 两档（AUC 0.50、`5000831` 未检出）；Qwen3-VL-4B 的 `artifact_level` 10/10 饱和为 5；Qwen3-VL-8B 的 `subject_consistency` 4/4 drift 全给 5；Qwen3-VL-4B 还出现 1/30 解析失败（生成退化重复）。这与原文「离散档位丢粒度、生成式跨分布不稳」是同一类问题。
- **可执行动作**：
  1. **P3 加标量回归头**：在 Qwen-VL LoRA 上对 5–7 个 rubric 各接 1 个线性头（每维一个标量），MSE/Huber 损失，先把 P0 的 1–5 rubric 线性映射到 [0,1]（对应原文 1.0–4.0 连续分），同时保留生成式 JSON 分支作对照；上线前在 dev10 记录「解析失败率 + 生成式 vs 回归式 的 AUC / Spearman」。
  2. **轻量替代（P1 即可做）**：若暂不训回归头，用多次采样（现在 `n_samples=3`）在 1–5 档上的概率加权期望分 $\hat s=\sum_{k=1}^{5} k\,p_k$ 代替硬解析 argmax；并在报告中记录每维分数的 **std / 熵**，std < 阈值即判为「分数坍缩」（可自动捕获取 4B artifact 全 5、8B subject 全 5 这类失效）。*（期望分是对原文回归头思想的近似，原文未使用，属我们的工程建议。）*
  3. **分工不变**：原文自身也显示单模型并非全维通吃（reg 的 DD 68.4 在 VBench 上低于 SSIM-dyn 84.2 与 MSE-dyn 81.7；EvalCrafter Visual 42.4 低于官方 55.4），所以 T2 主体漂移继续以 T2.1 为主、VLM 作辅助/教师（与 README 的 dev10 结论一致）。

### 5.2 特征定位：T1–T4 的纯特征指标只作 GBDT 弱特征，不做单指标门禁

- **证据**：Table 4 中每个特征指标最多只在 1 个维度上有中等正相关、其余接近 0 或强负：CLIP-sim VQ 21.7 / TC 29.1 / DD −34.4 / TVA 2.0 / FC 26.1；DINO-sim TC 29.6 / DD −37.9 / TVA 2.2；SSIM-sim VQ 33.0 / TC 30.6 / DD −31.3；MSE-dyn 与 SSIM-dyn 仅在 DD 正相关（38.0 / 31.5），其余多为负；PIQE、BRISQUE、CLIP-Score、X-CLIP-Score 几乎全负。Table 6 同型（CLIP-sim TC 53.5 但 Visual 36.0、TVA 19.2；MSE-dyn/SSIM-dyn 全负）。
- **对应现状**：dev10 中 T2.1（CLIP ViT-B/32 相邻帧余弦）对 `subject_drift` AUC 0.875（v2 多标签重算 1.0）——这是像「CLIP-sim 在 TC 的 29.1」那样**单一维度有效**的信号；T3.1 CLIP-I 对 `semantic_mismatch` 无效（AUC 0.542），与原文 CLIP-sim TVA 2.0、CLIP-Score TVA −0.3 一致；T4.1 sharpness 与人工 `visual_quality` 负相关（ρ=−0.466，噪声抬高 Laplacian 方差），与原文 PIQE/BRISQUE 在 VQ 上负相关（−17.7 / −32.4）同构。
- **可执行动作**：
  1. **P3 GBDT 特征契约**：每个 T#.# 同时入模均值/min/std（如 T2.1 的 `adj_mean`、`adj_min`、`adj_std`），让树模型自己学方向，不预设「相似度越高越好」；对每个特征记录单特征 AUC 与 permutation importance，凡「只在一维有效、其他维为负」的特征（典型：T1.3 `temporal_jitter` 同时与人工 TC ρ=−0.527、与 DD ρ=+0.439）不得进入可解释加权总分，只能作弱特征或条件特征。
  2. **P1 报告加指标间相关矩阵**：原文 Figure 6 显示 VQ 与 TC 相关 0.6、DD 与其余维度相关很低；我们应实测 T1/T2/T4/T6 之间的 Spearman 相关，若 >0.7 则在 P3 中做去共线（正则化/特征裁剪），避免 T1 时序与 T6 运动被重复计权（正面回应 notes 第 2 条的「静止刷高」风险）。
  3. **T2 补 DINO-sim 对照**：原文 DINO-sim 的 TC 29.6 只比 CLIP-sim 29.1 高 0.5，说明换 DINO 不是万能药；建议把 DINO-sim 作为 T2 的候选特征在 dev10 与扩样上实测，而不是直接替换 T2.1。
  4. **T4 门禁降级**：参考 PIQE/BRISQUE 的失败，T4.1 sharpness/T4.3 exposure 保持特征角色；low_quality 判定口径需在标注指南中按原文 VQ checklist（a）–（f）：模糊、过低分辨率、斑点/黑块、畸变、光学属性不稳、色彩闪烁；并明确「水印不扣画质分」（原文 VQ Note），避免与 T5 混淆。

### 5.3 动态维度：T6 用「区间/门控」而非单调加分；T1 不因静止扣分

- **证据**：Table 9 DD Note 只关注动态程度、与画质解耦；Figure 6 显示 DD 与其他维相关很低；Table 13 中弱模型 DD 反而更高（LVDM 72.75、ZeroScope_576w 73.76、AnimateDiff 73.46，而它们的 TC 39.65–44.01、FC 27.25–40.69）；Table 5 VBench DD 上 SSIM-dyn 84.2 远超 VideoScore reg 68.0（Δ −16.2）；Table 8 用五维等权平均做 Best-of-5，强模型 AnimateDiff/VideoCrafter2/LVDM 反而降分。
- **对应现状**：README 记录 P0 后 `frozen_ratio` 阈值从 0.10 调到 0.50、`frozen` flag 从 5 条降到 1 条，且人工 `visual_quality` 并不因低运动扣分（ρ=+0.196, p=0.134）。这与原文 TC Note「几乎静止但无 error 就应评 good」完全一致：**静止不是 TC 问题，是 DD/运动问题**。
- **可执行动作**：
  1. **T1 口径**：T1 各指标（frame_ssim、flow_warp_error、temporal_jitter、flicker）不因运动少而扣分；在 `configs/metrics.yaml` 中保留「低运动样本的 T1 正常评分」注释级说明（或测试用例），防止未来把 frozen 与 flicker 混在一起。
  2. **T6 合成方式**：在 P3 reward 合成里，T6 不要做单调线性加分；用分段/门控：低于下界（静态，如 `frozen_ratio` 高）扣分 → 中间区间中性 → 极高运动与 T1 联合惩罚（运动大但 warp error/jitter 高）；或让 GBDT 直接学 T6 与目标标签的非单调关系，并画 PDP/ICE 曲线确认单调性假设。
  3. **P4 Best-of-N**：对照「五维等权平均」「按 T1–T7 加权」「最低维阈值门控（如 T6 低于下界直接淘汰、T3.2 语义不达标淘汰）」三种选优策略，并像原文 Table 8 那样按「强/弱模型」分开报告，避免只看总体均值。

### 5.4 标注与 IAA：P0/P2 的校准包怎么做

- **证据**：原文流程 = 带示例的 pilot training → **两轮试标 IAA**（Trial 1 n=30、Trial 2 n=100）→ 标注期随机抽检与即时纠偏（发现偏宽松 rater 就复核该段）→ 4 周完成；Table 3 显示 Match Ratio 0.570–0.913，但 Trial 2 的 VQ κ=0.088、TVA κ=0.125、FC κ=−0.089 几乎无一致性，TC/DD 较稳（κ 0.562/0.565）；附录 D：14/20 标注者是学生且为作者，其余付薪以保证认真度；附录 F：UI 上常驻各维定义 + error checklist + Good/Average/Poor 示例视频。**（注意 notes 的「60 条/包、20% 抽检」原文无此说法，见 §4.3。）**
- **对应现状**：VideoQC 现有 10 条 v2 复评（usable 5 / fixable 0 / bad 5）只够冒烟；60 条子集已从 VideoFeedback test/annotated 拉取，正好可做首个校准包。
- **可执行动作**：
  1. **60 条校准包按「两轮试标」组织**：每轮 ≥30 条，至少 2 名标注者重叠；每维单独算 Match Ratio + Fleiss' κ（或 Krippendorff's α，按 nominal/ordinal 注明）；Match Ratio 只能看粗一致性，**κ < 0.4 的维度先停扩标**，补 checklist 与锚点示例后再复测。
  2. **偏宽松校正**：每 10 条夹入 2 条已知 bad 样本（原文发现部分 rater 倾向给不合格视频高分并做了介入校准），把「over-lenient rate」作为 rater 质控指标。
  3. **ordinal 而非分类**：原文 1–4 是有序标签（1 Bad / 2 Average / 3 Good / 4 Perfect），且 4 分是复审抬升 + 4k 真实视频全 4，分布不平衡；VideoQC 做 IAA、Spearman、训练目标时都应把 rubric 当**有序变量**（用加权 κ / ordinal α / Spearman），不要当 5 类分类算 accuracy。
  4. **维度分工与锚点**：原文表明最不稳的是 VQ 与 TVA/FC，最稳的是 TC/DD；VideoQC 在 `docs/annotation_guide.md` 中应给 T4（画质）和 T3（语义对齐）更多锚点示例（每档 2–3 个确定性例子），T1（时序）与 T6（运动）可用文字规则为主。

### 5.5 五维 → T1–T7 的映射与缺口（P1 / P2）

| VideoFeedback 维度 | VideoQC 对应 | 可借鉴的原文细节 | 缺口/注意 |
|---|---|---|---|
| VQ | T4（sharpness / exposure / locked 等）+ 部分 T5 | Table 9 VQ 六类 error point；**水印忽略** | 我们 4B/8B 把水印误报为 `text_error`，T5 需区分「prompt 要求的文字」与平台水印 |
| TC | T1 时序 + T2 主体 | TC 同时覆盖主体一致、消失/出现、跳切、卡顿、局部形变；「近乎静止无 error 仍评 good」 | T1 与 T2 在原文是同一位；VideoQC 拆分是正确的，但要注意 T1/T2 共线（原文 VQ–TC 0.6 的相关也提醒我们测共线） |
| DD | T6 运动（flow_magnitude / frozen） | 与画质解耦、trade-off 维度 | 不做单调加分；与 T1 联动约束 |
| TVA | T3 语义（T3.2 VLM rubric） | **error point (d)：prompt 中文字须正确渲染（"No Smoking" 拼错要扣分）** | 这段直接支持把 **T5 OCR 作为 T3 / TVA 的子判据**；P2 应增加「文字渲染失败」标签（如 `text_render_mismatch`），与 `text_error` 区分 |
| FC | 暂无 | 虚构 prompt 时只判其余内容是否符合常识；error point 分静态（违反常识/物理属性）与动态（反重力、逆关节） | 建议作为 P2 候选标签 `commonsense_violation` / `physics_violation`，先只记录不门禁，用 VLM evidence 或人工确认 |
| （无） | T7 音画 | — | 原文 5 维不含音频/音画同步，T7 无现成口径可借，需完全自建标注指南与指标 |

### 5.6 数据与评测协议（P1 / P2）

1. **扩样分层**：VideoFeedback 的 11 个生成模型分布很不均（4.6k–0.9k），且 4 分主要来自后补的真实视频与复审的完美视频；从 `TIGER-Lab/VideoFeedback` 扩到 100–200 条时按「模型来源 × 五维档位」分层，并单独记录 test/annotated（680）与 augmented（80）的来源，避免把 4 分当均衡类别。
2. **域内 vs 域外双报**：原文自家测试 77.1，但 EvalCrafter 的 Visual 42.4 < 官方 55.4、Temporal 51.3 < 56.7，VBench DD 68.0 < SSIM-dyn 84.2——**域内高分不等于域外可用**。VideoQC 的 dev10 AUC（n=10）只能算域内信号；P1 至少准备一个小型域外校验（如同一批视频做人工降质变体，或换 prompt 来源），并像原文 Table 4/5/6 一样**逐维报 Spearman / pairwise**，不只报总分相关。
3. **评测工具的选型**：原文提示「无参考图像质量指标逐帧平均」不适合生成视频（PIQE/BRISQUE 全负）、CLIP 余弦在文本对齐上几乎无信号（TVA 2.0 / −0.3 / 5.9），只有「视觉质量/时序一致性」类特征有弱到中等正相关——这支持 VideoQC 把 T1/T2/T4 像素/CLIP 特征定位为 GBDT 输入、把 T3/T5 与 T7 的语义/文字/音画判断交给 VLM 或专用模型（OCR）。
4. **算力对照**：原文 8B 全量微调是 8×A100-80G、6 小时；VideoQC 主力是 3080 Ti/3090 12G，P3 只能走 QLoRA（2B/4B）路线，8B 更适合作为教师/离线标注（与 README「8B 用于语义/闪烁/伪影或 P2 教师」的判断一致）。

## 6. 参考资料

- [VideoScore 论文（arXiv:2406.15252）](https://arxiv.org/abs/2406.15252)
- [VideoScore 项目主页](https://tiger-ai-lab.github.io/VideoScore/)
- [VideoFeedback 数据集（HuggingFace，TIGER-Lab/VideoFeedback）](https://huggingface.co/datasets/TIGER-Lab/VideoFeedback)
- 原文引用的关键对比与相关工作（均见原文 References）：Mantis（Jiang et al., 2024a，arXiv:2405.01483）、VidProM（Wang and Yang, 2024，arXiv:2403.06098）、GenAI Arena / GenAI-Bench（Jiang et al., 2024b，arXiv:2406.04485）、VBench（Huang et al., 2023，arXiv:2311.17982）、EvalCrafter（Liu et al., 2023b）、T2VQA（Kou et al., 2024，arXiv:2403.11956）、VIEScore（Ku et al., 2023，arXiv:2312.14867）、VideoPhy（Bansal et al., 2024）
- 奖励/对齐相关工作（原文 §2.3 引用）：T2V-Score（Wu et al., 2024，arXiv:2401.07781）、T2V-Turbo（Li et al., 2024c）、HPSv2（Wu et al., 2023b，arXiv:2306.09341）、ImageReward（Xu et al., 2023，arXiv:2304.05977）、Diffusion-DPO（Wallace et al., 2023）
- 项目内关联文档：[`../reading_notes.md`](../reading_notes.md)（总览）、[`01_VBench.md`](01_VBench.md)（VBench 评测口径对照）
