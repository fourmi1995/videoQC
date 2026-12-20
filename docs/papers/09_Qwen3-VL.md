# Qwen3-VL 精读：交错 MRoPE、DeepStack 与文本时间戳

> **报告全名**：*Qwen3-VL Technical Report*（arXiv:2511.21631v2，42 页）
> **arXiv**：[2511.21631](https://arxiv.org/abs/2511.21631)（v2，2025-11-27；PDF 首页日期 December 1, 2025）
> **机构**：Qwen Team（阿里通义千问团队；原文未列具体单位，§4.6 注明训练基于 Alibaba Cloud PAI-Lingjun）；贡献者名单见 §7
> **来源说明**：原 Desktop 文件夹未附 PDF，本精读补自 arXiv（HTML v2 + PDF）；注：单篇精读文档，项目总览与 9 篇横向对比见 [`../reading_notes.md`](../reading_notes.md)
> **核对说明**：本文所有配置与数字均回原文核对。arXiv HTML v2 只剩 9 张表（Table 1 训练配置、Tables 2–7 纯文本基准、Table 8/9 消融），**多模态宽表未进入 HTML**；小/中/旗舰模型的多模态与视频基准表（PDF Table 2/3/4）按 arXiv PDF 文本核对，并保留「PDF 表号 / HTML 表号」两套编号（见 §3.1）。与 `reading_notes.md` 不一致之处在 §4.3 汇总。

---

## 1. 背景与问题

### 1.1 Qwen2.5-VL 之后需要同时满足的三件事

原文摘要与 §1 把目标写成三条支柱（原文 (i)–(iii)）：

1. **纯文本不退化**：多模态模型应在语言基准上追平甚至超过纯文本对应模型（"multimodal models are expected to match or surpass their text-only counterparts on language benchmarks"）；
2. **真正的长上下文**：原生 256K token 交错窗口（文本 + 图像 + 视频），在长文档与长视频上做到忠实保留、检索与交叉引用；
3. **更强的多模态推理**：单图、多图、视频任务上的综合推理（MMMU、MathVista、MathVision 等）。

### 1.2 Qwen2.5-VL 的三处瓶颈

| # | 瓶颈 | 原文出处 | 具体表现 |
|---|---|---|---|
| ① | **MRoPE 频段不均衡** | §2.1 | 把 embedding 维度切成 temporal (t) / horizontal (h) / vertical (w) 三块并各配不同旋转频率，导致频谱不均衡；后续研究显示这会**降低长视频理解基准表现** |
| ② | **绝对时间编码的两难** | §2.3 | Qwen2.5-VL 用 time-synchronized MRoPE 把时间位置 ID 直接绑定到绝对时间：(1) 长视频下时间位置 ID **过大且过稀疏**，损害长时序理解；(2) 要学好必须覆盖各种 fps 的**均匀分布采样**，训练数据构造成本显著上升 |
| ③ | **视觉–语言对齐层次单一** | §1 item 2、§2.2、摘要 | 原文以「引入 DeepStack，利用 ViT 多层特征做跨层融合、增加多层级融合」来表述由此带来的改进；**原文并未逐字写「Qwen2.5-VL 只用单层/单一层级 ViT 特征」**——该说法是 `reading_notes` 的归纳推断，需复核 PDF §1/§2 原文表述 |

此外还有优化与数据层面的问题：多模态训练容易挤压语言能力（§1 用 per-sample loss，改为 **square-root-normalized per-token loss** 以平衡文本与多模态贡献）；数据覆盖不足以支撑 grounding、长文档、视频时序、代码与 Agent；后训练未区分「直答」与「思考」两种使用场景。

**一句话立场**：Qwen3-VL 在架构（位置编码 / 跨层融合 / 时间表述）、预训练配方（四阶段，最长 256K）、数据（九类全面重做）与后训练（SFT → 蒸馏 → RL，分非思考/思考双版本）四层同时升级，并把小模型（2B/4B/8B）也做到与上一代 72B 级模型可比的视频水平（§5.9 原话："enable the Qwen3-VL 8B variant to achieve performance competitive with the significantly larger Qwen2.5-VL 72B model"）。

**原文小笔误**：§2 写 "instantiated in three dense variants (Qwen3-VL-2B/4B/8B/32B)"，但列出四个；§1 与摘要均写「四个稠密 (2B/4B/8B/32B) + 两个 MoE (30B-A3B / 235B-A22B)」，以后者为准。

## 2. 核心方法

### 2.1 模型家族

- **稠密 4 档**：Qwen3-VL-2B / 4B / 8B / 32B；**MoE 2 档**：Qwen3-VL-30B-A3B（总参 30B、每 token 激活约 3B）、Qwen3-VL-235B-A22B（**总参 235B、每 token 激活 22B**）。
- **双模式**：每个尺寸都发布 **Instruct（非思考）** 与 **Thinking（思考）** 两版；后者面向复杂推理。
- **上下文**：原生支持 **256K tokens** 的交错上下文（文本/图像/视频）；在 §5.12.3 的视频 Needle-in-a-Haystack 中，经 **YaRN 位置外推**到 1M tokens（约 2 小时视频）仍保持 99.5% 准确率。
- **骨干**：全部基于 Qwen3 系列；235B 旗舰在多数语言基准上超过其纯文本对应模型（§2 原文，核对见 §3.5）。
- **许可**：结论段声明全家族以 Apache 2.0 开源。

### 2.2 三模块架构与视觉编码器

- **沿用 Qwen2.5-VL 的三模块**：视觉编码器 → MLP 视觉–语言 merger → LLM 解码器（Figure 1）。
- **视觉编码器**：采用 **SigLIP-2** 架构（Tschannen et al., 2025），从官方预训练权重初始化后**继续以动态输入分辨率训练**；为支持动态分辨率，使用 **2D-RoPE** 并按输入尺寸**插值绝对位置嵌入**（做法参考 CoMP, Chen et al., 2025）。
  - 默认 **SigLIP2-SO-400M**；**2B/4B 等小规模 LLM 改用 SigLIP2-Large (300M)**。
  - 注：§5.12.1 把「继续训练后的视觉编码器」称为 **Qwen3-ViT**，并与「原始 SigLIP-2」对比（消融见 §3.4）——§2 与 §5.12.1 的命名需对照阅读。
- **Merger**：沿用 2 层 MLP，把 **2×2 视觉特征压成 1 个 visual token**，输出维度对齐 LLM hidden size；另设**专用 merger** 支持 DeepStack。

### 2.3 三项架构升级

**① Interleaved MRoPE（§2.1）**
- 问题：Qwen2-VL 引入的 MRoPE 把维度分块给 t/h/w 并各配旋转频率 → 频谱不均衡。
- 做法：将 t、h、w 三个分量**交错（interleaved）分布到 embedding 各维度**（引 Huang et al., 2025），使每条时空轴在**低/高频段都被均匀表示**。
- 效果：缓解原频谱偏置，显著改善视频的长程位置建模。

**② DeepStack 跨层融合（§2.2）**
- 来源：借鉴 DeepStack（Meng et al., 2024），但区别于原版「堆叠多尺度视觉输入」，这里扩展为**从 ViT 中间层的三个不同层级抽取视觉 token**（原文只说 "three distinct levels"，未给具体层号）。
- 做法：三个层级的特征各经**专用 merger** 投影为 visual token，然后通过**轻量残差直接加到 LLM 前三个 decoder 层的 hidden states** 上；**不增加上下文长度**。
- 目的：同时保留低层到高层的视觉信息，增强细粒度视觉–语言对齐（§5.12.2 消融显示 InfoVQA/DocVQA 等受益最大）。

**③ 文本时间戳（§2.3）**
- 放弃 Qwen2.5-VL 的绝对时间 MRoPE，改用**基于文本 token 的时间编码**（引 Chen et al., 2024b）：在**每个 video temporal patch 前**加一个格式化的文本时间戳，例如 `<3.0 seconds>`。
- 训练时同时生成 **秒** 与 **HMS（时:分:秒）** 两种格式，让模型学会解读多种时间码。
- 代价与收益：上下文长度**小幅增加**；换来更精确的时间感知，直接服务于视频 grounding 与 dense captioning 等时间感知任务。

### 2.4 训练目标：square-root-normalized per-token loss

- 原文（摘要 + §1）表述：从 **per-sample loss** 改为 **square-root-normalized per-token loss**，目的是**更好平衡文本与多模态数据在训练中的贡献**；摘要称其「提升多模态性能而不牺牲文本能力」（"boosts multimodal performance without compromising text capabilities"）。
- **原文 HTML 全文仅此两处提及，未给出公式、指数（sqrt）作用对象或权重细节**；如需复现该 loss，需复核 PDF 对应公式/正文（若 PDF 有公式）。

### 2.5 预训练四阶段（Table 1，逐格核对）

| 阶段 | 目标 | 可训练部分 | Token 预算 | 序列长度 | 数据要点（§3.1 原文） |
|---|---|---|---:|---:|---|
| **S0** | Vision-Language Alignment | **仅 merger**（视觉编码器与 LLM 冻结） | **67B** | 8,192 | 高质量 image-caption、视觉知识合集、OCR |
| **S1** | Multimodal Pre-Training | 全参（视觉编码器 + merger + LLM） | **~1T** | 8,192 | 交错图文文档、visual grounding、VQA、STEM、**少量视频**、纯文本 |
| **S2** | Long-Context Pre-Training | 全参 | **~1T** | 32,768 | 纯文本比例提高；VL 数据中**显著增加视频与 Agent 指令跟随数据** |
| **S3** | Ultra-Long-Context Adaptation | 全参 | **100B** | **262,144** | 强聚焦**长视频、长文档**理解 |

### 2.6 预训练数据升级（§3.2，9 类）

- **图像 Caption 与交错图文（§3.2.1）**：用微调过的 **Qwen2.5-VL-32B** 对原始图文对做 recaption；**去重只对 recaption 后的文本**做语义相似度去重（保留视觉多样性）；对视觉 embedding 做聚类以识别分布稀疏概念并定向增广。交错图文：轻量 Qwen scorer 做细粒度领域分类，剔除广告/推广/标题党；book-scale 用微调 **Qwen2.5-VL-7B** 做高精度多模态解析；连续页合并成**最多 256K tokens** 的序列，保持自然页序；剔除纯文本或低对齐片段，超长书序列要求最小页数与最小图文比。
- **知识（§3.2.2）**：覆盖动物、植物、地标、食物、车辆、电子、服装等十余类实体；对长尾分布采用**重要性采样**（高频实体多采、低频保覆盖）；把 alt-text 等稀疏 caption 替换为 LLM 生成的丰富描述。
- **OCR / 文档 / 长文档（§3.2.3）**：**3000 万**自采 OCR 样本，用 OCR 专用模型伪标签 + Qwen2.5-VL 精修（无人工标注）；在 Qwen2.5-VL 支持的 10 种非中英语言之外**新增 29 种**（非中英语言合计 **39 种**，§5.4 原文），合成约 3000 万条多语 OCR 样本并整理 100 万+ 内部真实多语图像；文档解析采集 **300 万 PDF**（Common Crawl，10 种文档类型各 30 万）+ **400 万内部文档**，先用自研版面模型预测阅读顺序与框、再由 **Qwen2.5-VL-72B** 做区域识别；统一两种标注表示 **QwenVL-HTML**（元素级框）与 **QwenVL-Markdown**（仅定位图/表，表格用 LaTeX）；长文档做多页合并解析序列与跨页 VQA。
- **Grounding 与计数（§3.2.4）**：框级（COCO、Objects365、OpenImages、RefCOCO/+/g + 自动合成：Qwen2.5-VL 提候选 → Grounding DINO 与 Qwen2.5-VL 标注 → 质量过滤）；点级（PixMo、检测/分割数据派生、专用高精度指向合成）；计数含直接计数、框计数、点计数；**坐标归一化到 [0,1000]**（与 Qwen2.5-VL 不同）。
- **空间理解与 3D（§3.2.5）**：关系标注、affordance 标签、动作条件查询；3D grounding 用单目图像 + 指代表达 + **9-DoF 3D 包围盒 JSON**，过滤重度遮挡/不准标签并按 Omni3D 统一到虚拟相机坐标系。
- **代码（§3.2.6）**：文本代码复用 Qwen3 / Qwen3-Coder 语料；多模态代码含 UI 截图→HTML/CSS、图→可编辑 SVG、视觉编程题、带图技术问答、流程图/图表/公式→代码或标记。
- **视频（§3.2.7）**：时序感知数据 = short-to-long **dense caption 合成**（时间戳交错的 story-level 描述 + 事件级/片段级细节）与**时空视频 grounding**（物体/动作/人物级）；数据均衡 = 多来源（教学、电影、第一视角等）按标题/时长/类目标签做来源平衡；**长度自适应采样**：按不同序列长度约束动态调整 fps 与最大帧数，避免过稀抽帧或过低空间分辨率。
- **STEM（§3.2.8）**：程序化渲染几何图，产出 **100 万** point-grounding 样本、**200 万** 感知向 VQA、**600 万** 图表 caption；**6000 万+** K-12/本科习题；**1200 万+** 带图 long-CoT 多模态推理样本（强推理模型 rollout + 规则/模型双重校验，rejection sampling 保留难题）；另并入 Qwen3 的语言推理数据。
- **Agent（§3.2.9）**：跨桌面/移动/Web 的 GUI 感知与操作数据（自演化轨迹生产框架 + 人工审校 + CoT 理由增强）；多模态 function calling 轨迹合成；带在线图像/文本搜索工具的 factual lookup 轨迹。

### 2.7 后训练三阶段（§4）

**阶段 1：SFT（§4.2）**
- 规模 **约 120 万条**：**1/3 纯文本**，**2/3 图文 + 视频**；覆盖多语言、单轮/多轮、单图/多图、交错图文（含工具增强图像搜索等 agentic 行为）。
- 两阶段课程：先在 **32K 序列长度训练 1 个 epoch**，再在 **256K 全长度训练 1 个 epoch**（长上下文输入与 32K 采样数据交错）；长上下文材料包括**数百页技术文档、整本教材、最长 2 小时视频**。
- 过滤两段式：**Query Filtering**（Qwen2.5-VL 识别不可验证 query；模糊指令最小改写；删无实质内容的网页 query；评估复杂度与上下文相关性）+ **Response Filtering**（规则：剔除重复/不完整/格式错误/离题/有害；模型：Qwen2.5-VL 系列 reward 模型按 **correctness / completeness / clarity / helpfulness** 多维打分，视觉任务额外核查视觉信息是否被正确使用）。
- **Long-CoT 冷启动（§4.2.2，Thinking 版专用）**：视觉–语言与纯文本样本约 **1:1**；多模态覆盖 VQA/OCR/2D/3D grounding/视频分析，**重点强化 STEM 与 agentic**；三级过滤：难度筛选（基线低通过率或长回答）、**多模态必要性过滤**（Qwen3-30B-nothink 不看图就能答对的视觉数学题直接丢弃）、回答质量清洗。

**阶段 2：强到弱蒸馏（§4.3）**
- Off-policy：教师模型输出做响应蒸馏，帮轻量学生建立基础推理；
- On-policy：学生自采样，**最小化学生与教师 logits 的 KL 散度**；
- 关键点：**蒸馏只用纯文本数据微调 LLM 骨干**，原文称对文本与多模态推理均有显著提升。

**阶段 3：RL（§4.4）**
- **Reasoning RL（§4.4.1）**：数学、代码、逻辑推理、visual grounding、视觉谜题等**规则/代码可验证**任务；数据准备：用 Qwen3-VL-235B-A22B 初步 checkpoint 每题采 **16 条**响应，全错的 query 丢弃，再按任务做预备 RL 剔除提升潜力有限的数据源，最终 **约 3 万条** RL queries；训练时每题采 **16 条**响应，**过滤通过率 >90% 的易题**；算法用 **SAPO**（smooth and adaptive policy-gradient，Gao et al., 2025）；用任务专用格式 prompt 引导输出，**不设显式格式奖励**；对「回答语言与 prompt 语言不一致」施加惩罚以抑制 code-switching。
- **General RL（§4.4.2）**：任务覆盖 VQA、图像 caption、OCR、文档解析、grounding、时钟识别等；优化两个维度：**指令遵循**（内容/格式/长度/结构化输出如 JSON 约束）与**偏好对齐**（有用性、事实准确、风格得体）；另用「反直觉计数、复杂时钟识别」等可验证任务纠正 SFT 阶段习得的错误先验；奖励**混合**：规则奖励（高精度、防 reward hacking）+ 模型奖励（**Qwen2.5-VL-72B-Instruct 或 Qwen3** 作 judge，对照参考答案多轴打分）。
- **Thinking with Images（§4.5，附加能力）**：两阶段——先合成约 **10k** grounding 冷启动样本（以简单两轮 VQA 为主），对 Qwen2.5-VL-32B 做 SFT 训出「think → act → analyze feedback → answer」的视觉 agent 并做多轮工具集成 RL；再蒸馏生成约 **120k** 多轮 agentic 交互数据，用于 Qwen3-VL 自身的冷启动 SFT + 工具集成 RL。奖励三项：答案准确（Qwen3-32B 判）、多轮推理（Qwen2.5-VL-72B 判）、工具调用次数（与 Qwen2.5-VL-72B 离线估计的专家目标对比，防止模型只调一次工具就 hack 前两项奖励）。

**基础设施（§4.6）**：Alibaba Cloud PAI-Lingjun；Megatron-LM 混合并行（TP + PP + CP + EP + ZeRO-1 DP），可扩展到 **10,000 GPU** 规模；部署/评测用 vLLM（PagedAttention）或 SGLang。

## 3. 实验设置与关键结果

### 3.1 评测设置与表号约定

**表号约定**（两份产物编号不同，本文同时标注）：

| 内容 | PDF 表号（42 页完整版） | arXiv HTML v2 表号 |
|---|---|---|
| 预训练四阶段 | Table 1 | Table 1 |
| 旗舰 235B-A22B 视觉/视频基准 | **Table 2** | 缺失（宽表未进 HTML） |
| 中模型 30B-A3B / 32B 视觉/视频基准 | **Table 3** | 缺失 |
| 小模型 2B / 4B / 8B 视觉/视频基准 | **Table 4** | 缺失 |
| 235B / 32B / 30B-A3B / 2B–8B 纯文本对照 | Table 5–10（推断，需复核） | Table 2–7（已核对） |
| Qwen3-ViT / DeepStack 消融 | 按 §5.12.1 / §5.12.2 引用 | Table 8 / Table 9（已核对） |

> `reading_notes` 第 9 篇引用的「小模型 Table 4 / 中模型 Table 3 / 旗舰 Table 2」与 **PDF 表号一致**；但与 arXiv HTML v2 的表号（Table 2–7 为纯文本）错位，引用时须注明来源版本。

**采样超参（§5.11 原文）**：
- Instruct 大/中模型（235B-A22B、32B、30B-A3B）：temperature = 0.7，top-p = 0.8，top-k = 20，presence penalty = 1.5；
- Instruct 小模型（8B、4B、2B）：**temperature = 1.0，top-p = 1.0，top-k = 40，presence penalty = 2.0**；
- Thinking MoE：temperature = 0.6，top-p = 0.95，top-k = 20；Thinking 稠密：temperature = 1.0，top-p = 0.95，top-k = 20，presence penalty = 1.5；
- 最大输出长度 **32,768 tokens**（AIME-25、HMMT-25、LiveCodeBench v6 扩到 **81,920**）。

**视频评测细节（§5.9 原文）**：
- 所有视频基准**每个视频最多 2,048 帧**，且**视频 token 总数不超过 224K**；
- **每帧最大 token 数**：VideoMMMU 与 MMVU 为 **768**，其余基准为 **640**；
- 采样帧率：**Charades-STA 4 fps，其余基准 2 fps**；VideoMMMU 用 **model-based judge**（规则打分不够准）；
- 报告自承对比不完全公平：输入帧数受限——**Gemini 2.5 Pro 512 帧、GPT-5 256 帧、Claude Opus 4.1 100 帧**。

**长上下文测试（§5.12.3）**：视频 Needle-in-a-Haystack，**1 FPS 均匀采样**并动态调整帧分辨率以保持视觉 token 预算恒定；30 分钟以内（对应 256K tokens）**100%** 准确定位；经 **YaRN 外推至 1M tokens（约 2 小时视频）仍保持 99.5%**（在 235B-A22B-Instruct 上测）。

### 3.2 小模型：PDF Table 4（2B / 4B / 8B × Thinking / Instruct，对照 GPT-5-Nano high/minimal）

列顺序（原文）：2B-T / 2B-I / 4B-T / 4B-I / 8B-T / 8B-I / GPT-5-Nano high / GPT-5-Nano minimal；T = Thinking，I = Instruct。

| 基准 | 2B-T | 2B-I | 4B-T | 4B-I | 8B-T | 8B-I | GPT-5-Nano high | minimal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MMMU | 61.4 | 53.4 | 70.8 | 67.4 | 74.1 | 69.6 | 75.8 | 57.6 |
| MathVista mini | 73.6 | 61.3 | 79.5 | 73.7 | 81.4 | 77.2 | 71.5 | 40.9 |
| MVBench | 64.5 | 61.7 | 69.3 | 68.9 | 69.0 | 68.7 | — | — |
| Video-MME w/o sub | 62.1 | 61.9 | 68.9 | 69.3 | **71.8** | **71.4** | 66.2 | 49.4 |
| MLVU M-Avg | 69.2 | 68.3 | 75.7 | 75.3 | 75.1 | **78.1** | 69.2 | 52.6 |
| LVBench | 47.6 | 47.4 | 53.5 | 56.2 | 55.8 | 58.0 | — | — |
| Charades-STA mIoU | 56.9 | 54.5 | 59.0 | 55.5 | 59.9 | 56.0 | — | — |
| VideoMMMU | 54.1 | 41.9 | 69.4 | 56.2 | 72.8 | 65.3 | 63.0 | 40.2 |
| MMVU | 48.9 | 41.7 | 58.6 | 50.5 | 62.0 | 58.7 | 63.1 | 51.0 |

**与上一代对照（数字取自 Qwen2.5-VL 报告 Table 8，经 `qwen25.txt` 核对）**：

| 基准 | Qwen2.5-VL-3B | Qwen2.5-VL-7B | Qwen2.5-VL-72B | Qwen3-VL-4B-Instruct | Qwen3-VL-8B-Instruct |
|---|---:|---:|---:|---:|---:|
| Video-MME w/o sub | 61.5 | 65.1 | 73.3 | 69.3 | 71.4 |
| MVBench | 67.0 | 69.6 | 70.4 | 68.9 | 68.7 |
| MLVU M-Avg | 68.2 | 70.2 | 74.6 | 75.3 | 78.1 |
| LVBench | 43.3 | 45.3 | 47.3 | 56.2 | 58.0 |
| Charades-STA mIoU | 38.8 | 43.6 | 50.9 | 55.5 | 56.0 |

- 结论：**4B 已是 Qwen2.5-VL-3B 的全面升级**（如 MLVU 68.2 → 75.3，LVBench 43.3 → 56.2，Video-MME w/o sub 61.5 → 69.3）；**8B-Instruct 在 MLVU 78.1、LVBench 58.0、Charades 56.0 上超过 Qwen2.5-VL-72B**，Video-MME w/o sub 71.4 与 72B 的 73.3 仅差 1.9——支持 §5.9「8B 与 Qwen2.5-VL-72B 竞争」的说法；但 8B 的 MVBench 68.7 仍略低于 Qwen2.5-VL-72B 的 70.4。
- 小模型上还有一条：**8B-T 的 MLVU（75.1）低于 8B-I（78.1）**，不是单调 Thinking 更强。

### 3.3 中模型：PDF Table 3（30B-A3B / 32B，对照 Gemini 2.5 Flash、GPT-5 mini）

列顺序（原文）：30B-A3B-T / 30B-A3B-I / 32B-T / 32B-I / Gemini 2.5 Flash thinking / non-thinking / GPT-5 mini high / minimal。

| 基准 | 30B-A3B-T | 30B-A3B-I | 32B-T | 32B-I | Gemini 2.5 Flash (T) | Gemini 2.5 Flash (non-T) | GPT-5 mini high | minimal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MMMU | 76.0 | 74.2 | 78.1 | 76.0 | 77.7 | 76.3 | 79.0 | 67.9 |
| MVBench | 72.0 | 72.3 | **73.2** | 72.8 | — | — | — | — |
| Video-MME w/o sub | 73.3 | 74.5 | **77.3** | 76.6 | 79.6 | 75.6 | 78.9 | 71.0 |
| MLVU M-Avg | 78.9 | 81.3 | **82.3** | 82.1 | 82.1 | 77.8 | 83.3 | 71.7 |
| LVBench | 59.2 | 62.5 | 62.6 | **63.8** | 64.5 | 62.2 | — | — |
| Charades-STA mIoU | 62.7 | **63.5** | 62.8 | 61.2 | — | — | — | — |
| VideoMMMU | 75.0 | 68.7 | **79.0** | 71.9 | 73.9 | 65.2 | 82.5* | 56.7 |
| MMVU | 66.1 | 59.8 | 67.9 | 66.8 | 69.8 | 68.2 | 69.8 | 64.8 |

（`*` = 该数字来自被引模型的技术报告，原文注释。）

**核对修正**：`reading_notes` 写「中模型 Video-MME w/o sub 最高 **79.6**……LVBench 最高 **64.5**」，但 79.6 与 64.5 分别是 **Gemini 2.5 Flash** 的分数，不是 Qwen3-VL 的。**Qwen3-VL 中模型自身最高值**应为：Video-MME w/o sub **77.3**（32B-T）/ 76.6（32B-I）；LVBench **63.8**（32B-I）；MLVU **82.3**（32B-T，全表最高是 GPT-5 mini high 的 83.3）；VideoMMMU **79.0**（32B-T，全表最高是 GPT-5 mini high 的 82.5*）。MVBench 最高 73.2（32B-T）、Charades-STA 最高 63.5（30B-A3B-I）核对无误。

### 3.4 旗舰：PDF Table 2（235B-A22B Thinking / Instruct，对照 Gemini 2.5 Pro、GPT-5、Claude Opus 4.1）

列顺序（原文）：Qwen3-VL 235B-A22B Thinking / Instruct；Gemini 2.5 Pro thinking / thinking budget-128；GPT-5 high / minimal；Claude Opus 4.1 thinking / non-thinking。

| 基准 | Qwen-T | Qwen-I | Gemini T | Gemini budget-128 | GPT-5 high | GPT-5 minimal | Claude T | Claude non-T |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MMMU | **80.6** | 78.7 | 81.7* | 80.9 | 84.2* | 74.4* | 78.4 | 77.2 |
| MMMU-Pro | 69.3 | 68.1 | 68.8* | 71.2 | 78.4* | 62.7* | 64.8 | 60.7 |
| MathVista mini | 85.8 | 84.9 | 82.7* | 77.7 | 81.3 | 50.9 | 75.5 | 74.5 |
| MathVision | 74.6 | 66.5 | 73.3* | 66.0 | 70.9 | 45.8 | 64.3 | 57.7 |
| MVBench | 75.2 | **76.5** | 69.9 | 65.8 | 75.3 | 64.6 | 61.4 | 59.0 |
| Video-MME w/o sub | 79.0 | 79.2 | 85.1 | 80.6 | 84.7 | 77.3 | 75.6 | 73.3 |
| MLVU M-Avg | 83.8 | **84.3** | 85.6 | 81.2 | 86.2 | 78.3 | 73.5 | 71.2 |
| LVBench | 63.6 | **67.7** | 73.0 | 69.0 | — | — | — | — |
| Charades-STA mIoU | 63.5 | **64.8** | — | — | — | — | — | — |
| VideoMMMU | **80.0** | 74.7 | 83.6* | 79.4 | 84.6* | 61.6* | 76.2 | 70.1 |
| MMVU | 71.1 | 68.1 | 74.9 | 72.2 | 73.0 | 68.1 | 66.4 | 61.4 |

**读表要点**：
- 旗舰 Instruct 在多数视频基准上 **超过自家 Thinking**（MVBench 76.5 vs 75.2、MLVU 84.3 vs 83.8、LVBench 67.7 vs 63.6、Charades 64.8 vs 63.5），Thinking 只在 VideoMMMU（80.0 vs 74.7）、MMMU/数学项更强——与 §5.9「Instruct 在标准视频理解上对标 Gemini 2.5 Pro (budget-128) 与 GPT-5 minimal」一致。
- 「在长视频评测（尤其 MLVU）上达到或超过 Gemini-2.5-Pro」需加限定：Qwen 84.3（I）**高于 Gemini budget-128 的 81.2**，但**低于 Gemini 全开 thinking 的 85.6**；原文措辞是 "attains or even surpasses Gemini-2.5-Pro on long-video evaluation tasks, most notably on MLVU"，未具体指明对比的是 budget-128 列。
- 通用/文档（PDF Table 2，已核对）：235B-Instruct **MMBench-EN 89.3、RealWorldQA 79.2、OCRBench 920**、DocVQA 97.1；235B-Thinking **MMStar 78.7、MuirBench 80.1、HallusionBench 66.7、MMLongBench-Doc 56.2**（Instruct 57.0，与 §5.4 正文 57.0%/56.2% 一致）。

### 3.5 消融与纯文本对照（HTML Table 2–9，直接核对）

**消融 ①：Qwen3-ViT vs 原始 SigLIP-2（HTML Table 8，§5.12.1）**
- CLIP 预训练阶段：两者在 ImageNet-1K/V2/A/R/S、ObjectNet 上接近（如 ImageNet-1K 84.6 vs 84.2、ObjectNet 81.0 vs 79.9），但 Qwen3-ViT 在内部综合集 **Omni 上大幅领先（45.5 vs 36.9）**；
- 搭配同一个 1.7B Qwen3 语言模型训 1.5T tokens 后：Qwen3-ViT 在 OCRB 78.7、AI2D 76.2、RLWDQA 66.1、InfoVQA 67.0、Omni 53.0 上全面优于 SigLIP-2（77.2 / 74.1 / 58.7 / 65.3 / 50.1）。

**消融 ②：DeepStack（HTML Table 9，§5.12.2；内部 15B-A2B LLM，预训练 200B tokens，仅预训练后验证集评测、无后训练）**

| 方法 | AVG | AI2D | OCRB | TVQA | InfoVQA | ChartQA | DocVQA | MMMU | MMStar | RLWDQA | MMB EN | MMB CN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 74.7 | 81.8 | 81.0 | 80.6 | 71.9 | 81.5 | 89.5 | 52.9 | 55.5 | 67.7 | 81.0 | 78.1 |
| DeepStack | **76.0** | 83.2 | 83.6 | 80.5 | 74.2 | 83.3 | 91.1 | 54.1 | 57.7 | 68.1 | 81.2 | 78.5 |

（平均 +1.3；InfoVQA +2.3、DocVQA +1.6、ChartQA +1.8、OCRBench +2.6、MMStar +2.2；TVQA 是唯一微降 0.1。）

**纯文本对照（HTML Tables 2–7）核对要点**：
- 235B-Instruct vs 纯文本 Qwen3-235B-A22B-Instruct-2507：**MMLU-Pro 81.8 vs 83.0、GPQA 74.3 vs 77.5、MMLU-Redux 92.2 vs 93.1（更低）**；**AIME-25 74.7 vs 70.3、HMMT-25 57.4 vs 55.4、LiveCodeBench v6 54.3 vs 51.8、WritingBench 85.5 vs 85.2、INCLUDE 80.0 vs 79.5（更高）**；其余多项（IFEval、Arena-Hard V2、Creative Writing、BFCL-v3、MultiIF、MMLU-ProX、PolyMATH）**略低**。
- 235B-Thinking vs Qwen3-235B-A22B-Thinking-2507：MMLU-Pro 83.8 vs 84.4、GPQA 77.1 vs 81.1、AIME-25 89.7 vs 92.3、HMMT-25 77.4 vs 83.9 均略低，LiveBench 79.6 vs 78.4 略高。
- 中模型（HTML Table 4）：32B-Instruct MMLU-Pro **78.6**（纯文本 Qwen3-32B 71.9）、AIME-25 **66.2**（20.2）；30B-A3B-Instruct MMLU-Pro 77.8（69.1）、AIME-25 **69.3**（21.6）——与 notes 引用一致。
- 小模型（HTML Table 6，列：Qwen3-VL 2B/4B/8B-Instruct vs 纯文本 Qwen3-1.7B/4B/8B-Instruct vs Qwen3-4B-Instruct-2507）：在知识、推理、代码、多语与主观偏好转裁上**多数项高于同尺寸纯文本版**——MMLU-Pro 49.0/67.1/71.6 vs 42.3/58.0/63.4；AIME-25 22.2/46.6/45.9 vs 10.6/19.1/20.9；Arena-Hard V2 6.4/30.4/46.3 vs 4.1/9.5/15.5；Creative Writing v3 48.6/72.3/77.0 vs 49.1/53.6/69.0（仅 2B 48.6 略低于 1.7B 的 49.1）。相对更新的纯文本 Qwen3-4B-Instruct-2507，4B/8B 在 GPQA（55.9/61.9 vs 62.0）、AIME-25（46.6/45.9 vs 47.4）、Creative Writing（72.3/77.0 vs 83.5）上仍略低，在 MMLU-Redux、Arena-Hard V2、LiveCodeBench v6、BFCL-v3 上更高。
- **口径提醒**：摘要「surpassing comparable text-only backbones in several cases」与 §2「surpasses its text-only counterpart on the majority of language benchmarks」在 **235B 对照表（HTML Table 2/3）上并不成立**（多项低于纯文本 2507 版），在 **2B/4B/8B 对照表（HTML Table 6）上基本成立**；引用该结论时须注明是哪一档模型。

## 4. 意义与局限

### 4.1 意义

1. **架构改动都直指视频/时序**：Interleaved MRoPE 解决频谱偏置、DeepStack 把 ViT 多层级特征注入 LLM 前三层且不增上下文、文本时间戳用最朴素的方式解决绝对时间 ID 过长过稀与多 fps 采样成本问题——三项均可被下游视频理解/时序定位任务直接受益，且都是「小改大收益」的工程范式。
2. **小模型视频能力大幅跃升**：8B-Instruct 的 MLVU 78.1 / LVBench 58.0 / Charades-STA 56.0 已超过 Qwen2.5-VL-72B（74.6 / 47.3 / 50.9），Video-MME w/o sub 71.4 也接近其 73.3；4B 相对 3B 全面抬升。对 12GB 级本地 GPU 有直接部署意义。
3. **训练配方完整披露**：四阶段表格（Table 1，含 S0 只训 merger 的 67B 对齐阶段）、~120 万 SFT 的两阶段 32K→256K 课程与两段式过滤、蒸馏只用纯文本的发现、RL 的 30K queries / 16 rollout / >90% 易题过滤 / SAPO，都是复现与迁移的抓手。
4. **双模式与指令遵循**：Instruct 与 Thinking 分轨；General RL 明确把 **JSON 等结构化输出约束**纳入指令遵循奖励，并用规则奖励压 reward hacking——对需要稳定 JSON 输出的下游评测系统是正面信号。
5. **长上下文有定量佐证**：256K 原生 + YaRN 1M 下 Needle-in-a-Haystack 99.5%，比「宣称支持」更有说服力；但评测帧预算（≤2,048 帧、视频 token ≤224K）才是实操约束。

### 4.2 局限

1. **技术报告、厂商自评**：部分对手数字标注「来自其技术报告」（`*`），且自承视频对比因帧数限制（Gemini 512 / GPT-5 256 / Claude 100 帧）**不能保证完全公平**；部分表（如 HRBench 正文 85.3/82.3 vs 表 85.4/82.4）存在正文与表格小出入。
2. **多模态表未随 arXiv HTML 发布**：v2 HTML 只含 Table 1–9（纯文本 + 消融），视觉/视频大表仅在 PDF；这给自动化核对与复现带来不便，也提示引用 PDF 表号时须固定版本。
3. **纯文本对照的宣称与数据不一致**：235B 在多项语言基准低于纯文本 2507 版，「多数基准超过纯文本对应模型」仅在 2B/4B/8B 对照表上成立（见 §3.5）。
4. **关键训练细节未公开**：square-root-normalized per-token loss 的公式/实现、数据混合比例、SFT/RL 数据配比均未在正文披露；§4.3 蒸馏只用纯文本也缺消融数字（无表）。
5. **规模与成本**：32B / 30B-A3B / 235B-A22B 本地难以消费；Thinking 模式输出上限 32K–81.9K token，延迟与成本高；2B/4B 在 MMMU（61.4 / 70.8 Thinking）等综合项仍明显低于旗舰 80.6。
6. **评测协议门槛高**：视频评测按 2–4 fps、最多 2,048 帧、≤224K video tokens，每帧最多 640/768 token；本地 12GB 机器无法照搬，必须降帧降分辨率，分数不可直接与报告比。
7. **偏好/幻觉/安全分析有限**：仅有 HallusionBench、MIA-Bench、MM-MT-Bench 等少量对齐基准，没有系统性的失败模式、视频幻觉或安全评估；视频侧偏好对齐的消融缺失。
8. **文本时间戳的代价**：每个 temporal patch 前多一段文本，带来小幅上下文开销；超长视频仍是「帧率采样 + token 预算」的权衡。

### 4.3 与 `reading_notes.md` 第 9 篇的差异（以原文为准）

| 项 | reading_notes 写法 | 原文核对结果 |
|---|---|---|
| 表号 | 小模型 Table 4 / 中模型 Table 3 / 旗舰 Table 2 | 与 **PDF 表号**一致；但 arXiv HTML v2 中 Table 2–7 是纯文本对照表、视觉/视频宽表缺失。引用时必须注明「PDF Table 2/3/4」 |
| 中模型最高分 | 「Video-MME w/o sub 最高 **79.6**」「LVBench 最高 **64.5**」「VideoMMMU 最高 79.0」 | 79.6 与 64.5 是 **Gemini 2.5 Flash** 的分数，不属 Qwen3-VL；Qwen 中模型自身最高为 **77.3**（32B-Thinking）与 **63.8**（32B-Instruct）；MLVU 82.3 / MVBench 73.2 / Charades 63.5 / VideoMMMU 79.0 核对无误；全表最高 MLVU 是 GPT-5 mini high 83.3、VideoMMMU 是 GPT-5 mini high 82.5* |
| 旗舰 MLVU 对比 | 「在长视频评测（尤其 MLVU）上达到或超过 Gemini-2.5-Pro」 | 原文确有该表述，但表中 Qwen 84.3（Instruct）只超过 **budget-128 列 81.2**，低于全开 thinking 的 **85.6**；需注明对比的是哪一列 |
| Qwen2.5-VL 瓶颈③ | 「仅用单层/单一层级 ViT 特征」 | 原文只说 DeepStack「利用多层 ViT 特征增强对齐」，**未逐字如此表述**；属合理推断，需复核 PDF §1/§2 措辞 |
| Qwen2.5-VL-3B 对照 | Video-MME 61.5 / MVBench 67.0 / MLVU 68.2 | 核对无误（Qwen2.5-VL 报告 Table 8）；可补 LVBench 43.3 |
| 时间/版本 | 「2025-12」 | arXiv v2 提交 **2025-11-27**，PDF 首页日期 **December 1, 2025** |
| 小模型 VideoMMMU | 「54.1 / 41.9 / …（4B/8B 见原表）」 | PDF Table 4 完整值：54.1 / 41.9 / 69.4 / 56.2 / 72.8 / 65.3（T/I 交替） |
| 评测细节 | 仅写 Charades 4 fps、其余 2 fps、256K 原生 + 1M 外推 | 补充：≤2,048 帧/视频、视频 token ≤224K、每帧 640/768 token、VideoMMMU 用 model-based judge、对照帧预算 512/256/100 |
| 采样超参 | 小模型 temperature=1.0 / top_p=1.0 | 核对无误，完整为 temp 1.0、top_p 1.0、top_k 40、presence penalty 2.0；大中 Instruct 为 0.7/0.8/20/1.5；Thinking MoE 0.6/0.95/20、Thinking 稠密 1.0/0.95/20 + penalty 1.5；max output 32,768（三项数学/代码基准 81,920） |

（其余架构、四阶段预算 67B / ~1T / ~1T / 100B 与 seq 8,192 / 8,192 / 32,768 / 262,144、SFT ~120 万条（1/3 纯文本、2/3 多模态）、RL ~30K queries / 16 rollout / >90% 过滤 / SAPO、蒸馏只用纯文本等均核对无误。）

## 5. 对 VideoQC 的启发

> 现状（见 `README.md` 与 `results/reports/`）：主评估 60 条；dev10 多标签 v2 口径下 T2.1 CLIP `frame_frame_similarity` AUC=1.0（n=10）、T3.1 `clip_i` 仍无效（AUC 0.542）；T3.2 现默认 **Qwen3-VL-8B-Instruct 4-bit + 12 帧 + 3 采样 + evidence-first**（`prompt_alignment≤2 → semantic_mismatch`，dev10 标签 F1=1.0），但 8B 对 `subject_drift` 零召回（0/4）、`flicker` 召回 1/2；4B 对 `subject_drift` 召回 1/4、`flicker` 0/2（`p1_multilabel_v2_eval.md` §3）。下面把 notes 的 5 条扩成可执行建议，并标明对应的 T 维度与 P 阶段。

### 5.1 T3.2 输入协议：从「12 帧 PIL 列表」升级到「带时间戳的帧组/视频」（T1、T2、T3、对应 notes 启发 2）

- 报告的时间能力来自两处：**Interleaved MRoPE**（与文本时间戳配合）和**文本时间戳 token**（`<3.0 seconds>`，训练时同时见秒与 HMS）。`score_frames` 若仍只传无时间信息的图像列表，模型的时间结构先验完全用不上。
- 具体做法：① 优先用 `qwen-vl-utils` 以 video / fps 方式构造输入，让每帧/每个 temporal patch 带 `<x.x seconds>`；无法走视频路径时，在 prompt 中为每帧标注 `[t=0.0s] ... [t=11.5s]`；② 帧数从 12 提到 16–24，分辨率维持 max_side 480–640（8B 4-bit 约 7GB 显存，余量允许小幅加帧；**先做 12 帧 + 时间戳 vs 12 帧无时间戳的 A/B**，避免同时改两个变量）；③ 记录每条的 fps、帧数、时间戳格式到 `report.meta`，换协议即升配置版本（metric_definitions §1 第 6–7 条）。
- 验收：在 dev10 上比较 `flicker`（人工 2 条）与 `subject_drift`（人工 4 条）的召回，T2.1 CLIP AUC 作为不变量对照。

### 5.2 用模型选择证据而非盲目升尺寸：4B vs 8B vs 2B 的分工（T2、T3、对应 notes 启发 1/3）

- 报告小模型表显示 **Thinking 并非总是更强**（8B-T MLVU 75.1 < 8B-I 78.1；Video-MME 8B-T 71.8 略高于 8B-I 71.4），且小模型采样超参是 temp=1.0 / top_p=1.0 / top_k=40 / presence penalty=2.0——我们当前 `n_samples=3` 取中位数与高温度重采样一致，但应在报告里**固定并公开采样超参**。
- 已有 dev10 证据：4B 在 `prompt_alignment` 与语义标签上 F1=0.909、8B F1=1.0；但 `subject_drift` 上 4B 召回 1/4、8B 0/4，**8B 的 `subject_consistency` 全给 5 分**（`p1_multilabel_v2_eval.md` §3）。这与报告「小模型在细粒度/长视频上仍有限」的判断一致：**T2 主体一致性不要指望 4B/8B rubric 的 subject_consistency 分数**，应继续靠 T2.1 CLIP（v2 下 AUC=1.0）+ T2.2（有 ref_image 时）+ 帧间结构指标；VLM 的 `subject_consistency` 只作弱特征。
- 行动：① 4B 与 8B 保持双跑，按标签分别选模型（语义 → 8B；显存紧张 → 4B）；② 若加跑 2B，按报告只用于「字幕/OCR 粗筛」而不用于 T2/T3；③ 对 `subject_drift` 单独设计 prompt（让它先逐帧列出主体属性再判一致，而不是在通用 rubric 里顺带打分），并记录「模型自报标签」与「分数推导标签」的差异（当前报告已保留 `model_failure_labels`，可继续）。

### 5.3 T1/T4 像素指标与 VLM 互补：把「时序/画质」从 VLM rubric 里剥离（T1、T4、T6）

- 报告的视频基准全是「理解/检索/定位」（MVBench、Video-MME、MLVU、LVBench、Charades-STA、VideoMMMU、MMVU），**没有任何「生成质量/伪影/闪烁」基准**——说明「视频质量评分」不是 Qwen3-VL 的强项，用它的 `temporal_quality` / `artifact_level` 直接当 T1/T4 分数风险很高。dev10 也印证：8B 的 `artifact_level` 在 4 条 usable 上全给 1（干净），在部分 bad 上给 1，`low_quality` FP 1 条；4B 的 `low_quality` 在 v0.4 下 10/10 全报（`p1_vlm_dev10_qwen3vl4b.md` 标签表）。
- 行动：① T1（SSIM / flow_warp_error / jitter / flicker）+ T4（sharpness / frozen / exposure）+ T6（flow_magnitude）继续由像素域指标承担主判；② VLM 的 `temporal_quality`、`artifact_level` 只在 `evidence_first` 模式下输出**带帧号/时间戳的文本证据**后作为弱特征，权重≤0.2，不进硬门禁；③ 用 `flicker` 的 2 条正例做专项测试：给 VLM 逐帧亮度序列（或要求它对比首/中/尾帧亮度）验证它能否把「闪烁」和「快动作/摇镜」区分开（对应 metric_definitions 中 flicker 与 flow_magnitude 联读的既定规则）。

### 5.4 Prompt 与结构化输出：借鉴其 General RL 的「指令遵循」设计（T3、P2/P3，对应 notes 启发 4）

- 报告 General RL 明确把 **结构化输出（如 JSON）约束**作为指令遵循奖励，并用规则奖励压 reward hacking；SFT 的 Response Filtering 用 reward 模型按 correctness / completeness / clarity / helpfulness 多维打分——这恰是 VideoQC 的 T3.2 所需：`prompt_alignment ≤ 2 → semantic_mismatch` 是确定性推导，模型只需产出稳定 JSON + 理由。
- 行动：① 维持「evidence-first + 确定性阈值推导」的现有做法，prompt 中固定 JSON schema、显式禁止把 `artifact_level` 与 `low_quality` 混为一谈（4B v0.4 曾全报 low_quality）；② 为 JSON 解析失败做重试/降级计数（当前 4B 1 条失败、8B 0 条），阈值校准按标签做 P/R/F1 而非只报 AUC（n=10 下 AUC 易饱和）；③ 若引入 Thinking 版，须设 max_tokens 上限、解析前剥离 思考段，并单独统计延迟与失败率——报告 Thinking 输出上限 32K–81.9K，远超 VideoQC 单条预算。

### 5.5 扩标与阈值校准：借用其两段式数据过滤（P0/P2）

- 报告的 SFT 过滤（Query Filtering：删不可验证/无实质内容 query + 改写模糊指令；Response Filtering：规则 + 多维模型打分）与 Long-CoT 的「多模态必要性过滤」可直接迁移为标注质检流程：① 只保留能给出**可验证证据**（时间戳/帧号）的 VLM 预标注；② 对模棱两可的样本先最小改写 prompt，而不是硬标；③ 对「纯文本/盲猜也能答对」的判定题（如只靠 prompt 猜 semantic_mismatch）做必要性过滤，避免留下不需要看视频的捷径样本。
- 行动：P2 扩标 25–30 条时按 T1–T7 分维度抽检（每维至少 5–8 条）；阈值（如 `flicker=6.0`、`frozen_ratio=0.50`、`T2.1 0.976`）只在 ≥60 条上定稿并留版本记录；dev10 的 AUC=1.0/F1=1.0 明确标注为 n=10 方向性结论，不外推。

### 5.6 对 T5（OCR）、T6（运动）、T7（音画）的间接启示

- **T5 OCR**：Qwen3-VL 的 OCR/文档能力（OCRBench 8B-Instruct 896、4B-Instruct 881、2B-Instruct 858，见 PDF Table 4；多语 39 种）远强于我们「待做」状态；若 T5 需要从画面读文字，可直接用现役 Qwen3-VL-8B 的 OCR 输出做 `ocr_cer` 候选，但仍需人工对齐阈值。
- **T6 运动**：报告的「长度自适应采样（按序列长度约束动态调 fps 与最大帧数）」提醒我们记录 `flow_magnitude` 时同步记录抽帧 fps 与帧间隔，否则跨视频的「运动多/少」不可比。
- **T7 音画**：报告全篇不涉及音频/音画同步；T7 在 MVP 推迟的决策不受本文影响，若未来补做需另找音视频模型（本文无可借鉴数字）。

### 5.7 P3 LoRA / P4 Best-of-N：可迁移的训练思路（P3/P4，对应 notes 启发 3 与 5）

- 报告把「规则可验证奖励的 RL + 模型奖励的偏好对齐」分轨，并指出**模型奖励易被 hack**（Thinking-with-Images 里模型学会只调一次工具来 hack 奖励，于是显式加入工具调用次数奖励）。映射到 VideoQC：P4 Best-of-N 若用 T1/T4 像素指标作奖励，模型可能靠「冻结画面/低运动」拿高分（README 已见 `frozen_ratio > 0.10` 曾高报大量 fastsvd/ms 低运动视频，而人工 `visual_quality` 并不因此扣分）→ 必须同时约束 `flow_magnitude` 下限与人工抽检胜率；P3 的 LoRA 训练建议按维度拆分轻量头（T1–T7 各自输出/条件），而不是把 7 维塞进一个 prompt（与 notes 启发 3 的 DeepStack/条件注入类比一致）。
- 蒸馏只用纯文本即可提升推理：对 VideoQC 的提示是「先小规模 pairwise/DPO 校准 8B 的语义判断、保留参考模型 KL 约束」，等 P2 人工数据 ≥60 条后再动 LoRA，避免 n=10 过拟合。

## 6. 参考资料

1. Qwen Team. *Qwen3-VL Technical Report*. arXiv:2511.21631v2 [cs.CV], 2025-11-27（PDF 42 页；首页日期 December 1, 2025）. <https://arxiv.org/abs/2511.21631> · HTML: <https://arxiv.org/html/2511.21631v2>
   - 本文引用章节：§1 Introduction；§2 Model Architecture（2.1 Interleaved MRoPE / 2.2 DeepStack / 2.3 Video Timestamp）；§3 Pre-Training（3.1 Training Recipe + Table 1；3.2 Pre-Training Data）；§4 Post-Training（4.1–4.6）；§5 Evaluation（5.9 Video Understanding、5.11 Text-Centric Tasks + Evaluation Settings、5.12 Ablation Study）；§6 Conclusion；附录 B.8 Video Understanding 评测 prompt。
   - 表：Table 1（预训练阶段）；PDF Table 2/3/4（235B-A22B / 30B-A3B+32B / 2B+4B+8B 视觉与视频基准，**HTML v2 未含**）；HTML Table 2–7（纯文本对照）；HTML Table 8（Qwen3-ViT 消融）；HTML Table 9（DeepStack 消融）。
2. Qwen Team. *Qwen2.5-VL Technical Report*. arXiv:2502.13923（Table 8 视频基准：Qwen2.5-VL-3B/7B/72B 的 Video-MME / MVBench / MLVU / LVBench / Charades-STA 数字，用于 §3.2 对照）。
3. 项目内汇总：[`docs/reading_notes.md`](../reading_notes.md) 第 8 节（Qwen2.5-VL）与第 9 节（本文）。
4. 项目内实现与验证：`README.md`；`docs/metric_definitions.md`（v0.12）；`results/reports/p1_vlm_dev10.md`（Qwen2.5-VL-3B）、`p1_vlm_dev10_qwen3vl4b.md`、`p1_vlm_dev10_qwen3vl8b.md`、`p1_multilabel_v2_eval.md`、`p1_t2t3_dev10.md`。
5. 原文内部引用（仅列本文直接涉及的）：Meng et al., 2024（DeepStack）；Huang et al., 2025（Interleaved MRoPE 频段分配）；Chen et al., 2025（CoMP，动态分辨率 2D-RoPE + 位置插值）；Chen et al., 2024b（文本时间戳编码）；Tschannen et al., 2025（SigLIP-2）；Gao et al., 2025（SAPO）；Bai et al., 2025（Qwen2.5-VL）；Yang et al., 2025a（Qwen3）。
6. 核对说明：数字回原文 arXiv HTML v2 与 PDF 全文核对；HTML v2 仅保留 Table 1 与 Tables 2–9（纯文本基准），多模态宽表（PDF Table 2/3/4）按 PDF 核对，并用于对照 Qwen2.5-VL 报告的 3B/7B/72B 数字。

