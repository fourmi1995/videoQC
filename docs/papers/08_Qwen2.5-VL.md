# Qwen2.5-VL 技术报告精读：窗口注意力 ViT、绝对时间 MRoPE 与原生动态分辨率

> 论文：*Qwen2.5-VL Technical Report*
> arXiv:2502.13923v1（cs.CV，2025-02-19）· Qwen Team, Alibaba Group
> 核心贡献者（原文 Authors 节，按原文顺序）：Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, Humen Zhong, Yuanzhi Zhu, Mingkun Yang, Zhaohai Li, Jianqiang Wan, Pengfei Wang, Wei Ding, Zheren Fu, Yiheng Xu, Jiabo Ye, Xi Zhang, Tianbao Xie, Zesen Cheng, Hang Zhang, Zhibo Yang, Haiyang Xu, Junyang Lin
> 信息源：arXiv 全文（原 PDF 未随仓库附带，本笔记补自 arXiv）；汇总笔记见 [reading_notes.md](../reading_notes.md) 第 8 篇（第 270–308 行）
> **单篇精读文档**，项目总览与其他论文笔记见 [reading_notes.md](../reading_notes.md)。
> 核对口径：架构/训练/评测数字均回到原文 Table 1–9 与正文 §2.1–§2.3、§3.3.4 核对；原文没有的 token 换算一律标「推算」，原文未给的数据以 `-` 保留并注明。与 reading_notes 的两处出入已在 §2.7、§4 就地标出。

---

## 1. 背景与问题

### 1.1 原文自述的瓶颈

报告开篇把当前 LVLM 的处境比作「三明治饼干的中间层」——各类任务都能做，但都不到出色；瓶颈被明确列为四点（§1）：

1. **计算复杂度**：原生分辨率输入带来的二次方注意力开销（§2.1.1）；
2. **上下文理解有限**：长视频、长文档、长 Agent 轨迹装不进上下文；
3. **细粒度视觉感知弱**：定位、计数、文档元素级解析精度不足；
4. **不同序列长度下表现不一致**：图像尺寸/视频帧数变化时性能漂移。

在此之上，Qwen2.5-VL 相对 Qwen2-VL 要补的**视频短板**在 §2.1.3 写得很直接：Qwen2-VL 的 MRoPE 虽然把位置拆成 temporal/height/width 三分量，但 **temporal 位置 ID 绑定「输入帧数」**——每帧 +1，既不反映内容变化快慢，也不反映事件的绝对时间；同一段视频换一个采样 FPS，位置编码就完全变了一套语义。这直接导致长视频理解与「秒级事件定位」能力受限。

### 1.2 原文列出的四项贡献（§1）

| # | 贡献 | 对应章节 |
|---|---|---|
| 1 | 视觉编码器引入 **window attention** 优化推理效率 | §2.1.1 |
| 2 | **动态 FPS 采样**，把动态分辨率扩展到时间维 | §2.1.2、§2.2.1 Video Data |
| 3 | **MRoPE 时间分量对齐绝对时间** | §2.1.3 |
| 4 | 高质量数据策展，预训练语料 **1.2T → 4.1T tokens** | §2.2 |

### 1.3 定位与产品形态

- 三档开源权重 **3B / 7B / 72B**，覆盖边缘到云端；72B 对标 GPT-4o、Claude 3.5 Sonnet，3B/7B 对标同规模开源；
- 四大卖点（§1）：文档 omni-parsing（表格/图表/公式/乐谱/化学式/手写）、绝对坐标 + JSON 的 grounding（检测/指向/计数）、**小时级长视频理解 + 秒级事件定位**、手机/电脑 GUI Agent；
- 强调**不牺牲语言能力**：同一份 Qwen2.5 LLM 初始化，纯文本基准与 Qwen2.5-72B 基本持平（Table 4）。

---

## 2. 核心方法

### 2.1 整体架构与 3B/7B/72B 规格

架构三件套（§2.1，Figure 1）：

```
图像/视频（原生分辨率、动态 FPS）
   │  高、宽 resize 到 28 的倍数；14×14 patch；视频相邻两帧一组
   ▼
重设计 ViT（2D-RoPE + 大部分层 window attention + 4 层 full attention + RMSNorm + SwiGLU）
   │  空间相邻 4 个 patch 拼接 → 2 层 MLP（Vision-Language Merger）
   ▼
Qwen2.5 LLM 解码器（1D RoPE 改为「对齐绝对时间的 MRoPE」，含视频 temporal ID）
```

**Table 1 逐项（原文）**：

| 配置 | Qwen2.5-VL-3B | Qwen2.5-VL-7B | Qwen2.5-VL-72B |
|---|---|---|---|
| **ViT** Hidden Size | 1280 | 1280 | 1280 |
| ViT # Layers | 32 | 32 | 32 |
| ViT # Num Heads | 16 | 16 | 16 |
| ViT Intermediate Size | 3456 | 3456 | 3456 |
| Patch Size | 14 | 14 | 14 |
| Window Size | 112 | 112 | 112 |
| Full Attention Block Indexes | {7, 15, 23, 31} | {7, 15, 23, 31} | {7, 15, 23, 31} |
| **Merger** In Channel | 1280 | 1280 | 1280 |
| Merger Out Channel | 2048 | 3584 | 8192 |
| **LLM** Hidden Size | 2048 | 3584 | 8192 |
| LLM # Layers | 36 | 28 | 80 |
| LLM # KV Heads | 2 | 4 | 8 |
| LLM Head Size | 128 | 128 | 128 |
| LLM Intermediate Size | 4864 | 18944 | 29568 |
| Embedding Tying | ✓ | ✗ | ✗ |
| Vocabulary Size | 151646 | 151646 | 151646 |
| # Trained Tokens | 4.1T | 4.1T | 4.1T |

读表要点：

- **三档 ViT 完全相同**（1280/32 层/16 头/3456），差异全在 LLM 与 merger 输出维度（2048/3584/8192）；3B 与 7B 是 36 层 vs 28 层、2 vs 4 KV 头，**3B 反而层数更多、单层更窄**；3B 是唯一做 embedding tying 的；
- ViT 的窗口 112 = 8×8 个 14×14 patch；full attention 每 8 层一次（第 7/15/23/31 层，即 0 起算的第 8 层），共 4 次全局混合；
- 「# Trained Tokens 4.1T」三档一致 = 预训练总语料量（见 §2.6），不是各档单独消耗的 token。

### 2.2 高效 ViT：2D-RoPE + window attention + 4 层 full attention（§2.1.1）

- **二次 → 线性**：只在 **4 层** 用 full self-attention，其余 28 层用 **windowed attention**，窗口最大 **112×112（= 8×8 patch）**；原文明确「计算代价随 patch 数线性增长而非二次方」。小于 112×112 的区域**不 pad**，保持原分辨率——这是「原生分辨率」得以不缩放、不畸变的前提；
- **2D-RoPE** 替代绝对位置嵌入，表达二维空间关系；
- **3D patch partition**：以 14×14 patch 为基本单元（与静态图 ViT 一致），视频**相邻两帧成组**，显著减少送入 LLM 的 token 数；
- **结构对齐 LLM**：RMSNorm（Zhang & Sennrich, 2019）+ SwiGLU（Dauphin et al., 2017），兼顾效率与视觉/语言模块的兼容；
- **输入对齐**：训练与推理时高、宽统一 resize 到 **28 的倍数**（= patch 14 × merger 2）再进 ViT；patch 切分 stride 14；
- **ViT 从零训练**：初始化用 DataComp（Gadre et al., 2023）+ 部分自采数据；训练分 CLIP 预训练、视觉-语言对齐、端到端微调若干阶段；训练时按原始长宽比动态采样输入分辨率，以覆盖不同分辨率。

### 2.3 MLP-based Vision-Language Merger

- 不是直接把 ViT 的 patch 特征灌进 LLM：先**空间相邻 4 个 patch 特征拼接**，再经**两层 MLP** 投到 LLM 的文本 embedding 维度（3B 2048 / 7B 3584 / 72B 8192）；
- 作用：既降算力，又提供「按输入长度动态压缩视觉序列」的灵活机制（§2.1 原文表述）。

### 2.4 绝对时间对齐的 MRoPE（§2.1.3）

- **Qwen2-VL 的做法**：MRoPE 把位置拆成 temporal / height / width 三分量。文本三个分量用同一 ID（退化为 1D RoPE）；图像 temporal ID 恒定、高宽按 token 的空间位置各给唯一 ID；视频**每帧 temporal ID +1**，高宽同图像；
- **Qwen2.5-VL 的改动**：把 temporal 分量与**绝对时间**对齐；原文称「利用 temporal ID 之间的间隔」，让模型在不同 FPS 采样下都能学到一致的时间对齐；不用文本时间戳、不加时间预测头、不增加计算开销（§2.1.2）；
- **能力主张**：理解事件节奏（pace of events）、秒级事件定位、时间戳引用、时序 grounding、dense captioning（§3.3.4）；视频长度可到「hours」；
- **注意**：原文未给出 temporal ID 与秒之间的具体换算公式（例如 ID 与时间戳是线性映射还是四舍五入），也未说明不同帧率下 ID 是否归一化——**需复核原文 Figure 1 / 官方实现**（HTML 文本提取无法还原 Figure 1 细节）。

### 2.5 原生动态分辨率与动态 FPS（§2.1.2）

- **空间**：不同尺寸图像动态映射为不同长度的 token 序列；**grounding 直接用输入图像的绝对像素坐标**（bbox、point、空间特征），不做归一化——原文理由：相对坐标无法表达物体在图像中的原始尺寸与位置，绝对坐标让模型直接学到尺度；
- **时间**：视频训练采用**动态 FPS 采样**，使训练集中 FPS 分布更均匀；同时配合绝对时间编码，让不同采样率下语义一致；
- **时间戳格式**：视频 grounding 数据同时构造「秒」与「时-分-秒-帧（hmsf）」两种格式，模型能理解并输出两种时间格式（§2.2.1）；
- **长视频数据**：对**超过半小时**的视频，用专门的合成管线由多帧 caption 合成一组长视频 caption。

### 2.6 三阶段预训练与数据配方（§2.2，Table 2）

| 阶段 | 数据 | Tokens | 序列长度 | 训练参数 |
|---|---|---|---|---|
| ① Visual Pre-Training | Image Caption、Knowledge、OCR | 1.5T | 8192 | 仅 ViT |
| ② Multimodal Pre-Training | Interleaved Data、VQA、Video、Grounding、Agent + Pure text | 2T | 8192 | ViT & LLM 全解冻 |
| ③ Long-Context Pre-Training | + Long Video、Long Agent、Long Document | 0.6T | 32768 | ViT & LLM |

要点：

- 总语料由 Qwen2-VL 的 **1.2T → 约 4.1T tokens**（§1 写 4.1T；§2.2.1 写「approximately 4 trillion」；Table 2 三段相加 1.5+2+0.6 = 4.1T，两处表述略有出入，以 Table 2 加总为准）；
- **LLM 初始化**用预训练好的 Qwen2.5 LLM，ViT 从零训练；
- **负载均衡**：视觉编码器参数少且窗口注意力已降算力，重点放在平衡 LLM 的计算负载——按输入到 LLM 的序列长度**动态 packing**，阶段一二统一 pack 到 8,192、阶段三 32,768；
- **数据子类要点（§2.2.1）**：
  - **交错图文**：常规清洗 + 内部评估模型**四阶段打分**——纯文本质量、图文相关性（图补充/解释/扩展文本而非装饰）、信息互补性、信息密度平衡；
  - **Grounding**：绝对像素坐标；bbox + point 的 referring 数据；公开集 + 自采 + 合成（copy-paste、Grounding DINO、SAM）；**>10,000 物体类别**；合成不存在的类别与多实例图像以加强开放词表/极端检测；指向数据含 PixMo 公开计数/指向 + 检测/分割实例转写 + 自动管线合成的细节指向；
  - **文档 omni-parsing**：把**表格、图表、公式、自然/合成图、乐谱、化学式**统一成带 `data-bbox` 的 **QwenVL HTML**（乐谱 `abc notation`、化学式 `smile`），ground truth 里每个段落/图表模块都带坐标，并按常见阅读顺序组织版式；
  - **OCR**：合成 + 开源 + 自采；大规模多语言（法、德、意、西、葡、阿、俄、日、韩、越等）；用 matplotlib/seaborn/plotly **合成 100 万图表样本**（柱状/关系图/热力图等）；**600 万真实表格**经离线端到端表格识别模型过滤，剔除低置信、重叠、单元格密度不足的表；
  - **Agent**：手机/网页/桌面截图；合成引擎产截图 caption 与 UI 元素 grounding；把三端操作统一为 function-call 格式的**共享动作空间**；开源/合成多步轨迹 + 人工与模型为每步写推理（在截图上高亮真值操作、给前后截图），再用模型过滤低质推理，防止模型死记真值操作。

### 2.7 SFT + DPO 后训练（§2.3）

- **框架**：SFT → DPO 两阶段；**两阶段 ViT 参数均冻结**；
- **SFT**（§2.3.1）：
  - 约 **200 万条**，**纯文本 50% / 多模态 50%**（多模态含图文与视频-文本）；以中英为主 + 多语言补充；
  - 用 **ChatML** 组织（显式角色标记、视觉 embedding 与文本指令的结构化注入、格式感知 packing 保留跨模态位置关系）；
  - 含单轮/多轮、单图/多图；专项子集覆盖通用 VQA、caption、数学、代码、安全，以及文档/OCR、Grounding、视频、Agent；
  - 原文特别指出：虽然条数各占一半，但**多模态条目消耗的 token 与算力远多于纯文本**；
- **数据过滤两级流水线**（§2.3.2）：
  - Stage 1 **领域分类**：用 **Qwen2-VL-Instag**（由 Qwen2-VL-72B 衍生的分类模型）把 QA 分为 **8 个主域 / 30 个子域**（例：Coding 下分 Code_Debugging / Code_Generation / Code_Translation / Code_Understanding）；
  - Stage 2 **域定制过滤**：规则过滤（去文档/OCR/grounding 中的重复模式、不完整/截断/格式错误回答、无关或可能有害的问答）+ 模型过滤（用 Qwen2.5-VL 系列上训练的 reward model 评查询的复杂度与相关性、答案的正确性/完整性/清晰度/相关性/有用性，视觉定位任务额外验证视觉信息的解读与使用）；
- **拒绝采样强化推理**（§2.3.3，reading_notes 未提）：面向数学、代码、领域 VQA 等需多步推理任务，用中间版本 Qwen2.5-VL 生成 CoT 回答，**只保留与 ground truth 一致的样本**；再剔除 code-switching、过长、重复的输出；并用规则 + 模型过滤**校验中间推理步骤是否真正用到视觉信息**；
- **DPO**（§2.3.4）：原文明确「**image-text 与 pure text** 数据，不含视频」，且**每个样本只处理一次**以提升优化效率。
  - ⚠️ 与 reading_notes 的出入：notes 第 286 行写「DPO 只针对图文数据」，漏掉了 **pure text** 一半；结论方向不变（视频确实未做偏好对齐）。

---

## 3. 实验设置与关键结果

### 3.1 评测协议（§3.3.4）

- **所有视频基准统一上限：每视频最多 768 帧，视频总 token 不超过 24,576**（原文 §3.3.4 末句）；
- 两个上限同时生效 ⇒ 帧数与单帧 token 是零和的：若按 768 帧打满，平均每帧仅剩 24,576 / 768 = **32 token**（推算）——即长视频评测用「单帧大幅降分辨率」换帧数；
- 视频基准覆盖从数秒到数小时：Video-MME、Video-MMMU、MMVU、MVBench、MMBench-Video、LongVideoBench、EgoSchema、PerceptionTest、MLVU、LVBench、TempCompass、Charades-STA。

### 3.2 视频理解与 grounding（Table 8）

原表列序为 Gemini 1.5-Pro | GPT-4o | Qwen2.5-VL-72B | 7B | 3B，逐项核对如下（`-` 为原文未报告）：

| 基准 | Gemini 1.5-Pro | GPT-4o | 72B | 7B | 3B |
|---|---|---|---|---|---|
| **视频理解** | | | | | |
| Video-MME w/o sub. | 75.0 | 71.9 | 73.3 | 65.1 | 61.5 |
| Video-MME w sub. | 81.3 | 77.2 | 79.1 | 71.6 | 67.6 |
| Video-MMMU | 53.9 | 61.2 | 60.2 | 47.4 | – |
| MMVU val | 65.4 | 67.4 | 62.9 | 50.1 | – |
| MVBench | 60.5 | 64.6 | 70.4 | 69.6 | 67.0 |
| MMBench-Video | 1.30 | 1.63 | 2.02 | 1.79 | 1.63 |
| LongVideoBench val | 64.0 | 66.7 | 60.7 | 56.0 | 54.2 |
| LVBench | 33.1 | 30.8 | 47.3 | 45.3 | 43.3 |
| EgoSchema test | 71.2 | 72.2 | 76.2 | 65.0 | 64.8 |
| PerceptionTest test | – | – | 73.2 | 70.5 | 66.9 |
| MLVU M-Avg | – | 64.6 | 74.6 | 70.2 | 68.2 |
| TempCompass Avg | 67.1 | 73.8 | 74.8 | 71.7 | 64.4 |
| **视频 grounding** | | | | | |
| Charades-STA mIoU | – | 35.7 | 50.9 | 43.6 | 38.8 |

读表（只陈述表内数字）：

- **72B 明显领先闭源的项**：LVBench 47.3 vs GPT-4o 30.8 / Gemini 33.1；MLVU 74.6 vs GPT-4o 64.6；MVBench 70.4 vs 64.6 / 60.5；EgoSchema 76.2 vs 72.2 / 71.2；**Charades-STA 50.9 vs GPT-4o 35.7（高 15.2 个点）**——时序定位是差分最大的一项，与「绝对时间 MRoPE」的卖点对应；TempCompass 74.8 vs 73.8 / 67.1；
- **72B 仍落后闭源的项**：Video-MME w/o sub 73.3 高于 GPT-4o 71.9 但低于 Gemini 1.5-Pro 75.0，w sub 79.1 同样低于 81.3 而高于 77.2；LongVideoBench 60.7 vs 66.7 / 64.0；MMVU 62.9 vs 67.4 / 65.4；Video-MMMU 60.2 略低于 GPT-4o 61.2、高于 Gemini 53.9；
- **3B → 7B → 72B 的梯度**：Video-MMMU 47.4 → 60.2（3B 未报）、MMVU 50.1 → 62.9、EgoSchema 65.0 → 76.2、TempCompass 71.7 → 74.8、Charades-STA 43.6 → 50.9；**7B 已超过 GPT-4o 的项**：MVBench 69.6 vs 64.6、LVBench 45.3 vs 30.8、MLVU 70.2 vs 64.6、MMBench-Video 1.79 vs 1.63；EgoSchema 65.0 仍低于 72.2、TempCompass 71.7 低于 73.8、Video-MME w/o sub 65.1 低于 71.9；
- **3B 的弱项**：TempCompass 64.4（5 列中最低，甚至低于 Gemini 1.5-Pro 67.1）、Video-MME w/o sub 61.5、Charades-STA 38.8；且 Video-MMMU、MMVU 两项**原文未报告 3B**；
- **注意基准内部口径**：Video-MME 有 w/o sub 与 w sub 两行（w sub 各行普涨约 5–6.5 点）；MMBench-Video 为 0–2 分制（不是百分制）；MLVU 为 M-Avg。

### 3.3 Grounding 与计数（Table 6 / Table 7）

原表列序 Gemini 1.5 Pro | Grounding DINO | Molmo 72B | InternVL2.5-78B | Qwen2.5-VL-72B | 7B | 3B：

| 基准 | Gemini 1.5 Pro | Grounding DINO | Molmo 72B | InternVL2.5-78B | 72B/7B/3B |
|---|---|---|---|---|---|
| RefCOCO val | 73.2 | 90.6 | – | 93.7 | 92.7 / 90.0 / 89.1 |
| RefCOCO testA | 72.9 | 93.2 | – | 95.6 | 94.6 / 92.5 / 91.7 |
| RefCOCO testB | 74.6 | 88.2 | – | 92.5 | 89.7 / 85.4 / 84.0 |
| RefCOCO+ val | 62.5 | 88.2 | – | 90.4 | 88.9 / 84.2 / 82.4 |
| RefCOCO+ testA | 63.9 | 89.0 | – | 94.7 | 92.2 / 89.1 / 88.0 |
| RefCOCO+ testB | 65.0 | 75.9 | – | 86.9 | 83.7 / 76.9 / 74.1 |
| RefCOCOg val | 75.2 | 86.1 | – | 92.7 | 89.9 / 87.2 / 85.2 |
| RefCOCOg test | 76.2 | 87.0 | – | 92.2 | 90.3 / 87.2 / 85.7 |
| ODinW | 36.7 | 55.0 | – | 31.7 | 43.1 / 37.3 / 37.5 |
| PointGrounding | – | – | 69.2 | – | 67.5 / 67.3 / 58.3 |

**Table 7 计数**：CountBench——Gemini 1.5-Pro 85.5、GPT-4o 87.9、Claude-3.5 Sonnet 89.7、Molmo-72B 91.2、InternVL2.5-78B 72.1、**Qwen2.5-VL-72B 93.6**（原文说 72B 用「detect then count」式 prompt 取得）。

要点：72B 在 RefCOCO val 92.7 仍略低于 InternVL2.5-78B 93.7 与 Grounding DINO 90.6（更高），但 Open-vocab 检测 ODinW 43.1 超过 InternVL2.5-78B 31.7 与 Gemini 36.7（低于专用模型 Grounding DINO 55.0）；PointGrounding 72B 67.5 / 7B 67.3 接近 Molmo-72B 69.2；**3B 在 PointGrounding（58.3）与 RefCOCO+ testB（74.1）上明显掉队**，7B/72B 差距小。

### 3.4 多模态综合、纯文本与 Agent

**Table 3（多模态综合，列序见原表；下的 `-` 表示原表未报告）**：

| 基准 | Claude-3.5-Sonnet | GPT-4o | InternVL2.5-78B | Qwen2-VL-72B | **2.5-VL-72B** | 7B | 3B |
|---|---|---|---|---|---|---|---|
| MMMU val | 68.3 | 69.1 | 70.1 | 64.5 | **70.2** | 58.6 | 53.1 |
| MMMU-Pro overall | 51.5 | 51.9 | 48.6 | 46.2 | **51.1** | 38.3 | 31.56 |
| MathVista mini | 67.7 | 63.8 | 72.3 | 70.5 | **74.8** | 68.2 | 62.3 |
| MATH-Vision full | – | 30.4 | 32.2 | 25.9 | **38.1** | 25.1 | 21.2 |
| MathVerse mini | – | 50.2 | 51.7 | – | **57.6** | 49.2 | 47.6 |
| MMBench-EN test | 82.6 | 83.4 | 88.3 | 86.9 | **88.6** | 83.5 | 79.1 |
| MMStar | 65.1 | 64.7 | 69.5 | 68.3 | **70.8** | 63.9 | 55.9 |
| MuirBench | – | 68.0 | 63.5 | – | **70.7** | 59.6 | 47.7 |
| BLINK val | – | 68.0 | 63.8 | – | **64.4** | 56.4 | 47.6 |
| CRPE relation | – | 76.6 | 78.8 | – | **79.2** | 76.4 | 73.6 |
| RealWorldQA avg | 60.1 | 75.4 | 78.7 | 77.8 | 75.7 | 68.5 | 65.4 |
| MTVQA | 25.7 | 27.8 | 31.9 | 30.9 | **31.7** | 29.2 | 24.8 |
| MME-RealWorld en | 51.6 | 45.2 | 62.9 | – | **63.2** | 57.4 | 53.1 |
| MMVet turbo | 70.1 | 69.1 | 72.3 | 74.0 | **76.2** | 67.1 | 61.8 |
| MM-MT-Bench | 7.5 | 7.72 | – | 6.59 | **7.6** | 6.3 | 5.7 |
| MME sum | 1920 | 2328 | 2494 | 2483 | 2448 | 2347 | 2157 |

（注：原表在每行最左还有一个 "Previous Open-source SoTA" 列，本表略去；MME sum 与 RealWorldQA 上 72B 并非最高，MME sum 低于 InternVL2.5-78B 2494 与 Qwen2-VL-72B 2483，RealWorldQA 低于 InternVL 78.7、Qwen2-VL 77.8 与 GPT-4o 75.4。）

**Table 5（OCR / 文档 / 图表，列序 Claude | Gemini 1.5 Pro | GPT-4o | InternVL2.5-78B | 72B | 7B | 3B）摘录**：

| 基准 | Claude-3.5 | Gemini 1.5 Pro | GPT-4o | InternVL2.5-78B | 72B / 7B / 3B |
|---|---|---|---|---|---|
| CC-OCR | 62.5 | 73.0 | 66.9 | 64.7 | **79.8** / 77.8 / 74.5 |
| OmniDocBench edit en/zh ↓ | 0.330/0.381 | 0.230/0.281 | 0.265/0.435 | 0.275/0.324 | **0.226/0.324** / 0.308/0.398 / 0.409/0.543 |
| AI2D w. M. | 81.2 | 88.4 | 84.6 | 89.1 | 88.7 / 83.9 / 81.6 |
| TextVQA val | 76.5 | 78.8 | 77.4 | 83.4 | 83.5 / **84.9** / 79.3 |
| DocVQA test | 95.2 | 93.1 | 91.1 | 95.1 | **96.4** / 95.7 / 93.9 |
| InfoVQA test | 74.3 | 81.0 | 80.7 | 84.1 | **87.3** / 82.6 / 77.1 |
| ChartQA test Avg. | 90.8 | 87.2 | 86.7 | 88.3 | 89.5 / 87.3 / 84.0 |
| OCRBench | 788 | 754 | 736 | 854 | **885** / 864 / 797 |
| OCRBench_v2 en/zh | 45.2/39.6 | 51.9/43.1 | 46.5/32.2 | 49.8/52.1 | **61.5/63.7** / 56.3/57.2 / 54.3/52.1 |

原文称 OCRBench_v2 上 72B 超过最强对照 Gemini 1.5-Pro 英文 9.6%、中文 20.6%（61.5−51.9=9.6；63.7−43.1=20.6，与表一致）。ChartQA 72B 89.5 低于 Claude 90.8；AI2D 88.7 低于 InternVL2.5-78B 89.1。**3B 在 OmniDocBench（0.409/0.543）与 OCRBench（797）上明显弱于 7B**。

**Table 4（纯文本，摘录 72B 对照）**：MMLU-Pro 71.2（Qwen2.5-72B 71.1）· MMLU-redux 85.9（86.8）· LiveBench-0831 57.0（52.3）· GPQA 49.0（49.0）· MATH 83.0（83.1）· GSM8K 95.3（95.8）· HumanEval 87.8（86.6）· MultiPL-E 79.5（75.1）· IFEval 86.3（84.1）——「保持语言能力」在数字上基本成立（略降 MMLU-redux/MATH/GSM8K，略升 LiveBench/Code/IFEval）。

**Table 9（GUI Agent，72B 摘录）**：ScreenSpot 87.1（Gemini 2.0 84.0、Claude 83.0、Aguvis-72B 89.2）；ScreenSpot Pro **43.6**（Aguvis-72B 23.6、Qwen2-VL-72B 1.6、Claude 17.1）；Android Control High/Low EM 67.36 / 93.7（Aguvis 66.4 / 84.4）；AndroidWorld SR 35%（Claude 27.9%、Aguvis 26.1%）；MobileMiniWob++ 68%；**OSWorld 8.83 低于 Claude 14.90 与 Aguvis-72B 10.26**。

---

## 4. 意义与局限

### 意义

1. **把「原生分辨率」做成可负担的工程方案**：28 倍数对齐 + 14×14 patch + 4 层 full attention + 窗口注意力 + 2×2 MLP merger，使计算随 patch 数线性增长；三档模型共用同一 ViT，规格清晰、可复现，是后续 Qwen3-VL 等工作的直接基线。
2. **时间建模回到「物理时间」**：把 MRoPE 的 temporal ID 从「帧序号」改成「绝对时间」，并配合动态 FPS 训练与双时间戳格式，使同一模型在不同采样率下语义一致、能输出秒级时间段。这是「时序定位」类指标（对应 VideoQC T1）少见的开源大模型级方案。
3. **grounding 从相对坐标走向绝对像素 + 点**：绝对坐标 + 点定位 + 「>10,000 类」开放词表 + CountBench 93.6，把定位/计数从「检测框回归」变成语言模型的原生输出。
4. **数据配方公开度较高**：三阶段 4.1T token、四阶段图文打分、HTML 文档统一格式、8 域/30 子域过滤 + 规则/模型双层过滤 + CoT 拒绝采样，给出了可迁移的「数据质量」方法论。
5. **语言能力不被多模态拖累**：Table 4 显示 72B 在纯文本基准上与 Qwen2.5-72B 互有胜负，支撑「一个骨干多模态训」的路线。

### 局限（原文未自述，由本文据表与正文归纳）

1. **长视频评测预算有限**：所有视频基准一律 **≤768 帧、≤24,576 video tokens**；「数小时视频 + 秒级定位」的能力主张在实际评测里被这两条上限约束（按 768 帧打满只能给每帧约 32 token，推算）。超出预算的素材仍需抽帧，细节漏检风险依旧。
2. **视频未做偏好对齐**：DPO 只覆盖 image-text 与 pure text，视频输出对齐目标只有 SFT 的监督信号——视频「质量/时序/主体一致性」这类主观判断与人类偏好的一致性没有保证（这正是 VideoQC 用 Qwen 做 T3.2 rubric 时暴露的问题之一）。
3. **小模型的细粒度/时序能力是硬约束**：3B 在 TempCompass 64.4（72B 74.8）、Charades-STA 38.8（50.9）、MMVU 与 Video-MMMU 直接未报数；PointGrounding 58.3（7B 67.3）、RefCOCO+ testB 74.1（72B 85.7）。3B 与 7B/72B 并非等比缩放。
4. **长视频 QA 上并未全面超过闭源**：LongVideoBench 60.7 vs GPT-4o 66.7 / Gemini 64.0；MMVU 62.9 vs 67.4 / 65.4；Video-MMMU 60.2 vs 61.2；Video-MME 两者 w/o sub 73.3 低于 75.0、w sub 79.1 低于两者。
5. **OSWorld 仍弱**：8.83 vs Claude 14.90，在线真实桌面 agent 距闭源有差距（AndroidWorld/MobileMiniWob++ 领先）。
6. **技术报告披露口径**：无训练超参、算力、数据规模/配比的细分表；无系统性失败模式、幻觉、安全评测；未给出 temporal ID 与秒的映射公式与 Figure 1 细节（本文文本提取无法核对，需复核原文 Figure 1 / 官方实现）。非同行评审论文。
7. **与 reading_notes 的出入**：notes 第 273 行写「2025-03」与「23 页」——原文 v1 标注为 **19 Feb 2025**，页数无法从文本提取核对（引用时建议只写 arXiv:2502.13923v1 / 2025-02-19）；notes 第 286 行「DPO 只针对图文数据」应为「image-text + pure text，不含视频」。

---

## 5. 对 VideoQC 的启发

> 对应项目：T1 时序 / T2 主体 / T3 语义 / T4 画质 / T5 OCR / T6 运动 / T7 音画；阶段 P0–P4。dev10 现状（README）：T2.1 CLIP 帧间相似度对 `subject_drift` AUC=0.875（单标签）/ 1.0（v2 多标签重算）；T3.1 无效；T3.2 Qwen2.5-VL-3B 4-bit 5 维 rubric 零样本 AUC=0.500、`5000831` 未检出；Qwen3-VL-4B/8B 语义对齐明显改善（8B 标签级 P/R/F1=1.0），但 `subject_consistency` 仍塌缩。

### 5.1 给 T1 / T3.2：帧数协议与「视频输入」路径

- **原文口径**：每视频 ≤768 帧、≤24,576 video tokens（§3.3.4）；评测基准是「一帧几十到几百 token」的预算规模。而 VideoQC dev10 的 T3.2 是 **8 帧（max_side 480）**（后 Qwen3-VL 迭代到 12 帧）× 5 维 rubric 单次贪心解码。8 帧对 `flicker`/`subject_drift` 这类局部时序异常几乎必然欠采样；
- **token 预算并非瓶颈**：按 §2.1 的「高宽 resize 到 28 倍数 + 14 patch + 2×2 merger」，每帧视觉 token 约 (H/28)×(W/28)（推算；视频按 §2.1.1 相邻两帧成组可能再减半，原文未给确切倍数，需实测）。以 480×270 → 约 476×280 计 ≈ 180 token/帧（推算）：8 帧 ≈ 1.4k、24 帧 ≈ 4.3k、32 帧 ≈ 5.8k，**都远低于 24,576 的上限**；反过来说 768 帧打满只剩约 32 token/帧（推算）。因此把 `run_vlm_dev.py --frames` 提到 **16 / 24 / 32 帧**在 token 预算上完全可行，真正的约束是 12GB 显存下的 prefill 峰值与延迟（当前 12 帧 × 4-bit 已可控）；
- **建议先做「帧数阶梯」消融**：固定 prompt / 模型 / n_samples，仅扫 `--frames ∈ {8, 12, 16, 24}`，在 dev10 上分别记录 T2.1 式的 `subject_consistency` AUC 与 `semantic_mismatch` 命中，确认收益拐点后再定默认帧数——这也是对「3B 4-bit + 8 帧不足以做门禁」这一结论的因果拆解（帧数 vs 容量 vs 解析）。

### 5.2 给 T1 / T2：把绝对时间信息真正「喂进去」

- **现状缺口（已核代码）**：`videoqc/judge/vlm_judge.py::score_frames` 把帧转成 PIL 列表后走 `processor(text=..., images=imgs)`；按原文 §2.1.3，**图像路径的 temporal ID 恒定**——等于主动放弃了 Qwen2.5-VL 最核心的绝对时间 MRoPE，`flicker`/`frozen` 这类依赖「帧间时间间隔」的判断拿不到时间线索；
- **建议**：① 改用 `qwen-vl-utils` 的**视频输入路径**（传 video 或带 `fps`/`timestamps` 的 metadata），让 processor 按真实采样率构造 temporal ID（具体字段名与默认 fps 需复核 qwen-vl-utils 版本）；② 退一步，至少在 prompt 中**显式列出每帧时间戳/帧间隔**（原文 §2.2.1 明确模型被训练过理解「秒」与「hmsf」两种时间格式），并在报告里写出视频源 fps 与实际采样间隔（`videoqc/io.py` 的 ffprobe 元信息已含 `fps` 字段）；
- **对 T1 的额外用法**：原文训练了视频 grounding（Charades-STA mIoU 50.9，GPT-4o 35.7），可在 T1 侧尝试让 VLM 输出**异常发生的时间段**（秒级），与帧差/光流类 T1.1–T1.4 做交叉验证，而不是只让它打 1–5 分。

### 5.3 给 T3.2 / P3 选型：3B 只是低成本基线，容量效应要单独验证

- 原文 3B 与 7B/72B 的差距是量化可见的（§3.2）：TempCompass 64.4 vs 71.7 vs 74.8、Charades-STA 38.8 vs 43.6 vs 50.9、PointGrounding 58.3 vs 67.3 vs 67.5；Video-MMMU / MMVU 两项 3B 未报数；
- 项目实测同向：Qwen2.5-VL-3B 4-bit 在 dev10 上 `subject_consistency` 均值 4.0 vs 4.0、AUC 0.500，分数坍缩在 1 与 5 两档；换 Qwen3-VL-4B/8B 后 `prompt_alignment`/`semantic_mismatch` 改善明显，但主体一致性仍弱（4B AUC 0.625、8B 0.500，8B 反而 4/4 drift 全给 5）——说明**主体漂移不是「换更大 VLM」能解决的**，交给 T2.1（CLIP 帧间相似度）更稳；
- **建议**：若还要保留 3B 作为对比基线，至少加一档 **Qwen2.5-VL-7B 4-bit**（同家族、同 prompt、同帧数）作为「容量控制变量」，把「代际进步（Qwen3-VL vs Qwen2.5-VL）」与「参数规模」分开；12GB 卡上 7B 4-bit 权重约 5GB（notes 既有估算），显存可承受（Qwen3-VL-8B 4-bit 实测 7.1GB）。

### 5.4 给 P2 / P3：视频偏好对齐得自己做，不能直接拿 rubric 分当 reward

- 原文 §2.3.4：DPO **不覆盖视频**（只有 image-text + pure text）；这意味着 Qwen2.5-VL 的视频「质量观」只来自 SFT 监督，和人工对「时序/主体/画质」的偏好存在系统性 gap——dev10 里 3B `subject_consistency` 塌缩、usable `0000037` 被 3B 误杀（semantic_mismatch 假阳性）、Qwen3-VL-4B `artifact_level` 全 5 饱和都是这类 gap 的表现；
- **建议**：P2 用 Qwen3-VL-8B（标签级 P/R/F1=1.0）+ evidence-first 做 teacher 预标注，人工复核确认后进入视频偏好对；P3 用 **GBDT（T1–T7 数值特征）+ LoRA（VLM 文本/证据特征）** 校准，把 VLM 的 rubric 分当**特征**而非**终值**；P4 Best-of-N 时对 T2（CLIP 帧间相似度）与 T4/T5 等可解释指标设最低门槛，防止 reward 过优化。

### 5.5 给 T5（OCR）/ T4（画质）：借用文档 omni-parsing 的结构化输出

- 原文的 QwenVL HTML 格式（`<p data-bbox>` / `<table data-bbox>` / `<div class="chart" data-bbox>` 等）+ 绝对像素坐标，天然适合 T5：可以要求模型返回**带 bbox 的文字/水印/字幕区域**，而不是整帧纯文本——这样就能把「水印误判为 text_error」（Qwen3-VL-4B 复测中已暴露）与正文识别错误区分开；
- 训练侧配方可直接参考：100 万合成图表（matplotlib/seaborn/plotly）+ 600 万真实表格经离线端到端表格识别模型过滤；OCR 覆盖多语言；
- T4 画质方面：原文的 `artifact_level` 类判断并非该模型的训练重点（SFT 专项只列了 Doc/OCR、Grounding、Video、Agent），加上 DPO 不含视频，T4 仍以像素域（sharpness / frozen_ratio / exposure）为主更可靠。

### 5.6 给 P0 / P2 标注与扩标：复刻数据质量流水线

- 原文 SFT 过滤流程（§2.3.1–2.3.3）：**8 主域 / 30 子域分类** → **规则过滤**（去重复、去截断/格式错误、去无关与有害）→ **模型过滤**（查询复杂度/相关性；答案正确性/完整性/清晰度/相关性/有用性）→ **拒绝采样**（只保留与 GT 一致、无 code-switching/过长/重复的输出，并校验中间推理是否真用到视觉信息）；
- 可直接迁移到 VideoQC：
  1. 扩标 25–30 条时按 **T1–T7 维度分域**，每个维度定义子类型（如 T2 下设 face_drift / body_drift / object_drift），对应原文「先分类、再按域过滤」；
  2. 人工标注前加一道「模型预标 + 规则自检」：重复/截断/过长输出直接丢弃（Qwen3-VL-4B 曾出现 1/30 解析失败——生成退化重复，正是原文 rejection sampling 要剔除的类型）；
  3. 用同一套「v2 多标签 schema」做一致性抽检（primary/secondary/candidate + 证据 + 1–5 rubric），避免单标签口径把坏片的次要问题误算成假阳性（dev10 已见）。

### 5.7 报告口径建议（P1 报告）

- 在每条 T3.2 记录里补齐：`frames`、`max_side`、**估算每帧 token**、是否 4-bit、时间戳是否入 prompt——对齐原文「≤768 帧 / ≤24,576 tokens」的可复现口径；
- 对视频类基准的引用一律写清口径（如 Video-MME 的 w/o sub vs w sub、MMBench-Video 为 0–2 分），避免把不同口径的数字混在一张对比表里。

---

## 6. 参考资料

- 原文：Qwen Team, Alibaba Group. *Qwen2.5-VL Technical Report*. arXiv:2502.13923v1 [cs.CV], 2025-02-19.。
- 原文内部引用（本笔记引用到的）：
  - Qwen2-VL（MRoPE 的前作）：Wang et al., 2024e（§2.1.3、§2.3）
  - 1D RoPE：Su et al., 2024（§2.1.3）
  - RMSNorm：Zhang & Sennrich, 2019；SwiGLU：Dauphin et al., 2017（§2.1.1）
  - Qwen2.5 LLM：Yang et al., 2024a（§2.2.2）
  - DataComp：Gadre et al., 2023（§2.2.2）
  - Grounding DINO：Liu et al., 2023c；SAM：Kirillov et al., 2023；copy-paste：Ghiasi et al., 2021（§2.2.1）
  - PixMo / Molmo：Deitke et al., 2024（§2.2.1、§3.3.3）
  - DPO：Rafailov et al., 2023；ChatML/OpenAI, 2024（§2.3）
  - CoT：Wei et al., 2022；DeepSeek-AI et al., 2024（§2.3.3）
  - Qwen2-VL-Instag 分类器：由 Qwen2-VL-72B 衍生（§2.3.2）
  - 评测基准（§3）：Video-MME（Fu et al., 2024a）、Video-MMMU（Hu et al., 2025）、MMVU（Zhao et al., 2025）、MVBench（Li et al., 2024d）、MMBench-Video（Fang et al., 2024）、LongVideoBench（Wu et al., 2024a）、EgoSchema（Mangalam et al., 2023）、PerceptionTest（Patraucean et al., 2024）、MLVU（Zhou et al., 2024）、LVBench（Wang et al., 2024g）、TempCompass（Liu et al., 2024c）、Charades-STA（Gao et al., 2017）、CountBench（Paiss et al., 2023）、ODinW（Li et al., 2022b）、ScreenSpot/ScreenSpot Pro、Android Control、AndroidWorld、MobileMiniWob++、OSWorld（§3.3.5）
- 项目内关联文档：
  - [reading_notes.md](../reading_notes.md) §8（第 270–308 行）——第 8 篇汇总笔记
  - [01_VBench.md](01_VBench.md)（T1/T4 指标来源）、[02_VideoScore.md](02_VideoScore.md)（VLM 打分）等其他单篇精读
  - `results/reports/p1_vlm_dev10.md`、`p1_vlm_dev10_qwen3vl4b.md`、`p1_vlm_dev10_qwen3vl8b.md`、`p1_multilabel_v2_eval.md`（T3.2 实测证据）
