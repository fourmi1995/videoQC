# VideoQC 项目复盘

> 日期：2026-12-25　|　代码：`videoqc/`（MIT）　|　数据：VideoFeedback 子集（Apache-2.0）
> 本文是**过程性复盘**，回答「为什么这么做、踩了什么坑、结果说明什么」；纯结论性汇总见 [`report.md`](report.md)。
> 所有数字可回溯到 `results/reports/*.json`。
> **读数字前请先看 [§0 分数口径](#0-分数口径名字怎么算什么意义)**——每个分数（AUC / pairwise / ρ / κ / ECE / usable_rate / oracle / teacher_quality…）的名称、计算方式、含义与「不能代表什么」都在那里统一定义。

---

## 0. 分数口径：名字、怎么算、什么意义

> 本文出现的分数很多，名称相近但含义完全不同。本节统一说明**每个分数怎么来的、怎么算的、代表什么、不能代表什么**。
> 实现位置都标注了，可直接对照代码。目录：
> §0.1 标签侧（`teacher_quality` 等）· §0.2 评估指标（AUC / pairwise / ρ / κ / ECE）· §0.3 Best-of-N（oracle / usable_rate / 边际增益）· §0.4 降质 penalty · §0.5 P1 指标编号（T1.1–T6.1）· §0.6 split 样本量 · §0.7 边界与注意
> **想知道「每个实验怎么设的、数据长什么样、train/val/test 怎么切」→ 直接看 [§9 实验设置、数据格式与划分](#9-实验设置数据格式与划分)。**

### 0.1 标签侧（被预测的「真值」）

| 名称 | 取值 | 怎么算 | 意义 / 不能代表什么 |
|---|---|---|---|
| `human_score_sum` | 7–20 | 数据集自带，5 维 × 1–4 分（`visual_quality` / `temporal_consistency` / `dynamic_degree` / `text_to_video_alignment` / `factual_consistency`）直接相加 | **外部真值，但只是「整体观感」**。不是可用性判定：一条 14 分的片子仍可能主体崩坏。仅用于相关性验证和 human 口径对照 |
| `human_usable` | 0/1 | `human_score_sum > 10`（阈值来自 `calibration_pack_v1` 最优二分类点） | 人工可用性二值标签。**仅原片有**；变体是继承原片的值（见 §0.7 边界） |
| `parent_quality_5` | 1–5 | `human_score_sum` 分段映射（≥17→5、≥14→4、≥11→3、≥9→2、否则 1），[`build_dataset.py#L63`](../videoqc/data/build_dataset.py#L63) | 把人工总分粗压成 5 档，用于 human 口径的 `teacher_quality` |
| `rubric_composite` | 1–5 连续 | `mean(prompt_alignment, subject_consistency, temporal_quality) × 0.75 + (6 − artifact_level) × 0.25`，[`build_dataset.py#L104`](../videoqc/data/build_dataset.py#L104) | Qwen3-VL 或 agent 的 rubric 四项合成。**artifact_level 是反向项**（越大越差），所以用 `6 − x` 转正 |
| `vlm_quality_5` | 1–5 整数 | `round(rubric_composite)`，clamp 到 1–5 | 原片的 `teacher_quality` 直接取它 |
| **`teacher_quality`** | **1–5 整数** | 原片：`round(rubric_composite)`（agent 标注）；**变体：`max(1, 原片 − penalty)`**，penalty 见 §0.4 | **P3/P4 的主标签，但它是「构造出来的弱标签」，不是独立观测**。变体那部分等于把「降质严重度」写死成标签——所以评估变体时，指标衡量的是「模型能否复原既有设计」，不是「能否发现新缺陷」 |
| `teacher_usable` | 0/1 | 原片：`verdict == "usable"`；变体：`teacher_quality >= 3` | P3 二分类目标（`p_usable` 就是预测它） |
| `teacher_penalty` | 0–5 | 建库时写死，见 §0.4 | 降质阶梯。**它同时是「变体标签的生成参数」**，这一点必须在读结果时记住 |
| `verdict` | usable / … | agent 逐张看 contact sheet 给出 | teacher 的原始判定，比 `teacher_quality` 更宽松 |

### 0.2 排序 / 判别指标（评估用）

| 名称 | 怎么算 | 意义 | 读的时候注意 |
|---|---|---|---|
| **AUC**（`auc`） | 二分类 ROC-AUC：`P(正样本得分 > 负样本得分)`，[`train_reward.py#L117`](../scripts/train_reward.py#L117) | 随机抽一个正样本和一个负样本，模型把正样本排前面的概率。0.5 = 瞎猜，1.0 = 完美 | 主标签不平衡（`teacher_usable` 正例 **25.5%**，其中原片 77.2% / 变体 22.0%），**AUC 有相当一部分来自「原片 vs 变体」这种粗区分**——所以要看 `auc_original_only` 才知原片内部排序能力 |
| **`auc_original_only`** | 同上，但只在 `variant == "original"` 子集上算（n=38/56） | 只在原片内部比较，看模型能否分辨「好原片 vs 差原片」 | **样本极小（38/56），波动大**，只能当方向参考 |
| **pairwise 一致率**（`pairwise.acc`） | 同 clip 内两两比较：预测分高者是否等于 `teacher_quality` 高者（平局跳过），[`train_reward.py#L125`](../scripts/train_reward.py#L125) | 衡量**排序**能力。比 AUC 更贴近真实用途（从 N 个候选里挑最好的） | 变体对之间的「真值」是 penalty 阶梯，所以 pairwise 高只能说明「模型排得动降质」，不能推出「模型懂审美」 |
| **Spearman ρ** | 两个变量的**秩**相关系数 | 单调关系强度，对离群值不敏感。ρ=0 表示无单调关系 | 只测单调、不测线性；`ρ=0.183` 虽显著（p 极小）但**数值上几乎无排序力** |
| **argmax 的并列问题** | 打分只有 17 个取值（1–5 按 0.25 步进）时，池内最高分经常并列；`max()` 取第一个 = 随机破平 | §5.5 的 `vlm` 策略就是 argmax，所以它的结果含破平随机性 | 报数时应给「并列取平均的期望值」或「随机破平的区间」，不能把一次抽样的值当精确测量（§5.5 已按此修正） |
| **Cohen's κ** | 两名标注者一致率扣除随机一致 | 分类一致性。0 = 随机，1 = 完全一致 | κ 低不一定是「错」，可能是**尺度不同**（严格 vs 宽松口径），见 §5.2 |
| **ECE**（`ece`） | 等频 10 箱，`Σ (n_i/n)·|mean_prob_i − mean_label_i|`，[`calibrate.py#L36`](../videoqc/reward/calibrate.py#L36) | 校准误差：模型说 0.7 的样本里，实际有多少是正例 | 与 AUC 正交：AUC 管排序，ECE 管**概率能不能直接当阈值用** |
| **Brier** | `mean((p − y)²)` | 概率预测的均方误差，同时惩罚排序错和过度自信 | 越小越好；0.25 是常量 0.5 预测的基线 |

### 0.3 Best-of-N 相关（P4 / §5.4 / §5.5）

| 名称 | 怎么选 | 报告的是 | 意义 |
|---|---|---|---|
| `random` | 从抽出的 N 个里随机取 1 个 | 选中候选的 `teacher_quality` 均值（下标 N 下同） | **下界 / 基线**。N=16 时理论上等于全池均值（实测全池 3936 条均值 = **1.779**；表里的 1.793 / 1.789 是 246 次抽样的估计值，抽样噪声约 ±0.065） |
| `clip_i` | 按 T3.1 CLIP 图文相似度取最大 | 同上 | 「只看语义对齐」的弱基线 |
| `reward` | 按 P3 全特征 GBDT 的 `p_usable` 取最大 | 同上 | 主策略 |
| `reward_pixel` | 按**只用 37 维像素特征**训练的 GBDT 取最大 | 同上 | **弱 reward 对照**，用来复现 reward hacking |
| `oracle` | 按 `teacher_quality` 取最大（真实标签） | 同上 | **理论上界**，不参与实际选择。`reward / oracle` 即「拿到 oracle 的百分之几」 |
| **`usable_rate`** | 选中候选的 `teacher_usable` 均值 | 选中候选可用的比例 | 「选出来的东西能不能交付」 |
| **N 曲线 / compute-optimal N** | N ∈ {1,2,4,8,16}，每点 80 次无放回抽样（N=16 为全池） | 每个 N 下各策略的 `mean_quality` | 边际增益递减 → N=4 是甜点；**N 越大越靠 reward 的质量**，选错策略（如 `vlm`）时 N 越大反而越差 |
| **边际增益**（§5.4 的 +0.399 / +0.195 / +0.096 / +0.036） | `Δmean_quality / ΔN`，即**每多生成一个候选**换来的质量 | 全特征 reward：1→2 总增 0.399（÷1）、2→4 总增 0.390（÷2=0.195）、4→8 总增 0.385（÷4=0.096）、8→16 总增 0.292（÷8=0.036） | 总增益几乎不变（≈0.39），但**分母翻倍**，所以单位算力收益单调递减 → 这就是 N≈4 的依据 |
| **top-k 曲线**（§5.4 的 top-1 2.561 → top-15 1.831） | 把全池 16 个候选按 reward 排序，取前 k 个的**平均** `teacher_quality` | 不是「选前 k 个当结果」，而是「reward 的排序在 top-k 范围内还有多少可信度」 | 曲线掉得越快 = reward 只有 top-1 可信。pixel-only 从 2.561 掉到 1.831，全特征从 3.240 掉到 1.779——**注意两者终点相同（都是全池均值），差别在起点** |

### 0.4 降质变体与 penalty（label 的生成参数）

`penalty` 在建库时写死（[`build_dataset.py#L34`](../videoqc/data/build_dataset.py#L34)），决定变体 `teacher_quality = max(1, 原片 − penalty)`：

| 变体 | penalty | 变体 | penalty |
|---|---:|---|---:|
| `low_res_050` | 1 | `shuffle_adj` | 3 |
| `low_res_025` | 2 | `shuffle_rnd1` | 3 |
| `low_res_015` | 3 | `frozen_030` | 1 |
| `noise_10` | 1 | `frozen_050` | 2 |
| `noise_20` | 4 | `frozen_070` | 3 |
| `noise_30` | 4 | `truncate_075` | 1 |
| `noise_40` | 5 | `truncate_050` | 2 |
| `wrong_prompt` | 5 | | |

**同一 penalty 是否等价？** 不等价：`low_res_015`、`shuffle_adj`、`frozen_070` 都是 3，但破坏方式完全不同（糊 / 乱序 / 冻帧）。这一点在 §5.5 很关键——如果 VLM 对这四种都给近乎一样的分，说明它分辨不出「像素级降质」。

### 0.5 P1 指标编号（13 维）

上表之外的「T1.1 / T4.1 / T6.1」等编号，是 P1 指标层的 13 个可解释维度（实现在 `videoqc/metrics/`）：

| 编号 | 名称 | 怎么算 | 方向 |
|---|---|---|---|
| T1.1 | `frame_ssim` | 相邻帧 RGB SSIM 均值（data_range=255） | 越高越稳（0–1） |
| T1.2 | `flow_warp_error` | TV-L1 光流把前一帧 warp 到后一帧的平均像素误差 | 越低越稳（0–1） |
| T1.3 | `temporal_jitter` | 相邻帧平均绝对像素差（0–255） | 越低越稳 |
| T1.4 | `flicker` | 帧均 luma 的绝对差均值（0–255） | 越低越稳 |
| T2.1 | `frame_frame_similarity` | 相邻帧 CLIP 余弦（mean/min/std） | 越高越一致 |
| T2.2 | 参考图相似度 | 抽帧与参考图的 CLIP 余弦；无参考图 → `not_applicable` | 越高越一致 |
| T3.1 | `clip_i` | 抽帧与 prompt 的 CLIP 余弦均值（−1..1） | 越高越对齐 |
| T3.2 | VLM rubric | Qwen3-VL 逐帧给 `prompt_alignment` / `subject_consistency` / `temporal_quality` / `artifact_level`（1–5） | 前三越高越好；`artifact_level` 反向 |
| T4.1 | `sharpness` | 灰度 Laplacian 方差的帧均值 | 越高越「锐」——**但噪声也会抬高它**（§4.4） |
| T4.2 | `frozen_ratio` | 相邻帧平均绝对像素差 < 阈值的帧对占比 | 越低越好 |
| T4.3 | `exposure` | `mean_luma` / `dark_ratio` / `bright_ratio` | 看是否过暗/过曝 |
| T5.1 | OCR CER | tesseract 识别抽帧文字 vs prompt 期望文字的字符错误率（`conf<55` 视为未检出） | 越低越好；仅当 prompt 抽出文字时适用 |
| T6.1 | `flow_magnitude` | 光流模长统计 + 静态帧占比 | 描述运动量，不是质量分 |

**注意**：编号里的「T」是「Task/指标项」序号，**不是任务编号**（§2 的 P0–P6 才是阶段编号）。

### 0.6 split 名称（每个数字的样本是谁）

| split | 候选总数 | 其中原片 | 其中变体 | 是什么 |
|---|---:|---:|---:|---|
| train | 1824 | 114 | 1710 | 训练集（按 prompt 划分） |
| val | 608 | 38 | 570 | 调参 / 拟合校准器用 |
| test | 608 | **38** | 570 | 同分布测试集 |
| test_unseen | 896 | **56** | 840 | 4 个**训练时没见过的生成器**（fastsvd / hotshot / zs_576w / anidiff）上的测试集 |

**读法**：`AUC 0.811 (n=608)` 用的是全部 608 条候选；`auc_original_only 0.446 (n=38)` 只用其中的 38 条原片——两个数字的样本差 16 倍，不能互相对齐。表里的 `n` 都是**候选数**，不是 clip 数（246 个 clip 被拆到不同 split）。

> 划分规则、60/20/20 的由来、以及「为什么 pairwise 数不是 C(16,2)」的细节见 [§9.1](#91-训练--验证--测试划分)。

### 0.7 边界与注意（读数字前必须知道）

1. **`teacher_quality` 是构造标签**：原片来自 agent 的 VLM rubric，变体来自「原片 − penalty 阶梯」。它**不是**人工 pairwise 金标，也不是独立测量。
2. **变体上没有任何人工分**：`points.jsonl` 里 3936 条全带 `human_score_sum`，但变体的值是**继承原片**的（`noise_40` 和它的 original 同为 12）。所以 human 口径下变体之间的 pairwise 只有 0.576——不是模型差，是标签被抹平了（§5.3）。
3. **AUC 与 pairwise 不可混读**：AUC 是二分类阈值无关的，pairwise 是同 clip 内的比较。两者可以一个高一个低（见 §5.3 的 human 口径）。
4. **`oracle` 不是「正确答案」**：它是 `teacher_quality` 的 argmax，和主标签同源，所以 oracle 与 reward 的差距只说明「相对这套标签的上界」。
5. **VLM 分（`rubric_composite`）与 `teacher_quality` 同源**：所以 §5.5 里 `VLM-as-reward` 的 ρ=0.183 是「自己 vs 自己」的对比——它衡量的是「rubric 综合分能不能恢复出按 penalty 阶梯打出来的标签」，不是「VLM 能不能看出画质」；另外 `rubric_composite` 只有 17 个取值，argmax 有并列问题（见 §0.2 与 §5.5）。

---

## 1. 目标：要解决什么问题

### 1.1 业务问题

视频生成（Wan / Sora / Kling / fastsvd 等）的**一次成功率很低**，而重试成本是 3–10× 算力。实际生产中常见的困境：

- 批量生成 16 个候选，人工逐个看完再挑，**成本比生成还高**；
- 只靠肉眼抽查，坏的（糊、噪、卡帧、主体崩）会漏到下游；
- 换模型/换 prompt 后，**没有可比的量化基线**，调优全靠感觉。

### 1.2 项目目标

做一个**全本地、零 API 费用**的视频质量评分与偏好奖励工具，输出三件事：

1. **多维可解释分数**：13 个维度（时序一致性、主体一致性、语义对齐、画质、文字渲染、运动统计），每维带 `raw / normalized / flag`，能说清「哪一维坏了」；
2. **失败原因 + 建议动作**：`flicker` → 换 sampler；`subject_drift` → 锁参考图/换 seed；`semantic_mismatch` → 重写 prompt；
3. **候选排序能力**：给定 N 个候选，选出最好的那个（Best-of-N），并回答「N 取多少最划算」。

### 1.3 约束条件（决定了所有技术选型）

| 约束 | 后果 |
|---|---|
| 零 API 费用 | 只能用开源模型本地跑，不能用 GPT-4V / Gemini 打分 |
| 主力 GPU 12GB（3080Ti） | VLM 必须 4-bit 量化；不能同时驻留 VLM + VideoScore + 生成模型 |
| 服务态不能常驻大模型 | 打分模型必须「轻量可缓存」，重模型离线批跑 |
| 数据只有开源子集 | 没有人工 pairwise 金标，teacher 标签必须自己造 |

---

## 2. 任务拆解：P0–P6 各自在干什么、为什么

| 阶段 | 任务 | 为什么必须做这一步 |
|---|---|---|
| **P0** | 指标定义、10 条人工初判、阅读 9 篇论文 | 先定口径再写代码。**没有人工初判就无法判断自动 flag 是准还是误报**——事实证明这一步救了后面很多坑（见 §4.2） |
| **P1** | 13 维指标层 + CLI + 批量报告 | 这是「可解释性」的来源。纯 VLM 打分是黑盒，出问题无法归因；像素域指标能精确指出「是闪烁还是糊」 |
| **P2** | 降质候选生成 + 偏好数据构造 + teacher 标注 | **没有 pairwise 数据就训不了 reward**。没有预算做人工标注，所以用降质变体「免费造偏好」（原片 > 变体），再用 VLM 标注原片质量 |
| **P3** | Reward 模型（GBDT）+ 校准 + 消融 | 单指标不可靠（见 §5.2 的负相关），必须**多源特征融合**；校准是为了让 p_usable 能直接当阈值用 |
| **P4** | Best-of-N + reward hacking 实验 | 光有 reward 不够，还要回答「用它选 N 个划不划算」「会不会被钻空子」——这是**决策价值**所在 |
| **P5** | FastAPI / Gradio / 榜单 / 文档 | 工具要能被别人用，否则只是脚本集合 |
| **P6**（可选） | 图像端 mini GRPO（在线 RL） | 闭环验证：reward 能不能**反过来改生成器**，而不只是「生成后筛选」。见 §8 |

### 2.1 关键设计决策：为什么是「手工指标 + GBDT」而不是「端到端 VLM」

这是全项目最核心的一个选择，事后被两组实验**双向验证**：

- **VLM 直接当 reward 会失效**（§5.5）：Qwen3-VL rubric 分与真实质量 ρ 只有 **0.183**，N=16 时选出的质量 **1.650**（并列取平均的期望 1.631）低于随机 **1.779**——它把噪点画面（noise_40）打了 3.414 分，比原片 3.394 还高；
- **纯像素指标也会被钻空子**（§5.4）：只用 pixel 特征的弱 reward 会把「冻结、低分辨率、高 SSIM」的坏片排前面，top-1 质量 2.561 → top-15 掉到 1.831。

所以必须**融合**：像素域管「糊/噪/卡帧」，CLIP 和 VLM 管「语义/主体」。GBDT 干的就是这个融合，test AUC 0.811 vs 单信号最强 0.785。

---

## 3. 数据量

### 3.1 原始数据

| 项 | 规模 | 说明 |
|---|---|---|
| 原片 | **246 条** | VideoFeedback test/annotated 子集，Apache-2.0，11 个生成模型 |
| 人工评分 | 5 维 × 1–4 分，总分 7–20 | 数据集自带，作为「外部真值」用于相关性验证（**不是**我们的 teacher 标签） |
| 视频规格 | 多为 512×320 / 2s / 8fps | 短、低分辨率——这直接导致后面 OCR 和 sharpness 的坑 |

### 3.2 合成偏好数据

| 项 | 规模 | 构造方式 |
|---|---|---|
| 降质变体 | **15 种** | `low_res`×3、`noise`×4、`truncate`×2、`frame_shuffle`×3、`frozen`×3、`wrong_prompt`×1；帧级处理，**不重新生成**（省算力） |
| pointwise | **3936 条** | 246 × 16（原片 + 15 变体） |
| pairwise | **17622 条** | 同 clip 内两两比较；其中 original_vs_variant 3690、variant_variant 13932 |
| 划分 | train 1824 / val 608 / test 608 / **test_unseen 896** | 按 prompt 划分，同 clip 变体不跨 split；`test_unseen` 是 4 个**训练时没见过的生成器**，用于测跨模型泛化 |

### 3.3 标注与特征规模

| 项 | 规模 | 说明 |
|---|---|---|
| VLM teacher 标注 | **246 条全覆盖** | agent 逐张审阅 4 帧 contact sheet，给 verdict + 4 维 rubric + 失败标签 + 证据 |
| 第三方交叉验证 | 246 条 | Qwen3-VL-4B 独立跑同一 rubric，用于量化单标注者偏置 |
| 人工抽检 | 96 条（10% 分层） | agent 逐条判定，用于检验合成标签质量 |
| Reward 特征 | **62 维** | pixel 37 + clip 13 + vlm 6 + vs 6 |

### 3.4 算力消耗（3080Ti 12GB）

| 任务 | 规模 | 耗时 | 显存峰值 |
|---|---|---|---|
| P1 全量（VLM rubric + VideoScore） | 246 条 | **4845s（80.8min）** | 约 7GB |
| 变体侧 VLM rubric | 3936 条（两路并行） | 约 5.5h | 7.2GB |
| 补齐 6 条缺口 | 6 条 | VLM 2 条 + VS 4 条（首条 143.9s 含加载） | — |
| Track B LoRA v1 | 1200 对 × 1 epoch | 2252s（38min） | 6.0GB |
| Track B LoRA 加强版 | 7954 对 × 2 epoch | 训练 31171s（8.7h）+ 全候选评估 864s | 6.0GB |
| P6 mini GRPO | 200 步 × G=4 × 512² × 8 步去噪 | 2593s（43min）+ 前后对比 eval 36s | 8.6GB（VAE upcast fp32） |

---

## 4. 踩过的坑（按代价从大到小）

### 4.1 【最贵】合成阶梯标签是错的——96 条抽检直接推翻

**做法**：最初为了省 GPU，用「原片人工总分 − 降质 penalty」合成 teacher 标签（`human_sum_ladder`）。

**问题**：抽检 96 条后发现：

| 自动 quality | n | 人工判 usable | usable 率 |
|---|---:|---:|---:|
| 1 | 68 | 19 | **0.28** |
| 2 | 19 | 7 | 0.37 |
| 3 | 4 | 1 | 0.25 |
| 4 | 5 | 1 | **0.20** |

- 一致率 **0.656**，Cohen's **κ = −0.039**（等于瞎猜）；
- **单调性完全缺失**：quality=1 的 usable 率（0.28）反而**高于** quality=4（0.20）；
- 自动标签把 96 条里 87 条压到 quality≤2，但人工看这 87 条里有 27 条画面其实可用。

**根因**：人工总分衡量的是「整体观感」，而 usable 是「能不能交付」；降质 penalty 是线性叠加，但人眼对「糊」和「冻」的容忍度不是线性的。

**修复**：**彻底放弃合成阶梯标签**，改为 agent 直接当 VLM 标注员，逐张看 contact sheet 打 verdict + rubric。246 条全覆盖。

**代价**：约 246 条 × 人工审阅 + 后续全部重训。**教训：标签质量 > 模型复杂度，任何省标注成本的做法都要先小样本验证。**

### 4.2 【隐蔽】`+vlm` 特征的「提升」是假的——分布捷径

**现象**：P3 消融里加 VLM 特征后 test AUC 从 0.787 → **0.799**，看起来 VLM 特征很有用。

**真相**：当时变体（3690 条）没有 VLM 特征，只有原片（246 条）有。模型完全可以学到一个捷径：**「这个特征缺失 = 我是变体」**。而变体的标签本来就更差。所以「提升」来自分布差异，不是质量信号。

**修复**：在 GPU 上把全部 **3936 个候选**都跑一遍 Qwen3-VL rubric（两路分片并行，约 5.5h），注入后重训。结果：

| 特征组 | 修复前 test AUC | 修复后 test AUC |
|---|---:|---:|
| pixel+clip | 0.787 | 0.787 |
| **+vlm** | **0.799** | **0.787** |
| +vs | 0.804 | **0.811** |

`+vlm` 增益**完全消失**，`+vs` 的增益反而更实。

**教训：任何「某个特征只在部分样本上存在」的情况，都必须先补齐再比较消融，否则结论一定是假的。**

### 4.3 【浪费】VLM 的 dev10 完美指标是过拟合

**现象**：dev10（n=10）上 Qwen3-VL 的 semantic_mismatch 检测 P/R/F1 = **1.0 / 1.0 / 1.0**，看起来可以当硬门禁。

**全量 246 条后**：与人工 `text_to_video_alignment` 的 Spearman ρ 只有 **0.243**；VLM 判 semantic_mismatch 但人工 align≥3 的有 12 条，反向漏判 8 条。

**修复**：T3.2 降级为**弱特征**，不参与 accept/reject 硬门禁；语义判断交给 agent 标注。

**教训：n=10 的完美指标没有任何统计意义，至少要到 n≥100 才能定阈值。**

### 4.4 【反直觉】sharpness 与人工画质**负相关**

**现象**：T4.1 sharpness（Laplacian 方差）与人工 `visual_quality` 的 ρ = **−0.381**（全量 246 条），旧 60 条子集是 −0.466。

**原因**：**噪声和压缩伪影会抬高 Laplacian 方差**。一张满是噪点的糊图，锐度指标比干净的原片还高。

**修复**：sharpness 只能当特征，不能当质量分，更不能当 flag 依据。

**教训：「越清晰越好」这种直觉在噪声场景下是反的，任何指标都要先验证方向。**

### 4.5 【反直觉】`artifact_level` 严重饱和于 5

**现象**：evidence-first 模式下，52/59 条 evidence 明确写「无伪影」，但 score 仍给 5；与 agent 标注的 ρ = **−0.210**（负相关！）。

**修复**：停止由 `artifact_level` 推导 `low_quality` 标签（原本 100% 自相矛盾）。

**教训：LLM 打分存在「锚点塌缩」，1–5 量表实际只用到了 4–5 两档，必须用分布检查发现。**

### 4.6 【工程】12GB 显存不够同时跑两个大模型

**现象**：两路 VLM 打分并行占 7227MiB，剩 4687MiB，此时跑 `patch_p1_gaps.py --only videoscore` 全部失败：

```
ValueError: Some modules are dispatched on the CPU or the disk.
Make sure you have enough GPU RAM to fit the quantized model.
```

**修复**：按 PID 精确 kill 掉一个分片（`pkill -f` 无效，因为会匹配到包装进程），显存回到 8290MiB 空闲后再补跑。

**教训：12GB 卡的并发预算是「一个大模型 + 一个小的」，不能想当然。**

### 4.7 【口径缺陷】无 prompt 样本让静止视频拿了满分

**现象**：2 条 hotshot 样本源数据 `prompt` 是空字符串（`fetch_videofeedback_subset.py` 里 `r.get("text prompt","")` 取不到）。VLM judge 原本直接 `raise ValueError`。

**修复**：加 `allow_no_prompt`，空 prompt 时只评 `subject_consistency` / `temporal_quality` / `artifact_level` 三维，去掉 `prompt_alignment` 与 `semantic_mismatch`。

**遗留缺陷（已在报告中披露）**：这两条其实是**静止视频**（rationale 明确写「画面完全一致，无任何帧间变化」），但因为没 prompt，模型不知道本该有动作，`temporal_quality` 仍给了 **5**。仅 2/246，但属于口径缺陷。

### 4.8 【工程】自动合并脚本的启动竞态

**现象**：远程自动合并脚本用 `pgrep -f score_variants_vlm` 判断进程是否结束。启动瞬间 python 还没进进程表，脚本立刻判定「已结束」，用**旧断点**合并了一个 `n=2500` 的不完整文件。

**修复**：改为按「两片并集 == 3936」判定，不再依赖进程表。

**教训：轮询式等待要用「结果是否就绪」判断，不要用「进程是否存活」判断。**

### 4.9 【工程】其他零碎坑

| 坑 | 表现 | 修复 |
|---|---|---|
| `from __future__ import annotations` | FastAPI `/v1/score` 恒 422——局部 Pydantic 模型注解退化成字符串，请求体被当 query 参数 | 去掉该 import 或改用模块级模型，并补回归测试 |
| `points.jsonl` 首行是 `_note` 头 | 逐行 `json.loads` 后 `KeyError: 'variant'` | 先读首行判断 keys，用 `.get()` |
| 远程缺 sklearn | `train_vlm_lora.py` 报 `ModuleNotFoundError: No module named 'sklearn'` | 自写秩和法 AUC（不依赖 sklearn） |
| scp 方向搞反 | 下载报 `stat local ...: No such file` | 改用 `base64` 传输后本地解码 |
| tesseract 在无文字画面吐噪声 | 空白画面识别出 `- Ws CS -`，`text_missing` 永不触发 | 用 `tsv` 输出取词级 conf，均值 <55 判为未检出 |
| 期望文字抽取过宽 | Sora 演示稿自述 `"Working with Sora is the first time..."` 被当成要渲染的文字 | 改为「线索词紧邻引导」（`the words “...”`）+ `letters: xxx` 标签式 |
| Gradio 截图工具失败 | browser_use 报 `Screenshot is currently unavailable` | 改用 Chrome headless CLI |
| 重复脚本 | 新建的 `teacher_crosscheck.py` 与已有 `cross_validate_teacher.py` 功能重复 | 删除新建的，用已有的 |

---

## 5. 对比实验结果说明了什么

### 5.1 P1：手工指标的方向验证（n=246）

| 指标 | vs 人工维度 | Spearman ρ | 说明 |
|---|---|---:|---|
| T1.2 flow_warp_error | temporal_consistency | **−0.551** | 方向正确且最强 |
| T1.3 temporal_jitter | temporal_consistency | **−0.528** | 正确 |
| T1.4 flicker | temporal_consistency | −0.490 | 正确 |
| T1.1 frame_ssim | temporal_consistency | +0.481 | 正确 |
| T2.1 frame_frame_similarity | temporal_consistency | **+0.544** | 比 SSIM 更强 |
| T4.1 sharpness | visual_quality | **−0.381** | **方向反了**（噪声抬高锐度） |
| T3.2 vlm prompt_alignment | text_to_video_alignment | +0.243 | 弱，只作特征 |
| VideoScore mean | human_score_sum | **+0.785** | 最强单信号 |

**意义**：时序类指标的物理定义是对的（4 个指标方向全部正确且 p<0.001）；但**画质类指标会反直觉**，必须逐个人工验证方向。VideoScore 这类「学习式回归器」确实显著强于任何单手工指标（0.785 vs 0.551），但它不可解释、变体侧跑不动（只有原片有）。

### 5.2 P2：teacher 口径的可靠性（两组独立验证）

| 验证 | 指标 | 结果 | 说明 |
|---|---|---:|---|
| agent vs Qwen3-VL（第三方） | usable 一致率 / κ | 0.756 / **0.218** | 方向一致但尺度不同 |
| 同上 | prompt_alignment ρ | **0.461** | 语义对齐这类判断可复现 |
| 同上 | artifact_level ρ | **−0.210** | Qwen 该项饱和于 5，agent 会按实际给 2–4 |
| 合成阶梯标签 vs 人工抽检 | 一致率 / κ | 0.656 / **−0.039** | **完全无排序力，已废弃** |

**意义**：两件事被证明——① **agent 标注是可用 teacher**（κ 0.218 偏低但源于严格/宽松口径差异，不是随机错误）；② **合成阶梯标签不可用**（κ 接近 0 且无单调性）。这直接决定了 P3 的主标签口径。

### 5.3 P3：特征融合 vs 单信号 vs 标签口径

**特征消融**（test / test_unseen）：

| 特征组 | #feat | test AUC | test pairwise | unseen AUC | unseen pairwise |
|---|---:|---:|---:|---:|---:|
| pixel | 37 | 0.752 | 0.773 | 0.720 | 0.758 |
| pixel+clip | 50 | 0.787 | 0.823 | 0.780 | 0.812 |
| pixel+clip+vlm | 56 | 0.787 | 0.824 | 0.780 | 0.817 |
| **pixel+clip+vlm+vs** | 62 | **0.811** | **0.853** | **0.805** | **0.845** |
| logreg（全特征） | 62 | 0.738 | — | 0.798 | — |

**标签口径对照**（同数据、同特征，只换标签）：

| 口径 | test AUC | test pairwise | unseen AUC | unseen pairwise |
|---|---:|---:|---:|---:|
| **vlm（agent 标注）** | 0.811 | **0.853** | 0.805 | **0.845** |
| human（总分>10） | 0.781 | **0.576** | 0.801 | **0.575** |

**意义（三点）**：

1. **融合有效**：62 维 GBDT 的 0.811 高于任何单信号（VideoScore 0.785、flow_err 0.551），且 GBDT 明显强于 logreg（0.811 vs 0.738）说明特征间存在非线性交互——「多指标要组合着看」这件事被量化证实。
2. **标签口径是瓶颈，不是特征**：两套标签的 pointwise AUC 接近（0.78–0.81），但 **pairwise 差 0.28**（0.853 vs 0.576）。原因很实在：人工总分口径下同一 clip 的 16 个候选几乎同档（都 >10 或都 ≤10），排序信号被抹平。**这反证了「必须自己造 VLM teacher」的必要性**。
3. **跨生成器泛化没崩**：test_unseen（4 个训练时没见过的生成器）AUC 0.805，与 test 的 0.811 几乎持平，说明模型学的是「画质/时序」的通用特征，不是记住了某个生成器的风格。

### 5.4 P4：Best-of-N 的决策价值与 reward hacking

| N | random | clip_i | **reward** | reward_pixel | oracle |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.774 | 1.774 | 1.774 | 1.774 | 1.774 |
| 2 | 1.783 | 1.843 | **2.173** | 2.110 | 2.264 |
| 4 | 1.776 | 1.769 | **2.563** | 2.358 | 2.756 |
| 8 | 1.772 | 1.724 | **2.948** | 2.501 | 3.183 |
| 16 | 1.789 | 1.768 | **3.240** | 2.561 | 3.683 |

- **边际增益单调递减**：1→2 +0.399、2→4 +0.195、4→8 +0.096、8→16 +0.036 → **compute-optimal N≈4**；
- **N=16 时 reward 拿到 oracle 的 88%**（3.240 / 3.683），usable 率 0.764 vs oracle 0.772；
- **reward hacking 被复现**：只用 pixel 特征的弱 reward，top-1 质量 2.561 但 top-15 掉到 1.831（usable 0.675 → 0.272）——它把 frozen / low_res 这类「静态、低运动、高 SSIM」的坏片排前面，正是 T1.1 / T1.2 / T4.1 / T4.2 被钻空子；
- **全特征 reward 不过优化**：top-1 就是峰值 3.240，k 增大单调下降到 1.779。

**意义**：给出了可落地的**算力决策规则**——N=4 是甜点（4× 算力换 +0.79 质量），N=16 只在需要 76% usable 率时值得。同时**证明「只有像素指标是不够的」**：弱 reward 越努力重试越糟，必须有语义特征兜底。

### 5.5 P4 补充：VLM-as-reward 的硬负结果

在**全部 3936 个候选**上跑 Qwen3-VL rubric，直接拿综合分当 reward：

| 分数 | ρ vs 真实质量 |
|---|---:|
| Qwen3-VL rubric 综合分 | **0.183** |
| P3 GBDT reward | **0.626** |
| VLM vs GBDT | 0.200 |

| N | random | **vlm** | reward | oracle |
|---:|---:|---:|---:|---:|
| 2 | 1.774 | 1.809 | 2.170 | 2.257 |
| 8 | 1.779 | 1.703 | 2.939 | 3.183 |
| 16 | 1.793 | **1.650** | 3.240 | 3.683 |

> 表里的 `random` 列与 §0.2 的「全池 3936 条均值 1.779」差在抽样噪声（±0.065 量级）；`vlm` 列含破平随机性（见下文）。引用时以「结论方向」为准，不要拿小数位互相对齐。

**候选越多，VLM 越稳定地挑错**。根因：VLM 对**像素级降质几乎无感**——`noise_40` 的 VLM 均分 3.414 甚至**高于原片 3.394**，而它的真实质量只有 1.0。

**这三个数字各自怎么来的**（避免误读）：

- **ρ = 0.183**：Spearman 秩相关，x = `rubric_composite`（Qwen3-VL 逐候选打分，§0.1），y = `teacher_quality`，n = **3936 个候选**（246 clip × 16）。p ≈ 5e-31，但 ρ 的**数值**就说明问题：几乎没有单调关系。
- **「真实质量」= `teacher_quality`，不是人工金标**：原片是 `round(agent rubric 综合分)`，变体是 `max(1, 原片 − penalty)` 的**构造标签**（§0.4）。所以这个实验测的是「rubric 综合分能否复原这份构造标签」，不是「VLM 能否判断画质」。
- **1.650 / 1.793**：Best-of-N 模拟。每个 clip 16 候选抽 N=16 个（即全池），`vlm` 策略取 `rubric_composite` 最大者、`random` 策略随机取 1 个，各自统计选中候选的 `teacher_quality` 均值，在 246 个 clip 上平均。
- **1.650 是「随机破平」的一次实现，不是精确值**：`rubric_composite` 只有 17 个可能取值（1–5 按 0.25 步进），**246 个池里有 144 个的最高分是并列的**（18 个池甚至有 15 个候选同分）。`max()` 遇到并列取第一个，等于随机破平。复核：
  - 并列取平均的期望值 = **1.6306**（vs 全池均值 1.7790，配对差 −0.148，t = −3.52，显著）；
  - 随机破平 200 次的 5%–95% 区间 = **[1.573, 1.695]**，报告里的 1.6504 落在区间内；
  - 只看「最高分唯一」的 102 个池：argmax 均值 1.529 vs 全池 1.713。
  所以「VLM 选出来的比随机差」这个结论**稳健**，但具体到小数位应理解为「约 1.63 ± 0.06」，不要引用 1.650 当作精确测量。

**一个必须披露的细节**：ρ=0.183 几乎全靠 `wrong_prompt` 一个变体撑着。去掉它后 ρ = **0.132**（n=3690）；只看 15 个变体是 0.183；只看原片是 0.342（n=246）。各变体的 VLM 均分几乎不动（3.31–3.41），只有 `wrong_prompt` 掉到 **2.538**——因为那是 prompt 语义不匹配，属于 VLM 能看出来的层面。像素级降质（糊/噪/卡帧/跳帧）在 rubric 分上完全看不出来。

| 变体 | VLM 综合分均值 | `teacher_quality` 均值 |
|---|---:|---:|
| `original` | 3.394 | 3.683 |
| `noise_40` | **3.414** | 1.000 |
| `noise_30` | 3.384 | 1.000 |
| `shuffle_adj` | 3.361 | 1.110 |
| `low_res_015` | 3.349 | 1.110 |
| `wrong_prompt` | **2.538** | 1.000 |

**意义**：这是一个「反向证明」——**说明为什么必须做两件事**：① teacher 用 agent 逐帧审阅（会看伪影，不只判语义）；② reward 用多源特征融合（像素域对降质敏感，VLM 补语义）。单靠 VLM 打分做 BoN 会在「糊/噪/卡帧」这些**主流失败模式上完全失效**。

### 5.6 P1-4：T5.1 OCR 的实测

全量 246 条里只有 **2 条**的 prompt 能抽出「要渲染的文字」：

| clip_id | 期望文字 | CER | 判定 |
|---|---|---:|---|
| `vf_test_0006570` | covers shrift: comic sans | 1.0000 | `text_error`（画面无任何文字） |
| `vf_test_2000380` | In this temple, as in the hearts... | 0.9597 | `text_error`（碑文未渲染） |

第二条特意导帧确认：林肯坐像画面里**确实没有任何碑文**，prompt 要求的刻字没生成出来。

**意义**：T5.1 抓到了真实的文字渲染失败，但因为数据集中含文字的样本太少（2/246 < 1%），这一维在本数据集上**没有统计价值**，只能证明管线可用。

---

## 6. Track B：小 VLM QLoRA（已完成 v1 基线 + v2 加强版）

> v1（1200 对/1 epoch）是可行性验证；v2（7954 对 × 2 epoch）是正式结果。**两版评估范围不同，读数字前先看 §6.2 的警示。**

### 6.1 基线（v1：1200 对 × 1 epoch）

| 项 | 值 |
|---|---|
| 配置 | Qwen3-VL-4B 4-bit nf4 + LoRA r=8（q/k/v/o_proj）+ gradient checkpointing |
| 训练量 | 1200 对 × 1 epoch，梯度累积 4，lr=1e-4，8 帧/候选 |
| 耗时 / 显存 | 2252s（38min）/ 6.0GB |
| test AUC | **0.596**（n=38 原片） |
| test_unseen AUC | **0.610**（n=56 原片） |

**解读**：显著弱于 Track A（0.811），但**高于随机**——说明「12GB 卡上 4-bit QLoRA 直接学偏好」这条路跑得通，只是 1200 对 / 1 epoch 的训练量远不足。

### 6.2 加强版（7954 对 × 2 epoch）—— 已完成

| 项 | 值 |
|---|---|
| 配置 | LoRA r=16，其余同上；新增断点续训 / 每 300 步快照 / LRU 帧缓存 |
| 训练量 | 7954 对（全部 train 偏好对）× 2 epoch，梯度累积 8，lr=0.0001 |
| 评估范围 | test + test_unseen 共 **1504 条候选**（含变体） |
| 进度 | **已完成** |
| 耗时 / 显存 | 训练 8.7h（31171s）+ 全候选评估 864s；峰值显存 6.0GB |

| 指标 | v1（1200 对/1ep，仅原片） | v2（加强版，全部候选） | 变化 |
|---|---:|---:|---:|
| test AUC | 0.596 | 0.787 | +0.191 |
| test pairwise | — | 0.814 | — |
| test_unseen AUC | 0.610 | 0.824 | +0.214 |
| test_unseen pairwise | — | 0.794 | — |
| auc_original_only（test） | 0.596 | 0.529 | −0.067 |

**⚠️ 上表的 +0.191 / +0.214 不能当「提升」读**：v1 的 0.596 是在 **94 条原片**上算的，v2 的 0.787 是在 **608 条候选（含 570 个变体）**上算的。样本和难度都不同。真正可比的是同一子集上的对照（见下）。

#### 6.2.1 同口径对照：v2 vs GBDT（都在 test 608 / unseen 896 全候选上）

| 指标 | Track B v2（QLoRA） | Track A（GBDT） | 差 |
|---|---:|---:|---:|
| test AUC（全候选） | 0.787 | **0.811** | −0.024 |
| test pairwise | 0.814 | **0.853** | −0.039 |
| test_unseen AUC（全候选） | **0.824** | 0.805 | **+0.019** |
| test_unseen pairwise | 0.794 | **0.845** | −0.051 |
| test `auc_original_only`（n=38） | 0.529 | 0.446 | +0.083 |
| unseen `auc_original_only`（n=56） | **0.736** | 0.572 | **+0.164** |

**两个反直觉但重要的结果**：

1. **v2 在未见生成器上反而超过 GBDT**（0.824 vs 0.805）。合理解释：QLoRA 端到端读帧，不依赖 CLIP/VideoScore 这类在特定生成器分布上拟合过的特征，跨分布时更稳。
2. **v2 的 0.787 里有很大一部分来自「原片 vs 变体」这种粗区分**。拆开看：test 上原片均分 **4.336**、变体均分 **2.953**（差 1.38 分），所以「分高的是原片」这条捷径就能拿到大部分 AUC；而**原片内部只有 0.529（≈随机）**。unseen 上原片内部 0.736 好得多，说明见过的那 7 个生成器内部，模型确实排不动 38 条原片的好坏（n=38 也小，参考价值有限）。

#### 6.2.2 要回答的三个问题

**1. 训练量提到 13× 后，AUC 能到多少？能否接近 GBDT 的 0.811？**

能接近，但没有超过。同口径下 test 0.787 vs GBDT 0.811（差 0.024），**在 unseen 上还反超**（0.824 vs 0.805）。从 v1 的「远低于随机噪声带」到 v2 的「与 GBDT 同档」，说明训练量确实是 v1 的主要瓶颈——1200 对/1 epoch 严重欠拟合，7954 对/2 epoch 才把这个方法的真实水平显出来。

**2. 全候选评估（含变体）后，pairwise 一致率与 GBDT 的 0.853 差多少？**

test 差 **0.039**（0.814 vs 0.853），unseen 差 **0.051**（0.794 vs 0.845）。GBDT 在排序上仍稳定占优，但差距已经从「不可用」缩小到「可用但不最优」。

**3. 如果仍显著低于 GBDT，说明什么？**

**结论比预想的更微妙，不能说「端到端不划算」**：

- Track B 在**排序**（pairwise）和**同分布 AUC** 上确实输给 GBDT，说明「62 维手工/模型特征 + 树模型」在数据量万级时仍是性价比最高的选择；
- 但 Track B 在**跨生成器 AUC** 上反超，且**原片内部排序**明显更强（unseen 0.736 vs 0.572）——这正是 GBDT 的短板（`auc_original_only` 只有 0.446/0.572，接近随机）。原因是 GBDT 的 VideoScore/CLIP 特征本身带生成器分布偏置，换模型就失准；QLoRA 直接看帧，没有这层偏置；
- 所以正确的结论不是「二选一」，而是**两者互补**：GBDT 适合做**同分布下的高精度排序**（Best-of-N 主策略），QLoRA 适合做**跨生成器/新模型的兜底判别器**，或作为 GBDT 的额外特征源；
- 代价也要记：Track B 训练 8.7h（GBDT 秒级），且推理需 GPU + 6GB 显存，无法像 GBDT 那样常驻服务。**只有在「换生成器/换数据域」这个场景下，它多花的算力才划算。**

### 6.3 GPU 利用率观测（顺带记录）

实测 60 秒采样：利用率**中位数 95%**、均值 77.8%、p10 为 0%、功耗均值 305W / 峰值 346W（卡上限约 350W）。

**瓶颈不是算力，是 CPU 抽帧**：实测冷缓存抽帧 0.199s/候选，一对需 2 个候选 = 0.4s，占总耗时 1.96s 的 **20%**。GPU 在这 0.4s 里空转（这就是 p10=0% 的来源）。

优化方向（下次迭代）：
1. **抽帧后台预取**（ThreadPoolExecutor）——可消除约 10% 空转，预计提速 20%；
2. 加大 LRU 缓存（当前 400，内存还有 27GB 空闲）；
3. 关闭 gradient checkpointing（显存有 6GB 余量，可提速 20–25%，但有 OOM 风险）；
4. batch 化前向（改动最大，收益也最大）。

---

## 7. 项目意义总结

### 7.1 技术结论

| 结论 | 证据 |
|---|---|
| 多源特征融合 > 任何单信号 | GBDT 0.811 vs VideoScore 0.785 vs flow_err 0.551 |
| **VLM 打分不能直接当 reward** | ρ=0.183，N=16 质量 1.650 < random 1.793 |
| **纯像素指标会被 reward hacking** | 弱 reward top-1 2.561 → top-15 1.831 |
| 标签口径是 reward 的上限 | 同特征换标签，pairwise 0.853 → 0.576 |
| 合成阶梯标签不可用 | κ=−0.039，且无单调性 |
| 小样本完美指标是幻觉 | dev10 P/R/F1=1.0 → 全量 ρ=0.243 |
| 手工指标方向必须逐个验证 | sharpness 与画质 ρ=−0.381（反向） |
| 12GB 卡能跑通全链路 | VLM 4-bit + VideoScore 4-bit + QLoRA 均在 12GB 内完成 |
| **端到端与特征融合各有主场** | 同分布 GBDT 0.811 > QLoRA 0.787；跨生成器 QLoRA 0.824 > GBDT 0.805 |
| **评估范围换了，数字不可比** | Track B v1 只评 94 条原片（0.596），v2 评 1504 条全候选（0.787） |
| **在线 RL 的 reward 会指错方向** | GRPO 人眼 6/8 改善，但 aesthetic 反降 0.0152（把伪影高频当锐利） |
| **静默失败比崩溃更危险** | fp16 VAE 全 NaN、PEFT adapter 被忽略，两者都「看起来跑通了」 |

### 7.2 工程价值

1. **可复现的流水线**：一条命令跑 246 条（4845s），支持断点续跑；
2. **可解释**：每个分数都能追溯到具体维度 + 证据，出问题能定位到「是闪烁还是糊」；
3. **可决策**：compute-optimal N≈4、N=16 拿 oracle 88%、弱 reward 会过优化——这些是能直接指导算力分配的数字；
4. **零 API 成本**：全本地开源模型，长期跑批量任务没有边际成本。

### 7.3 方法论教训（跨项目通用）

1. **标签质量 > 模型复杂度**：合成标签省下的标注成本，会在后面以「全部重训」的形式加倍还回来；
2. **消融实验前必须检查特征覆盖是否一致**，否则「缺失即信号」会让结论完全反向；
3. **n<100 的指标不要写进结论**；
4. **反直觉的指标要先做人工方向验证**（sharpness、artifact_level 都是负相关）；
5. **负结果同样有价值**：VLM-as-reward 的失败，恰恰是「必须做特征融合」的最强论据；
6. **「delta 恰为 0」和「每步都跳过」是链路故障信号，不是实验结论**：真正的模型更新不可能在所有样本上产生完全相同的输出。这类静默失败必须写成代码断言，不能靠人眼看日志。

---

## 8. P6 延伸：mini GRPO（在线强化学习）

> 这是本项目**唯一的强化学习实验**。前文 P1–P4 都在「评估侧」（训练打分器），
> P6 才第一次把 reward 用在「生成侧」（更新生成模型参数）。

### 8.1 为什么之前没做、现在为什么要做

P1–P4 做完后，两个前置条件才具备：

1. **有了可靠的 reward**（GBDT test AUC 0.811）；
2. **知道了 reward 会怎么坏**（P4 的 reward hacking：弱 reward top-1 2.561 → top-15 1.831）。

但 Best-of-N 只是**筛选**——生成 16 个挑 1 个，生成器本身没变。真正的闭环是让 reward 反过来改生成器，也就是 RL。项目规划里 P6-3 一直标为「补 RLHF 理论环节」，现在补上。

### 8.2 方案：简化版 GRPO

选 GRPO 而不是 PPO/DPO 的原因：

| 算法 | 是否适合本项目 |
|---|---|
| PPO | 需要 critic（价值网络），12GB 显存放不下「策略 + critic + reward」三件套 |
| DPO | **离线**算法，只能学已有偏好对，不能探索新样本 |
| **GRPO** | **无需 critic**——同一 prompt 采样一组 G 张，组内标准化当优势；显存只需策略模型 |

实现（[scripts/train_image_grpo.py](scripts/train_image_grpo.py)）：

1. 同一 prompt 采样 G=4 张图；
2. 各自算 reward $r_i$，组内标准化得优势 $A_i = (r_i - \bar r)/(\sigma + \epsilon)$；
3. PPO 裁剪目标 $\min(\rho A, \text{clip}(\rho, 1-\epsilon, 1+\epsilon) A)$，$\rho = \exp(\log\pi_\theta - \log\pi_{old})$；
4. KL 正则 $\beta \cdot \text{KL}(\pi_\theta \| \pi_{ref})$ 抑制跑偏；
5. **只训 UNet 的 LoRA（r=4）**，text encoder / VAE 冻结。

### 8.3 一个必须披露的口径简化

**在线 GRPO 用的 reward 不是 P3 的 GBDT**。原因是 GBDT 需要 62 维 P1 特征（含 CLIP embedding、VLM rubric、VideoScore），而在线采样每一步生成的新图**没有 P1 报告**，现算一遍的成本远超训练本身。

因此在线 reward 用两个可即时计算的替代：

- `clipscore`：CLIP 图文相似度（语义对齐）；
- `aesthetic`：轻量画质启发式（Laplacian 清晰度 + 曝光合理度 − 噪声估计）；
- `combined`（默认）：两者各 0.5 加权。

**后果**：本实验只能回答「轻量可微 reward 能否驱动生成器」，**不能**直接等同于「P3 reward 的 RL 效果」。这是工程妥协，不是设计缺陷——在 12GB 单卡 + 无 reward server 的条件下，这是唯一可行的路径。

### 8.4 状态与实跑结果

| 项 | 状态 |
|---|---|
| 代码 | ✅ 已完成（[train_image_grpo.py](scripts/train_image_grpo.py)） |
| 纯逻辑单测 | ✅ 25 例通过（`group_advantages` / `kl_penalty` / `ppo_clip_loss` / `aesthetic_reward` / `_as_tensor`） |
| prompt 池 | ✅ 16 条（从 246 条原片 prompt 抽样，`data/processed/grpo_prompts.jsonl`） |
| GPU 实跑 | ✅ 已完成（200 步 / 2593s / 43 分钟 / 显存 8.6GB） |
| 前后对比 eval | ✅ 已完成（8 prompt × 2 seed × 2 版本，32 张图 + 8 张 contact sheet） |

**实跑参数**：SDXL base + LoRA r=4、512×512、8 步去噪、G=4、200 步。

#### 8.4.1 训练曲线

| 指标 | 值 |
|---|---|
| reward 前半程均值（step 1–100） | **0.6200** |
| reward 后半程均值（step 101–200） | **0.6370**（+0.017） |
| reward 最高单步 | 0.8408 |
| KL 均值（对参考策略 `kl_ref`） | **−0.0300** |
| 裁剪比例均值 | **0.000**（200 步一次都没触发 PPO 裁剪） |

逐 20 步窗口均值：0.605 → 0.610 → 0.628 → 0.629 → 0.629 → 0.637 → 0.648 → 0.632 → 0.641 → 0.628。**线性趋势斜率 +0.00016/步，相关系数 r=+0.150**——方向是对的，但幅度小、噪声大，谈不上「稳定单调上升」。

#### 8.4.2 前后对比（同 prompt 同 seed，唯一变量是 LoRA 权重）

| 指标 | base SDXL | GRPO 后 | Δ |
|---|---:|---:|---:|
| aesthetic（训练用同一套启发式） | 0.9351 | 0.9199 | **−0.0152** |
| clipscore | 0.2518 | 0.2696 | **+0.0177** |
| 逐 prompt 提升数 | — | — | **2 / 8** |

**关键算术核对**：训练 reward = `0.5·aesthetic + 0.5·clip_norm`（clip 归一到 (c−0.15)/0.35）。代入 eval 差值：`0.5×(−0.0152) + 0.5×(0.0177/0.35) = +0.0177`，与训练侧 reward 涨幅 **+0.017 完全吻合**。也就是说：**训练 reward 的全部涨幅都来自 clipscore，aesthetic 实际是下降的**。

#### 8.4.3 人眼复核（8 张 contact sheet 逐张看过，`results/reports/p6_grpo_eval/prompt0*.png`）

| # | prompt | 人眼判断 |
|---|---|---|
| 00 | 巫师采蘑菇 | 构图更清晰、线条更干净，但「巫师采蘑菇」这个动作两者都没生成出来。**略好** |
| 01 | 乌克兰士兵 | base 中排是严重横向拖影重影；after 出现持枪士兵清晰剪影 + 栅栏。**明显更好** |
| 02 | 警察跳舞 | base 是窗格色块 + 底部模糊人形；after 是一排可辨识的跳舞警察。**明显更好** |
| 03 | 金色骷髅说唱 | base 人脸扭曲重复；after 骷髅形象统一清晰。**更好** |
| 04 | 床前明月光 | base 下排几乎只剩彩色拉丝方块；after 是完整室内场景（沙发/桌/窗帘）。**显著更好** |
| 05 | 动漫星空 | base 是破碎色块拼贴；after 是有序的动漫角色脸网格。**更好** |
| 06 | 街道旱冰鞋 | base 强横向条纹伪影、鞋几乎看不清；after 上排出现清晰裙摆 + 黑白格轮滑鞋。**明显更好** |
| 07 | 孕妇打电话 | base 是正常人物插画；after 姿势更混乱、还出现蓝色皮肤。**变差** |

**人眼小结：6/8 明确改善（伪影大幅减少、主体可辨识度提升），1 条略好，1 条变差。**

#### 8.4.4 要回答的三个问题

**1. reward 能否被稳定优化上去？**

**能上升，但很弱**：+0.017（0.620 → 0.637），斜率 +0.00016/步、r=0.150，窗口均值有轻微上台阶但被噪声淹没。不足以称为「稳定单调上升」。

**2. KL 是否被压住？**

**压住了，甚至过分保守**：`kl_ref` 均值 −0.0300（负值），全程最大值仅 0.0003，**200 步一次都没触发 PPO 裁剪**（clip_frac 全 0）。这说明策略更新幅度极小——reward 涨得少，很大程度上是 **lr=1e-4 + kl_coef=0.05 太保守**，而不是 reward 没有信号。

**3. 最关键：reward 上升的同时，人眼看图质量是否也上升？**

**人眼说「上升」，训练用的 aesthetic 指标说「下降」——这是一个此前没预料到的失效形态。**

- 人眼：6/8 明显改善，主要是**伪影大幅减少**（横向拉丝、重影、色块破碎），这是 GRPO 的真实收益；
- 但 `aesthetic` 却降了 0.0152。原因是它的 `sharpness` 项用 **Laplacian 方差**，而 base 图那些**横向条纹/拉丝伪影本身就是高频信号**，被误判为「锐利」；图变干净后高频能量下降，sharpness 反而掉分。这与 §4.4「sharpness 会被噪声抬高」是同一个坑，只是这次发生在**在线**场景；
- 所以这不是「模型学会生成烂图骗 reward」的经典 reward hacking，而是**reward 指标本身分不清「伪影」和「锐利」**。真正的驱动信号其实是 clipscore（语义对齐），这也解释了为什么改善集中在「画面内容更像 prompt 描述」。

**结论（与 P4 的闭环）**：P4 证明了**弱 reward 会被过优化**（离线，pixel-only top-1 2.56 → top-15 1.83）；P6 证明了**即使有真人验证，reward 也可能指错方向**——不是模型作弊，而是指标本身有系统性偏差。因此「在线 RL 只要 reward 涨就行」是错的，**必须每次都配人眼复核**，这正是本实验最有价值的产出。

### 8.5 实跑踩的两个坑（都是「静默失败」，最危险的一类）

这两个 bug 的共同点是：**不报错、不崩溃，只是结果看起来「跑通了」而实际什么都没发生**。如果没有逐条核对，会直接把空转结果当成「GRPO 无效」的结论写进报告。

**坑 1：SDXL fp16 VAE 解码输出全 NaN → 训练静默空转**

第一次实跑时，日志每步都是 `组内 reward 全等，跳过`，72 步全部跳过。诊断链条：

```
fp16 VAE decode → 输出全 NaN
→ PIL 图全黑（pixel_mean=0.000）
→ 4 张采样图逐像素相同（md5 完全一致）
→ aesthetic 恒 0.15、clipscore 恒 0.218 → reward 全等
→ group_advantages 全 0 → 每步被 continue 跳过 → 训练完全没发生
```

修复：`pipe.upcast_vae()` 后再 decode。实测 fp32 解码后图片 mean 130–138、md5 各不相同。**代价**：VAE 占 fp32 显存，总占用从 6.2GB 升到 8.6GB。

**坑 2：PEFT 格式 adapter 被 diffusers 静默忽略 → 前后对比恒为 0**

修复坑 1 后，eval 结果里 `base_aesthetic_mean == after_aesthetic_mean`，8 条 prompt 的 delta **全部精确等于 0.0**。诊断发现：

```
训练侧用 peft.get_peft_model 保存 → key 前缀是 `base_model.model.<unet 路径>.lora_*`
diffusers 的 pipe.load_lora_weights 只认 diffusers 格式（`unet.` 前缀）
→ 只打印一行 "No LoRA keys associated to UNet2DConditionModel found" 警告
→ 权重完全没变（to_k.weight 变化量 = 0.0）
→ base 与 after 用同一份权重出图，delta 恒为 0
```

修复：改用与训练一致的 `PeftModel.from_pretrained(...).merge_and_unload()`，并**加断言校验权重确实变了**（实测变化量 44.73）。

**为什么 delta 恰好等于 0.0 是最强的报警信号**：真实训练后的模型在 32 张图上不可能产生逐像素完全相同的输出。看到「所有 delta 都是 0.0000」时，第一反应应该是怀疑链路断裂，而不是「训练没效果」。现已把这两个检查固化为代码断言（decode 出 NaN 立即 raise；连续 20 步 reward 全等立即 raise；adapter 加载后权重无变化立即 raise）。

---

## 9. 实验设置、数据格式与划分

> 本节回答复现时最常问的三件事：**每个实验怎么设的**（§9.3）、**喂进去的数据长什么样**（§9.2）、**train/val/test 怎么切**（§9.1）。
> 所有超参取自代码默认值与实际启动命令；所有数字取自 `data/processed/*.jsonl` 与 `results/reports/*.json` 实况。

### 9.1 训练 / 验证 / 测试划分

**划分单位是 prompt，不是候选**（[`splits.json`](../data/processed/splits.json)，`by=prompt`，`seed=42`）：1 个 clip = 1 个 prompt，同一 clip 的 16 个候选（1 原片 + 15 变体）共享父 clip 的 prompt，因此**必然同 split**——这是杜绝 prompt 泄漏的硬约束（`wrong_prompt` 变体的错配 prompt 也只在同 split 内取，脚本已校验跨 split 泄漏 = 0）。

246 个 clip 先按「生成器是否见过」切成两堆，再对见过的做随机切分：

| 堆 | 生成器 | clip 数 | 切法 |
|---|---|---:|---|
| 见过 | pika / t2vz / vc2 / ms / lavie_base / lvdm / sora | 190 | 按 prompt 随机 **60 / 20 / 20** → train 114 / val 38 / test 38 |
| 没见过 | fastsvd / hotshot / zs_576w / anidiff | 56 | **全部**进 test_unseen（不参与任何训练/调参） |

| split | clip 数 | 占 clip | 原片 | 变体 | 候选数 | 占候选 | pairwise 数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 114 | 46.3% | 114 | 1710 | 1824 | 46.3% | 7954 |
| val | 38 | 15.4% | 38 | 570 | 608 | 15.4% | 2754 |
| test | 38 | 15.4% | 38 | 570 | 608 | 15.4% | 2750 |
| test_unseen | 56 | 22.8% | 56 | 840 | 896 | 22.8% | 4164 |
| **合计** | **246** | 100% | **246** | **3690** | **3936** | 100% | **17622** |

**为什么是 60/20/20 + 独立 unseen**：val 只用来**拟合校准器（Platt/isotonic）和阈值**，不参与拟合模型；test 报同分布指标；test_unseen 报跨生成器泛化。三者职责不重叠，避免「用 test 调阈值」的隐性泄漏。

**三处容易读错的地方**：
1. **候选数严格 = clip × 16**，但 **pairwise 数不是** `C(16,2)=120`/clip。实况是 **17622 = 3690 original_vs_variant（246×15，每个原片与每个变体都成对）+ 13932 variant_variant**，平均 71.6 对/clip。变体-变体只在 `teacher_quality` **不同**时才成对（[`build_dataset.py#L287`](../videoqc/data/build_dataset.py#L287)），而 penalty 阶梯（§0.4）会让大量变体同分，同分对直接丢弃。
2. **有 45 对 `margin=0`**：全部是 `original_vs_variant`，来自 3 个原片 `teacher_quality=1` 的 clip——原片已是最低档，`max(1, 1 − penalty)` 仍是 1，无法再扣分。这 45 对的 `winner` 字段无意义（两侧同分），训练时 Bradley-Terry 损失对这类对不提供梯度，**属于可忽略的噪声**，但读 `margin` 字段时要知道它可以是 0。
3. **原片只占 6.25%**（246/3936），且**变体侧没有任何人工分**（`human_score_sum` 是继承父 clip 的，见 §0.7）。这决定了 human 口径下变体之间几乎没有区分度（§5.3 pairwise 仅 0.576）。

### 9.2 数据格式

四个文件都在 `data/processed/`，格式统一为 **JSONL，第一行是 `_note` + `_meta` 说明行**（读的时候要跳过；`load_jsonl` 已按「有 `_note` 且无 `cand_id`/`pair_id`」过滤）。

#### 9.2.1 `points.jsonl`（pointwise，3936 行 + 1 行说明头）

一行 = 一个候选（原片或变体）。核心字段：

| 字段 | 说明 |
|---|---|
| `cand_id` / `clip_id` | 候选 id（`<clip_id>__<variant>`）/ 父 clip id |
| `variant` / `degrade_kind` / `penalty` | 变体名（原片为 `original`）/ 降质类型 / 降质档位（§0.4） |
| `prompt` / `source_model` / `split` | 生成 prompt / 生成器 / 所属划分 |
| `human_score_sum` / `human_usable` / `parent_quality` | 数据集自带人工总分（7–20）/ `>10` / 5 档映射（§0.1） |
| `labels` | **训练标签**：`teacher_quality` / `teacher_usable` / `teacher_penalty` / `teacher_source` / `vlm_verdict` / `vlm_rubric_composite` |
| `p1_dims` | P1 的 13 维指标原始结构（`raw` / `normalized` / `flag`），**Track A 的 62 维特征就是从这里抽的** |
| `vlm` / `videoscore_mean` | T3.2 rubric 四项 + VideoScore 5 维均值 |
| `report` | 该候选的完整 P1 报告（指标 + decision + flags） |

真实样例（截断）：

```json
{"cand_id": "vf_test_0000037__original", "clip_id": "vf_test_0000037", "variant": "original",
 "degrade_kind": "original", "penalty": 0, "prompt": "George W. Bush speaking to Walter White, ...",
 "source_model": "pika", "split": "train", "human_score_sum": 12, "human_usable": 1,
 "parent_quality": 4,
 "labels": {"parent_quality": 4, "teacher_quality": 4, "teacher_usable": 1, "teacher_penalty": 0,
            "teacher_source": "vlm_agent", "vlm_verdict": "usable", "vlm_rubric_composite": 4.0},
 "p1_dims": {...}, "vlm": {...}, "videoscore_mean": 2.31, "report": {...}}
```

#### 9.2.2 `prefs.jsonl`（pairwise，17622 行 + 1 行说明头）

一行 = 一对偏好。`a/b` 展示顺序随机（去位置捷径），`winner ∈ {"a","b"}` 指向 `teacher_quality` 更高者：

| 字段 | 说明 |
|---|---|
| `pair_id` / `clip_id` / `split` | 对 id / 父 clip / 划分（与 points 一致） |
| `cand_a` / `cand_b` / `variant_a` / `variant_b` | 两侧候选与变体名 |
| `winner` / `winner_cand` / `loser_cand` | 胜者侧（`a`/`b`）/ 胜者 cand_id / 败者 cand_id |
| `pair_kind` | `original_vs_variant` 或 `variant_variant` |
| `margin` | 两侧 `teacher_quality` 之差；绝大多数 ≥1，**但有 45 对为 0**（原片已是 1 分、无法再扣，见 §9.1） |
| `teacher` | 该对的标签口径（`vlm_agent` / `human_sum_ladder`） |

```json
{"pair_id": "vf_test_0000037__p0000", "clip_id": "vf_test_0000037", "split": "train",
 "cand_a": "vf_test_0000037__frozen_030", "cand_b": "vf_test_0000037__original",
 "variant_a": "frozen_030", "variant_b": "original",
 "winner": "b", "winner_cand": "vf_test_0000037__original", "loser_cand": "vf_test_0000037__frozen_030",
 "pair_kind": "original_vs_variant", "margin": 1}
```

#### 9.2.3 `vlm_annotations.jsonl`（246 行 + 1 行说明头）

原片的人工级标注（本 agent 逐张审阅 4 帧 contact sheet 产出），是 `teacher_quality` 的源头。**246 行，全覆盖**：

```json
{"_note": "VideoQC VLM 标注员（本 agent 直接审阅抽帧 contact sheet）产出的人工级标注；...",
 "_schema": {"verdict": "usable | fixable | bad",
             "rubric_scores": "prompt_alignment/subject_consistency/temporal_quality/text_rendering/artifact_level(1-5, artifact 反向; 无文字 text_rendering=null)",
             "confidence": "0-1"}}
{"clip_id": "vf_test_8003500", "idx": 0, "verdict": "bad",
 "primary_labels": ["low_quality", "semantic_mismatch"], "secondary_labels": ["subject_drift"],
 "rubric_scores": {"prompt_alignment": 2, "subject_consistency": 2, "temporal_quality": 3,
                   "text_rendering": null, "artifact_level": 4},
 "confidence": 0.75, "annotator": "vlm_agent_frames4", "sheet": "sheet_000_007.png",
 "note": "男孩在桌前，桌面/椅子结构错乱成彩..."}
```

注意 `text_rendering` 可以是 `null`（画面无文字时），`artifact_level` 是**反向项**（越大越差），所以合成时用 `6 − artifact_level`（§0.1）。`sheet` 字段回指 contact sheet 文件名，便于人工复查原图。

#### 9.2.4 `grpo_prompts.jsonl`（16 行，无说明头）

```json
{"prompt": "a cartoon mushroom being picked by a wizard"}
```

从 246 条原片 prompt 抽样得到，供 P6 在线采样循环使用。

#### 9.2.5 两个模型各自实际吃进去的「输入形状」

- **Track A（GBDT）**：不吃原始 jsonl 字段，而是把 `p1_dims` / `report` / `vlm` / `videoscore_mean` 抽成 **62 维定长向量**（37 pixel + 13 clip + 6 vlm + 6 vs，见 §0.5 与 `videoqc/reward/features.py`）；VideoScore 仅原片有，变体按**训练集中位数**填充。
- **Track B（QLoRA）**：一个训练样本 = **一对** `(winner 的 8 帧, loser 的 8 帧, prompt)`。每侧走 Qwen3-VL chat 模板（system「你是严格的视频生成质量评审员」+ user「按时间顺序给出 {n} 帧 + 目标 prompt + 只输出 1–5 整数分」），取 `'1'..'5'` 五个 token 的 logits → softmax → 期望分 `s`，损失 `-log σ(s_w − s_l)`（[`train_vlm_lora.py#L204`](../scripts/train_vlm_lora.py#L204)）。**注意：不是生成文本再解析，而是直接读 5 个数字 token 的分布**，因此可分、可反传。

### 9.3 各实验的设置

| 实验 | 脚本 | 输入 | 关键设置 | 产出 |
|---|---|---|---|---|
| **P1 指标批跑** | [`run_p1_report.py`](../scripts/run_p1_report.py) | `clips_all.jsonl`（246 条原片） | 指标抽帧 16 帧；T1/T4/T6 像素域 + T3.2 Qwen3-VL-4B rubric（**8 帧 × 1 采样**、evidence-first）+ VideoScore-v1.1 4-bit（48 帧）+ T5.1 OCR（tesseract psm=6、2× 放大）；实测 4845s | `p1_scores_all246.json` |
| **P3 Track A（GBDT）** | [`train_reward.py`](../scripts/train_reward.py) | `points.jsonl` 62 维特征（train 1824 条拟合） | HistGradientBoosting：300 iters / depth 3 / lr 0.05 / `class_weight=balanced`；4 组消融（pixel→+clip→+vlm→+vs）+ logreg 对照；校准 Platt/isotonic **在 val 上拟合**，阈值 `best_threshold(val)` | `reward_gbdt_p3_vlm.joblib` + `reward_p3_vlm.{json,md}` |
| **P3 Track B（QLoRA v1）** | [`train_vlm_lora.py`](../scripts/train_vlm_lora.py) | `prefs.jsonl` 的 train 对 | Qwen3-VL-4B nf4 + LoRA r=8（q/k/v/o_proj，alpha=16）+ gradient checkpointing；**1200 对 × 1 epoch**，accum 4，lr 1e-4，8 帧；2252s / 6.0GB | `reward_p3_lora.json`（test AUC 0.596） |
| **P3 Track B（QLoRA v2 加强版）** | 同上 | 同上（全量 train 对） | LoRA **r=16**，**7954 对 × 2 epoch = 15908 对**，accum **8**，lr 1e-4，8 帧，每 300 步快照，帧缓存 400；`--eval-all-variants`（评 test + unseen 全部候选） | `reward_p3_lora_full.json` |
| **P4 Best-of-N** | [`run_bon.py`](../scripts/run_bon.py) | 246 clip × 16 候选池 | N ∈ {1,2,4,8,16}，每 N **80 次无放回抽样**，seed 42；5 策略 random / clip_i / reward / reward_pixel / oracle | `bon_vlm.{json,md}` |
| **P4 VLM-as-reward** | [`score_variants_vlm.py`](../scripts/score_variants_vlm.py) → [`analyze_vlm_reward.py`](../scripts/analyze_vlm_reward.py) | **全部 3936 候选**（4 个 split 全覆盖） | Qwen3-VL 打分：8 帧，`n_samples=1`，2 分片并行（s0 2368 / s1 2428，0 报错）；分析阶段按 `rubric_composite` argmax 选优 | `p4_variant_vlm_full.json` + `p4_vlm_reward.{json,md}` |
| **P6 mini GRPO** | [`train_image_grpo.py`](../scripts/train_image_grpo.py) → [`eval_grpo_adapter.py`](../scripts/eval_grpo_adapter.py) | `grpo_prompts.jsonl`（16 条 prompt 循环） | SDXL base + **UNet LoRA r=4**（to_q/k/v/to_out.0），text encoder/VAE 冻结 + gradient checkpointing；**200 步，G=4，512×512，8 步去噪，guidance 5.0**，lr 1e-4，clip_eps 0.2，kl_coef 0.05，probe_timestep 400，reward=`combined`（0.5 CLIP + 0.5 画质启发式），每 50 步快照；eval 用 8 prompt × 2 seed × 2 版本（base / adapter）出 contact sheet | `p6_grpo.json` + `p6_grpo_eval.json` + `p6_grpo_eval/*.png` |

**三个必须一起记住的「设置即结论边界」**：

1. **Track A 的 62 维里有 6 维只覆盖原片**（VideoScore 246/3936），变体靠中位数填充——所以「某特征只在部分样本存在」的消融必须补齐后再比（§4.2 踩过这个坑）。
2. **Track B 的评估范围 v1 与 v2 不同**：v1 只评 94 条原片（test 38 / unseen 56），v2 评全部候选（含变体）。两者 AUC 的样本与难度不同，**不能直接相减当提升**，要看同一范围的口径（§6.2 会分别标注）。
3. **P6 的 reward 不是 P3 的 GBDT**（§8.3）：在线采样拿不到 62 维 P1 特征，只能用 CLIP + 画质启发式。所以 P6 只回答「轻量可微 reward 能否驱动生成器」，不能等同于「P3 reward 的 RL 效果」。

**两处「文档写的 ≠ 实际跑的」**（都以实跑 JSON 为准）：

1. `run_p1_report.py --vlm-semantic` 的 help 文本写「12 帧 + 3 采样」，但实际生效的是 `configs/metrics.yaml` 的 `vlm_judge: n_samples=1 / max_frames=8`。核对 `p1_scores_all246.json` 的 `details`：**246/246 条都是 `frames_used=8`、`n_samples=1`**（仅 2 条内部重试成 3 次采样）。help 文本是旧默认值，未随 yaml 更新。
2. `pipeline_note` 里写「Qwen3-VL-8B」，但 `vlm_semantic.model` 实际指向 **Qwen3-VL-4B-Instruct**。这也是旧文案。

---

## 10. 遗留与下一步

| 项 | 状态 | 说明 |
|---|---|---|
| Track B 加强版 | **已完成** | 见 §6.2；test 0.787 / unseen 0.824，跨生成器反超 GBDT 但同分布仍落后 |
| VBench 扩样 | 仅 dev10（n=10） | 需扩到 60+ 才有对比价值 |
| T5.1 OCR | 已实现，但样本仅 2 条 | 需专门收集含文字的视频子集 |
| 无 prompt 样本口径 | 已披露未修复 | 2 条静止视频 `temporal_quality=5`，需引入「运动先验」 |
| **P6 mini GRPO** | **已完成** | 见 §8.4；200 步 / 43 分钟，人眼 6/8 改善但 aesthetic 反降，见 §8.4.4 |
| 人工 pairwise 金标 | 未做 | 当前 teacher 为单标注者 VLM，κ=0.218 |
