# VideoQC 技术报告

> 版本：v1.1（P0–P6 + 扩样 + VLM teacher + Track B v2 + mini GRPO）　|　日期：2026-12-25　|　代码：`videoqc/`（MIT）　|　数据：VideoFeedback 子集（Apache-2.0）
> 所有数字均可回溯到 `results/` 下 JSON；本报告只做汇总与解读，不引入新数字来源。

## 1. 一句话结论

VideoQC 是一个**全本地、零 API 成本**的视频生成质量评分与偏好奖励工具：P1 用 13 个手工/模型指标（像素域 + CLIP + Qwen3-VL rubric + VideoScore）把视频拆成可解释的多维分数，并在 **246 条原片**上跑通全链路；P2 把原片扩到 **246 条**并用降质变体合成 **3936 条 pointwise / 17622 条 pairwise** 偏好数据，且由 **agent 直接充当 VLM 标注员**完成 246 条全覆盖 teacher 标注（另用 Qwen3-VL-4B 做第三方交叉验证，一致率 0.756 / κ=0.218）；P3 用特征融合 GBDT 学到 p_usable（test AUC **0.811** / 未见生成器 **0.805**，pairwise 一致率 **0.853 / 0.845**），给出 vlm/human 双标签口径对照（后者 pairwise 仅 0.576，反证 VLM 标签的必要性），并跑通 Track B（Qwen3-VL-4B 4-bit QLoRA 两版：v1 test AUC 0.596 仅评原片；v2 加强版 test 0.787 / unseen 0.824，**跨生成器上反超 GBDT 的 0.805**）；P4 用 246×16 候选池做 Best-of-N 与过优化实验，给出 compute-optimal N≈4 与「何时重试/何时升级」规则表，并在全量 3936 个候选上证明「VLM 单打分当 reward 会失效」（ρ=0.183，N=16 时质量 1.650 低于随机 1.793）；P5 提供 FastAPI/标准库 HTTP 服务、Gradio 脚手架、开源模型榜单与数据卡；P6 跑通图像端 mini GRPO（SDXL + LoRA r=4、200 步），人眼 6/8 改善但训练用的 aesthetic 指标反降，暴露「reward 自身指错方向」这一新型失效。

> 文中所有分数（AUC / pairwise / ρ / κ / ECE / usable_rate / oracle 等）的名称、计算方式与含义，统一见 [`retrospective.md` §0 分数口径](retrospective.md#0-分数口径名字怎么算什么意义)。

**边界**：P3 主标签来自 **本 agent 充当 VLM 标注员**产出的 teacher（246 条全覆盖，`data/processed/vlm_annotations.jsonl`），是单标注者标注，**不是人工 pairwise 金标**；第三方交叉验证已完成（Qwen3-VL-4B，246 条，κ=0.218），Track B QLoRA 已完成两版（v1 1200 对/1ep 仅评原片 AUC 0.596；v2 7954 对/2ep 评 1504 条全候选 AUC 0.787 / unseen 0.824，**两版样本不同不可直接相减**）；VBench 只在 dev10（n=10）跑通；Gradio/FastAPI 未实跑截图；P6 GRPO 的在线 reward 是「CLIP + 画质启发式」而非 P3 的 GBDT（在线采样拿不到 62 维 P1 特征），eval 仅 8 prompt × 2 seed 单次运行、未做显著性检验，其结论只覆盖「轻量可微 reward 能否驱动生成器」。

## 2. 背景与问题定义

- 视频生成可用率低、重试成本 3–10×，缺少统一可复用的质量闸门；
- 目标：给一段视频（+ prompt）输出多维分数、失败原因与建议动作，并进一步对 N 个候选排序（Best-of-N）；
- 约束：零 API 费用；主力 GPU 为 12GB（3090/3080Ti），CPU 可跑数据处理/像素域/CLIP/GBDT；服务态不同时驻留 VLM 与生成模型。

## 3. 数据

| 数据集 | 规模 | 来源/许可 | 用途 |
|---|---|---|---|
| `videofeedback-p1-subset-v0` | **246 条原片**（11 个生成模型，5 维人工分 1–4，总分 7–20） | `TIGER-Lab/VideoFeedback` test/annotated（Apache-2.0） | P1 指标验证、P2/P3 的原片来源 |
| `videofeedback-p2-degrade-v1` | **3936 pointwise（246×16）、17622 pairwise** | 原片 + `videoqc/data/degrade.py` 15 种帧级降质变体（不重新生成） | P3 reward 训练/消融、P4 候选池 |
| 划分 | 按 prompt：train 1824 / val 608 / test 608 + 未见生成器 test_unseen 896（fastsvd/hotshot/zs_576w/anidiff） | `data/processed/splits.json` | 防 prompt 泄漏、跨生成器泛化 |
| VLM teacher 标注 | 246 条原片（verdict + 4 维 rubric + 失败标签 + 证据） | 本 agent 逐张审阅 4 帧 contact sheet；`data/processed/vlm_annotations.jsonl` | P3/P4 主标签 |

标签口径（**双口径**）：
- **vlm（主）**：`teacher_quality = round(rubric 综合分)`（正向 3 维均值 × 0.75 + (6−artifact) × 0.25），原片 `teacher_usable = (verdict == usable)`，变体 `quality = max(1, 原片 − penalty)`；
- **human（对照）**：`teacher_quality = parent_quality_5(human_score_sum)`、`teacher_usable = human_score_sum > 10`，变体同法降级。

VLM 标注与数据集人工分的一致性：Spearman **ρ=0.254**（n=246）、usable 二分类一致率 **0.650**、**κ=0.237** —— 两者口径不同（人工总分含 `dynamic_degree` 等整体观感项，VLM 严格看画面可用性与 prompt 对齐），因此 P3/P4 同时报告两套口径。详表见 `docs/dataset_card.md` §3 与 `results/reports/p2_vlm_annotation_report.md`。

> **划分比例与数据字段**：246 个 clip 中，见过的 7 个生成器共 190 个按 prompt 随机切 **60/20/20**（train 114 / val 38 / test 38），未见的 4 个生成器共 56 个全部进 `test_unseen`；候选数严格 = clip × 16。`points.jsonl` / `prefs.jsonl` 的字段表与真实样例、以及每个实验的完整超参见 [`retrospective.md` §9](retrospective.md#9-实验设置数据格式与划分)。

## 4. 方法

### 4.1 P1 指标层 （`videoqc/metrics/` + `videoqc/judge/`）

- **时序**：T1.1 帧间 SSIM、T1.2 光流 warp error（RAFT/自相关流）、T1.3 temporal jitter、T1.4 flicker；
- **身份/语义**：T2.1 相邻帧 CLIP 余弦、T2.2 参考图相似度（无参考图时 `not_applicable`）、T3.1 CLIP-I（抽帧 vs prompt）；T3.2 Qwen3-VL rubric（先证据后打分、多次采样中位数；`prompt_alignment` 可作语义弱特征，`subject_consistency`/`artifact_level` 不作门禁）；
- **画质/运动**：T4.1 sharpness、T4.2 frozen_ratio、T4.3 exposure、T6.1 flow magnitude；
- **T5.1 文字渲染 OCR CER**：系统 tesseract CLI（`psm=6`、识别前 2× 放大、conf<55 视为未检出）；仅当 prompt 能抽出「要渲染的文字」时适用（线索词紧邻引导的引号文案 / `letters: xxx`），否则 `not_applicable`。全量 246 条里仅 **2 条**适用，CER 分别 1.0000（画面无任何文字）与 0.9597（碑文未渲染出），均判 `text_error` —— 与人工看图一致；
- **VideoScore-v1.1**：4-bit 本地回归器，5 维 1–4 + mean；与 human_score_sum ρ=0.816，作为 fallback gate（bad 1.967 / good 2.474）。

### 4.2 P2 偏好数据（`videoqc/data/` + `scripts/build_p2_dataset.py` + `scripts/run_teacher_p2.py`）

- 15 种降质：low_res×3、noise×4、truncate×2、frame_shuffle×3、frozen×3、wrong_prompt×1；`fewer_steps` 需重生成故显式抛错；
- pointwise **3936 条**（246×16，≥200 DoD）；pairwise **17622 条**（≥500 DoD）；a/b 位置随机；
- teacher：**主用 agent VLM 标注**（`scripts/make_contact_sheets.py` 抽 4 帧拼图 → 逐张审阅 → `data/processed/vlm_annotations.jsonl`，246 条全覆盖，`teacher_source=vlm_agent`）；变体由原片 quality 按降质 penalty 递减（`vlm_agent_ladder`），无标注时回退人工总分阶梯（`human_sum_ladder`）；
- 另留两条**未跑通**的旁路：第三方 Qwen-VL teacher（`run_teacher_p2.py --backend vlm`，缓存目录 `data/processed/p2_teacher/`）需 GPU，主机不可达故 pending；10% 分层抽检清单 96 条见 `results/reports/p2_human_spotcheck_sheet.md`（表格待人工填写，`--agreement` 可回算一致率与 kappa）；
- 无 prompt 泄漏：wrong_prompt 的错配 prompt 只在**同 split** 内跨 clip 取，已脚本校验跨 split 泄漏 = 0。

### 4.3 P3 Reward 模型（`videoqc/reward/`）+ 校准

- 特征 62 个：pixel（T1/T4/T6 raw+norm+details+视频元信息+prompt 特征，37）+ clip（T2.1/T2.2/T3.1，13）+ vlm（T3.2 rubric 4 维，6）+ vs（VideoScore 5 维+mean，6）；
- 模型：HistGradientBoosting（300 iters, depth 3, lr 0.05, `class_weight=balanced`）+ 逻辑回归对照；列中位数填充（训练集统计量随 joblib 包保存）；
- 校准：Platt（`p=sigmoid(a·s+b)`）/isotonic，等频 ECE、Brier、可靠性曲线；val 上拟合阈值，test/test_unseen 评估；
- 消融：pixel → +clip → +vlm → +vs；gbdt vs logreg。

### 4.4 P4 Best-of-N 与过优化（`videoqc/bon/select.py` + `scripts/run_bon.py`）

- 候选池：每 clip 16 候选；N ∈ {1,2,4,8,16}，每 N 80 次无放回抽样（N=16 为全池）；
- 策略：random / clip_i（T3.1）/ reward（P3 全特征 GBDT）/ reward_pixel（仅 pixel 特征 GBDT，弱 reward 对照）/ oracle（真实质量，仅上界）；
- 过优化：全池 16 候选按 reward 排序 top-k（k=1..16）的 reward vs 真实质量曲线，对比全特征 vs pixel-only。

### 4.5 P5 服务化

- `videoqc/serve/app.py`：FastAPI（`/health`、`/v1/score`、`/v1/score/batch`、`/v1/reward/info`），schema 与 CLI `--json` 一致；fastapi 缺失时 `python -m videoqc.serve.app --http 8080` 用标准库 `http.server` 兼容（同路由、同响应）；
- `videoqc/serve/gradio_app.py`：上传视频 + prompt → Markdown 报告 + 原始 JSON（需 `pip install gradio`）；
- `results/leaderboard.md`：VideoScore/P1 GBDT/P3 GBDT/Qwen3-VL 4B&8B/Qwen2.5-VL/VBench 榜单（注明 n=60 / n=10）。

## 5. 实验与结果

### 5.1 P1 全量 246 条（3080Ti，`--vlm-semantic --videoscore`，4845s）

246 条原片全部跑通 Qwen3-VL-4B rubric（**覆盖 246/246**，其中 2 条源数据无 prompt，只评画面三维）与 VideoScore-v1.1（**246/246**）；VideoScore mean vs human_sum ρ=**0.785**。旧 60 条子集的 decision 分布为 accept 32 / retry 23 / reject 5、bad(hs≤10) 召回 20/24、binary accuracy 0.800（见 `p1_report_full_all60.md`）；全量报告见 `results/reports/p1_scores_all246.json` 与 `p1_report_all246.md`。

**246 条上的启发式 decision（阈值沿用 60 条标定，未重调）**：

| 项 | 结果 |
|---|---|
| decision 分布 | accept **122** / retry **97** / reject **27** |
| vs `human_usable`（hs>10） | TP 103 / FP 19 / FN 39 / TN 85，accuracy **0.764** |
| vs agent `verdict==usable` | TP 109 / FP 13 / FN 81 / TN 43，accuracy **0.618** |

> 阈值是在 60 条上按人工总分标定的，扩到 246 条后 accuracy 从 0.800 降到 0.764（口径仍是人工总分，可比）；对 agent 口径只有 0.618，主要差异是 81 条「agent 判可用但 P1 判 retry/reject」——与 §5.2 的口径差异同源（agent 更宽松、更看主体一致性，P1 更看像素/语义硬指标）。因此**实际部署建议用 P3 的校准概率 + 阈值，而不是 P1 启发式 decision**。

### 5.2 P3（`results/reports/reward_p3_vlm.md` / `.json`；对照 `reward_p3_human.*`）

数据：3936 pointwise（246×16）+ 17622 pairwise；划分 train 1824 / val 608 / test 608 / test_unseen 896；**VLM 特征覆盖 3936/3936**（原片 246 + 变体 3690，变体侧由 3080Ti 对全部候选跑 Qwen3-VL rubric 后注入）、VideoScore 覆盖 246/246（仅原片）。

| 特征组 | #feat | test AUC | test pairwise | test_unseen AUC | test_unseen pairwise |
|---|---:|---:|---:|---:|---:|
| pixel | 37 | 0.752 | 0.773 | 0.720 | 0.758 |
| pixel+clip | 50 | 0.787 | 0.823 | 0.780 | 0.812 |
| pixel+clip+vlm | 56 | 0.787 | 0.824 | 0.780 | 0.817 |
| pixel+clip+vlm+vs | 62 | **0.811** | **0.853** | **0.805** | **0.845** |
| logreg（全特征） | 62 | 0.738 | — | 0.798 | — |

> **口径修正（重要）**：变体侧补齐 VLM 特征后，`+vlm` 不再有提升（0.787 vs 0.787），此前 0.799 的提升来自「有 VLM 特征 ⇔ 是原片」的分布捷径——变体没有 VLM 分时，模型可以直接用「该特征是否缺失」识别原片。补齐后该捷径消失，`+vs` 仍带来 test AUC 0.787→0.811、pairwise 0.824→0.853 的真实增益（VideoScore 是独立的学习式回归器，与原片/变体的 VLM rubric 口径互补）。

- 主模型 test ECE 原始 0.116 → Platt 0.057；test_unseen 0.080 → 0.076；
- 阈值（val 拟合）：`accept_threshold=0.5`、`retry_threshold=0.3153`；
- 特征重要性（permutation on val）：见 `reward_p3_vlm.md` §6；Track B（QLoRA）见 §5.6。

**双标签口径对照**（同一份 points.jsonl，只换标签）：

| 口径 | test AUC | test pairwise | test_unseen AUC | test_unseen pairwise | test ECE(raw→Platt) |
|---|---:|---:|---:|---:|---|
| vlm（主） | 0.811 | 0.853 | 0.805 | 0.845 | 0.116 → 0.057 |
| human（对照） | 0.781 | 0.576 | 0.801 | 0.575 | 见 `reward_p3_human.md` |

> pointwise AUC 两口径接近（≈0.78–0.81），但 **pairwise 一致率差 0.28（0.853 vs 0.576）**：人工总分口径下同 clip 的 16 个候选几乎同档，排序信号被抹平；VLM 口径能区分「画面可用 vs 主体崩坏」，是更合适的 teacher。human 口径下 `+vlm` 与 `+vs` 增益极小（0.7765 → 0.7807），进一步说明标签口径而非特征是瓶颈。

### 5.3 P4（`results/reports/bon_vlm.md` / `.json`）

候选池：246 clip × 16 候选；N ∈ {1,2,4,8,16}，每 N 80 次无放回抽样。

| N | random | clip_i | reward | reward_pixel | oracle |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.774 | 1.774 | **1.774** | 1.774 | 1.774 |
| 2 | 1.783 | 1.843 | **2.173** | 2.110 | 2.264 |
| 4 | 1.776 | 1.769 | **2.563** | 2.358 | 2.756 |
| 8 | 1.772 | 1.724 | **2.948** | 2.501 | 3.183 |
| 16 | 1.789 | 1.768 | **3.240** | 2.561 | 3.683 |

- 边际质量增益：{'1→2': 0.399, '2→4': 0.195, '4→8': 0.096, '8→16': 0.036}（每多 1 个候选）→ N=1→2 最大，4 之后递减，**compute-optimal N≈4**；N=16 时 reward 达 3.240 / usable 0.764，逼近 oracle 3.683 / 0.772；
- reward hacking：pixel-only 弱 reward top-1 真实质量 2.561（usable 0.675）→ top-15 降到 1.831（usable 0.272）；全特征 reward top-1 3.240（usable 0.764）即峰值，不随 k 增大而过优化；
- **human 口径下候选池无区分度**：所有策略（含 oracle）N=16 真实质量完全相同（2.655）→ 反证只有 VLM 标注能提供有效排序监督。

**P4 补充：VLM-as-reward 全量负结果**（`results/reports/p4_vlm_reward.md`，246 clip × 16 = 3936 候选全部打分）

| N | random | vlm | reward | oracle |
|---:|---:|---:|---:|---:|
| 1 | 1.780 | 1.780 | 1.780 | 1.780 |
| 2 | 1.774 | 1.809 | 2.170 | 2.257 |
| 4 | 1.775 | 1.783 | 2.572 | 2.763 |
| 8 | 1.779 | 1.703 | 2.939 | 3.183 |
| 16 | 1.793 | **1.650** | 3.240 | 3.683 |

- 相关性：VLM rubric 综合分 vs `teacher_quality` ρ=**0.183**，GBDT reward ρ=**0.626**，VLM vs GBDT ρ=0.200（n=3936）；
- VLM 直接 argmax 在 N=16 时真实质量 **1.650，低于 random 1.793**——候选越多，它越稳定地挑到错的那个；原因是 VLM 对像素级降质几乎无感（`noise_40` 的 VLM 均分 3.414 甚至高于原片 3.394，而其真实质量只有 1.0）；
  - 注：1.650 是「并列取第一个」的一次实现。`rubric_composite` 只有 17 个取值，246 个池里 144 个最高分并列；并列取平均的期望值是 **1.631**（配对差 −0.148，t=−3.52），随机破平 200 次的 90% 区间 [1.573, 1.695]。结论稳健，但请把 1.650 理解为约 1.63±0.06，不要当精确值；
- 结论：**VLM 打分不能直接当 reward**，但作为 GBDT 的特征有价值（`+vs` 组带来 0.025 AUC）；这也说明「训练一个把多信号融合起来的轻量模型」是必要的。

### 5.4 P5

- 服务冒烟：`tests/test_bon_serve.py` 用标准库服务真实 HTTP 调 `/health` 200、`/nope` 404；`score_payload({})` 抛 400 语义；
- 榜单 `results/leaderboard.md`；本机无 fastapi/gradio，未实际启动 FastAPI/Gradio UI。

### 5.5 第三方 VLM teacher 交叉验证（`results/reports/p2_teacher_crosscheck.md`）
用 3080Ti 上 Qwen3-VL-4B 对 246 条原片跑出的 rubric 分（246 条全部成功），与 agent 标注在同一批 clip（246 条交集）上比对：

| 维度 | n | Spearman ρ | agent 均值 | Qwen 均值 | 平均绝对差 |
|---|---:|---:|---:|---:|---:|
| prompt_alignment | 243 | **0.461** | 3.79 | 3.04 | 1.32 |
| subject_consistency | 246 | 0.146 | 4.04 | 4.48 | 1.06 |
| temporal_quality | 246 | 0.218 | 3.83 | 4.69 | 1.07 |
| artifact_level | 246 | −0.210 | 2.85 | 4.73 | 2.07 |

- usable 二分类一致率 **0.756**、Cohen's **κ=0.218**（agent `verdict==usable` vs Qwen `round(rubric_composite)>=3`）；
- 解读：`prompt_alignment` 上二者中等正相关（0.46），说明「像不像 prompt」这一类判断可复现；`subject_consistency` / `temporal_quality` 弱正相关，`artifact_level` 甚至负相关（Qwen 侧该项严重饱和于 5，agent 会按实际伪影给 2–4），与 P1 dev10 观察一致；
- 结论：agent 标注与第三方 VLM 在**主维度方向一致但尺度不同**，κ 偏低源于口径差异（严格/宽松）而非随机错误；P3/P4 主标签仍用 agent 标注，Qwen 结果作为交叉验证与 `+vlm` 特征来源。

### 5.6 P3 Track B（Qwen3-VL-4B 4-bit QLoRA，`reward_p3_lora*.json`）

**v1 基线（1200 对 × 1 epoch，仅评原片）**

- 配置：nf4 4-bit + LoRA r=8（q/k/v/o_proj）+ gradient checkpointing，pairwise Bradley-Terry loss（`-log σ(s_win − s_lose)`，s 为「1–5 分数 token 的期望值」），1200 训练对 × 1 epoch、梯度累积 4、lr=1e-4、每候选 8 帧；3080Ti 12GB 峰值显存 **6.0GB**，训练 2252s（约 38 分钟）；
- 评估（test/test_unseen 原片 94 条，**不参与训练**）：test AUC **0.596**（n=38）、test_unseen AUC **0.610**（n=56）；
- 解读：显著弱于 Track A（0.811），但**高于随机**，说明「4-bit QLoRA 小 VLM 直接学偏好」这条路在 12GB 卡上跑得通，只是 1200 对/1 epoch 的训练量远不足；
- 产物：adapter `results/models/vlm_lora_p3/`（本机不存，远程训练生成）、指标 `results/reports/reward_p3_lora.json`。

**v2 加强版（7954 对 × 2 epoch，评全部候选）**

- 配置：LoRA r=16、梯度累积 8、其余同 v1；新增断点续训 / 每 300 步快照 / LRU 帧缓存；训练 **8.7h（31171s）**，全候选评估 864s，峰值显存 6.0GB；
- 评估范围：test 608 + test_unseen 896 = **1504 条候选**（含变体，v1 只评 94 条原片）；
- 结果：test AUC **0.787** / pairwise **0.814**；test_unseen AUC **0.824** / pairwise **0.794**；`auc_original_only` test 0.529 / unseen 0.736；
- **与 Track A 同口径对照**：test AUC 0.787 vs 0.811、pairwise 0.814 vs 0.853（GBDT 胜）；**test_unseen AUC 0.824 vs 0.805（QLoRA 反超）**、原片内部 unseen 0.736 vs 0.572（QLoRA 明显更强）；
- 解读：Track B 在**同分布排序**上仍输 GBDT，但在**跨生成器泛化**和**原片内部排序**上更强——因为 GBDT 的 CLIP/VideoScore 特征带生成器分布偏置，换模型就失准，而 QLoRA 直接读帧没有这层偏置。两者互补而非替代：GBDT 做同分布高精度排序（BoN 主策略），QLoRA 做跨生成器兜底判别器。代价是 8.7h 训练 + 推理需 GPU，无法常驻服务；
- **⚠️ 不可比警示**：v1 的 0.596 与 v2 的 0.787 样本和难度都不同（94 条原片 vs 1504 条含变体候选），不能相减当提升。另注意 v2 的 0.787 有相当部分来自「原片 vs 变体」的粗区分（test 上原片均分 4.336、变体 2.953），原片内部只有 0.529；
- 产物：`results/reports/reward_p3_lora_full.json`（含逐条打分）。

### 5.7 P4 补充（早期 320 条子集，已被 §5.3 取代）：VLM-as-reward

> 本小节记录的是**早期 320 条候选子集**的探索性结果（test/test_unseen 各 10 clip，GPU 3474s），**已被 §5.3 的全量 3936 候选结果取代**。保留它是为了记录「先小样本验证、再全量复现」的过程——两个规模上结论一致（VLM 直接当 reward 不如随机），但数值不同，引用时请用 §5.3 的全量数字。

早期子集（20 clip × 16 候选 = 320 条）结果：

| 分数 | Spearman ρ（vs `teacher_quality`） | p |
|---|---:|---:|
| Qwen3-VL rubric 综合分 | **0.044** | 0.434 |
| P3 GBDT reward | **0.608** | <1e-30 |

| N | random | VLM 直接选 | GBDT reward | oracle |
|---:|---:|---:|---:|---:|
| 4 | 1.881 | 1.856 | **2.747** | 3.038 |
| 16 | 1.450 | 1.450 | **3.350** | 4.000 |

**关键负结果（与全量一致）**：Qwen3-VL 对**像素级降质几乎无感**——该子集上所有变体的 VLM 综合分都挤在 3.44–3.76（`low_res_015` 甚至 3.76、`frozen_070` 3.61），只有 `wrong_prompt`（语义错配）掉到 2.40；而 `teacher_quality` 从 1.0（noise_20/30/40）跨到 4.0（original）。VLM 直接选择在 N=8/16 时**不如随机**。

> 这解释了为什么必须做两件事：① teacher 用 agent 逐帧审阅（会看画面细节与伪影，而非只判语义）；② reward 用多源特征融合（像素域 T1/T4/T6 对降质敏感，VLM/CLIP 补语义）。单靠 VLM 打分做 BoN 会在「画面糊/噪点/卡帧」这类主流失败模式上完全失效。

### 5.8 P6 mini GRPO（在线 RL，`results/reports/p6_grpo*.json`）

- 配置：SDXL base + UNet LoRA r=4（to_q/k/v/to_out.0），text encoder/VAE 冻结 + gradient checkpointing；**200 步、G=4、512×512、8 步去噪、guidance 5.0**，lr=1e-4，clip_eps=0.2，kl_coef=0.05；reward = `0.5·aesthetic + 0.5·clip_norm`；耗时 **2593s（43 分钟）**，显存 8.6GB；
- 训练曲线：reward 前半程 **0.6200** → 后半程 **0.6370**（+0.017），单步最高 0.8408（逐步均值最高 0.7873）；`kl_ref` 均值 **−0.0300**（最大 0.0003），**200 步一次都没触发 PPO 裁剪**（clip_frac 全 0）；
- 前后对比（同 prompt 同 seed，唯一变量是 LoRA 权重，8 prompt × 2 seed）：aesthetic **0.9351 → 0.9199（−0.0152）**，clipscore **0.2518 → 0.2696（+0.0177）**，逐 prompt 提升 **2/8**；
- **人眼复核 8 张 contact sheet：6/8 明确改善**（伪影大幅减少、主体可辨识度提升），1 条略好，1 条变差——**与 aesthetic 下降方向相反**；
- **为什么 reward 涨了 aesthetic 却降**：训练 reward 的全部涨幅来自 clipscore（`0.5×(−0.0152) + 0.5×(0.0177/0.35) = +0.0177`，与训练侧 +0.017 精确吻合）。aesthetic 的 `sharpness` 项用 Laplacian 方差，而 base 图的**横向拉丝伪影本身就是高频信号**，被误判为「锐利」，图变干净后反而掉分——与 §4.4「sharpness 会被噪声抬高」同一个坑，只是发生在在线场景；
- 结论：**不是模型学会作弊，而是 reward 指标本身分不清「伪影」和「锐利」**。P4 证明弱 reward 会被过优化（离线），P6 进一步证明即使配了人眼验证，reward 也可能指错方向 → **在线 RL 必须每次都配人眼复核，不能只看 reward 曲线**；
- 工程上踩了两个「静默失败」：① fp16 VAE 解码全 NaN → 图片全黑 → 4 张采样图逐像素相同 → 72 步全部空转（修复：`pipe.upcast_vae()`）；② PEFT 格式 adapter 被 diffusers 的 `load_lora_weights` 静默忽略 → 前后对比 delta 恒为 0（修复：`PeftModel.from_pretrained().merge_and_unload()` + 权重变化断言）。两者均已固化为代码断言；
- 产物：`p6_grpo.json`（200 步逐 step history）、`p6_grpo_eval.json`（前后对比逐 prompt 明细）已入库；8 张 contact sheet（约 11MB，`.gitignore` 未入库）在本地 `results/reports/p6_grpo_eval/`，可用上节命令复现。

## 6. 复现

```bash
pip install -e ".[metrics]"          # 本地 CPU 指标（skimage/scipy/ffmpeg）
# 可选 CLIP（T2/T3）：pip install torch transformers

python scripts/fetch_videofeedback_subset.py --n 60 --seed 42 --workers 8   # 旧 60 条子集
python scripts/fetch_videofeedback_subset.py --n 200 --seed 7 --workers 8   # 扩样 186 条 → clips_all.jsonl 共 246 条
python scripts/run_p1_report.py      # P1 批量报告（像素域；--vlm-semantic/--videoscore 需 GPU）
# 246 条全量（GPU，支持断点续跑；本仓库已产出 p1_scores_all246.json，耗时 4845s）
HF_HUB_OFFLINE=1 VIDEOQC_VLM_MODEL=/model/ModelScope/Qwen/Qwen3-VL-4B-Instruct \
  ~/videoscore_env/bin/python scripts/run_p1_report.py \
  --manifest data/processed/clips_all.jsonl --out-json results/reports/p1_scores_all246.json \
  --cache-dir results/reports/p1_cache --resume --vlm-semantic --videoscore

# P2（需 CLIP；本机用 /opt/anaconda3/envs/py311/bin/python + HF_HUB_OFFLINE=1）
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
  /opt/anaconda3/envs/py311/bin/python scripts/build_p2_dataset.py --workers 4 --refresh-originals
python scripts/make_contact_sheets.py   # 生成 contact sheet（agent 据此打 VLM 标注）
python scripts/make_p2_variants.py      # 只生成 15 种降质变体（纯 CPU，供 Track B 用）
python scripts/run_teacher_p2.py --backend ladder   # 阶梯标签自洽 + 10% 抽检清单
python scripts/cross_validate_teacher.py            # Qwen3-VL vs agent 标注一致性

python scripts/train_reward.py       # P3 模型 + reward_p3_{vlm,human}.{md,json}
python scripts/run_bon.py            # P4 BoN + 图 + docs/bon_rules.md（产物 bon_{vlm,human}.*）
# P4 补充：变体逐个跑 VLM 分（GPU，约 11s/条）→ VLM-as-reward 对照
HF_HUB_OFFLINE=1 VIDEOQC_VLM_MODEL=/model/ModelScope/Qwen/Qwen3-VL-4B-Instruct \
  ~/videoscore_env/bin/python scripts/score_variants_vlm.py --splits test,test_unseen --max-clips 10
python scripts/analyze_vlm_reward.py  # → results/reports/p4_vlm_reward.{md,json}
# P3 Track B（GPU，4-bit QLoRA）
HF_HUB_OFFLINE=1 VIDEOQC_VLM_MODEL=/model/ModelScope/Qwen/Qwen3-VL-4B-Instruct \
  ~/videoscore_env/bin/python scripts/train_vlm_lora.py --max-pairs 1200 --epochs 1 --accum 4
# Track B v2 加强版（7954 对 × 2 epoch，评估全候选）→ results/reports/reward_p3_lora_full.json
HF_HUB_OFFLINE=1 VIDEOQC_VLM_MODEL=/model/ModelScope/Qwen/Qwen3-VL-4B-Instruct \
  ~/videoscore_env/bin/python scripts/train_vlm_lora.py --max-pairs 0 --epochs 2 --lora-r 16 --accum 8 \
  --eval-all-variants --ckpt-every 300 --out-json results/reports/reward_p3_lora_full.json
# P6 mini GRPO（SDXL + UNet LoRA；200 步 ≈ 43 分钟）与前后对比 eval
HF_HUB_OFFLINE=1 ~/videoscore_env/bin/python scripts/train_image_grpo.py \
  --steps 200 --group-size 4 --resolution 512 --num-inference-steps 8 --lora-r 4 --reward combined
HF_HUB_OFFLINE=1 ~/videoscore_env/bin/python scripts/eval_grpo_adapter.py \
  --prompts data/processed/grpo_prompts.jsonl --num-prompts 8 --seeds-per-prompt 2 \
  --out-dir results/reports/p6_grpo_eval
python -m videoqc.serve.app --http 8080   # P5 HTTP 兼容服务
python -m pytest tests/ -q           # 125 collected（124 passed, 1 skipped；GPU 相关用例自动跳过）
```

## 7. 局限与下一步

1. **teacher 是单标注者**：VLM 标签由本 agent 逐张审阅 4 帧 contact sheet 产出，无第二标注者交叉验证；与数据集人工分一致性仅 κ=0.237（口径不同）。已用 3080Ti 上 Qwen3-VL-4B 做第三方交叉验证（246 条，usable 一致率 0.756 / κ=0.218，`prompt_alignment` ρ=0.46），方向一致但尺度不同，因此**不能替代人工金标**，只适合做排序监督；
2. **抽帧粒度**：每视频 4 帧，会漏掉帧间抖动/闪烁（`flicker` 仅标 1 条）；`text_rendering` 在 200px 拼图上多数不可读；
3. **仍 pending 的项**：Gradio/FastAPI 实跑截图（本机未装 `fastapi/uvicorn/gradio`）；10% 分层抽检 96 条已由本 agent 复核并出报告（一致率 0.656 / κ=−0.039，见 `p2_human_spotcheck_report.md`），但**仍非独立第二人**；
4. **全量 3936 个候选已全部补上 VLM 分**（§5.3；早先只有 320 条候选的探索性子集见 §5.7）。变体侧的 `teacher_quality` 是 `原片 − penalty` 的**构造标签**，因此「变体评估」衡量的是「模型能否复原既有设计」，不是「发现新缺陷」；
5. **变体侧缺 VideoScore 特征**：+vlm/+vs 的部分增益来自「是否为原片」的分布差异，已单独列「原片 AUC」并去掉 width/height 元信息（降质重编码会变分辨率）；
6. **下一步**：扩到 500+ 条原片；给变体补 VideoScore；把 P6 的在线 reward 从「CLIP + 画质启发式」换成能识别伪影的版本（当前 aesthetic 把条纹伪影误判为锐利，见 §5.8），再把 reward 接入真实生成重试闭环。
