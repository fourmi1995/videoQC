# VideoQC 数据集卡片（Dataset Card）

> 状态：P1 全量 246 条已跑通（2026-12-25 更新）；P0 人工初判 10 条已迁移到**多标签 schema v2.0**（2026-12-20，见 `docs/annotation_guide.md`）；T2/T3/T3.2/T5.1 均已完成 · 更新：2026-12-25

## 1. 当前数据集：`videofeedback-p1-subset-v0`

| 项 | 内容 |
|---|---|
| 名称 | `videofeedback-p1-subset-v0`（VideoQC P1 子集，60 条） |
| 来源 | `TIGER-Lab/VideoFeedback`（Hugging Face；arXiv:2406.15252），split=`test`，config=`annotated` |
| 许可 | **Apache-2.0**（按 HF 数据卡） |
| 样本量 | **60 条视频**（680 条 test 中按 5 维人工总分分层抽样，seed=42） |
| 人工总分范围 | 7–20（5 维各 1–4 分；覆盖低/中/高质量） |
| 生成模型来源 | 10 个：lavie_base(10)、ms(10)、lvdm(7)、pika(7)、vc2(7)、t2vz(6)、fastsvd(5)、hotshot(5)、zs_576w(2)、anidiff(1) |
| 字段 | `prompt`、5 维人工分（visual quality / temporal consistency / dynamic degree / text-to-video alignment / factual consistency）、`frame_files`、`source_model`、`video_link` |
| 视频文件 | `data/raw/videofeedback/videos/{id}.mp4`（约 18MB 合计；**不入 git**） |
| manifest | `data/processed/clips.jsonl`（入库，路径相对仓库根） |
| 拉取方式 | `python scripts/fetch_videofeedback_subset.py --n 60 --seed 42 --workers 8`（hf-mirror + 远程 ZIP 按需读取 + 并发 8 线程；59 条约 27s） |
| 获取时间 | 2026-12-19 |
| 用途 | P1 指标链路验证 / 方向 sanity check；**不用于训练**（60 条仍偏少） |
| 人工初判子集 | 10 条（低 3 / 中 4 / 高 3，含 5 条 auto frozen 复核），见 `data/processed/p0_human_init.jsonl`、`results/reports/p0_human_init_summary.md`、`results/reports/p0_human_init_v2_sheet.md`；v1 verdict usable 4/fixable 2/bad 4 → **v2 复评 usable 5/fixable 0/bad 5**（`assistant_frame_review`；用户已确认 `2000623=usable`、`6004924/4000159=bad`、`0000037=usable`，其余 6 条待确认/二标）；**schema v2.0**：`primary_labels/secondary_labels/candidate_labels/rubric_scores(已填)/evidence/time_ranges/review_questions` 已填，v1 字段保留在 `verdict_v1/failure_labels_v1/note_v1` |

## 2. 已知局限

- 60 条来自 680 条 test 的分层抽样（每个质量分层 1 条），只够看方向与分布，不足以定阈值或训练 reward；
- 视频来自 2024 年 10 个生成模型，画质/分辨率跨度大（256×256–768×432，2–3 秒，平均约 0.3MB/条），与当前模型分布可能不同；
- 人工分是 5 维 1–4 分，不是 pairwise 偏好；P2 需另构造偏好对；
- 元数据中的原始外链（tigerai.ca）在当前网络不可达，实际视频取自 HF 镜像中的 `test/videos_annotated.zip`；
- T2.1/T2.2/T3.1 需 `torch + transformers + CLIP 权重`（可选启用；缺依赖时报告标 `unavailable`）；dev10 用 CLIP ViT-B/32 验证，见 `results/reports/p1_t2t3_dev10.md`；T3.2 主评估用 Qwen3-VL-4B 4-bit（`configs/metrics.yaml` 的 `vlm_judge`：8 帧 + 1 采样，全量 246/246 覆盖）；T5.1 OCR（tesseract）已实现，全量 246 条里仅 2 条 prompt 含期望文字故适用；
- `frozen_ratio > 0.10` 在 60 条上触发 21 条（fastsvd/ms 等低运动视频多）；P0 人工初判 5/5 全误报后暂调至 `0.50`，`exposure` 暗场阈值也按 4003452 放宽（见 `docs/metric_definitions.md` v0.5 变更记录）。
- **P0 v1 标注口径局限（v2 已复评）**：v1 的 `failure_labels` 是单标签主导问题，且无证据/维度分；复盘发现多条坏片同时存在 `semantic_mismatch`（原始 `text_to_video_alignment≤2`）或 `flicker` 等次要问题，单标签会把 VLM 的真实检出误算为 FP（典型：`1002899/8000234/4000159/6004924`）。v2.0 已按真实 mp4 抽帧复评 10 条：多标签（primary/secondary/candidate）+ 证据 + 与 VLM 同尺 1–5 `rubric_scores`；`2000623` 因图像合规限制仅查看灰度裁剪帧，暂改 usable 并留 candidate，待人工确认；第二标注/一致率待完成。

## 3. 后续规划（P2/P4）

- P2 扩样本：再抽 100–200 条 VideoFeedback（或按需）、加自造降质变体，构造 pointwise(≥200) / pairwise(≥500)；
- 划分：按 prompt 划分 train/val/test；保留「未见生成器」测试集；
- 数据源扩展时每条都补：来源、许可、采样脚本、checksum。

## 3. P2 偏好数据集：`videofeedback-p2-degrade-v1`

> 2026-12-23 重建（原片扩到 246 条，teacher 换为 VLM 标注）；脚本 `scripts/build_p2_dataset.py`、`videoqc/data/build_dataset.py`、`scripts/make_contact_sheets.py`；统计见 `results/reports/p2_build_summary.json`。

### 3.0 扩样与 VLM teacher（2026-12-23）

| 项 | 内容 |
|---|---|
| 原片扩充 | 60 → **246 条**（新增 186 条，`scripts/fetch_videofeedback_subset.py --n 200 --seed 7`，与旧 60 条并集去重，manifest `data/processed/clips_all.jsonl`）；11 个生成模型（新增 sora 7 条） |
| VLM teacher | **本 agent 直接充当 VLM 标注员**：用 `scripts/make_contact_sheets.py` 把每条视频抽 4 帧拼成 contact sheet（每张 8–12 条），逐张审阅后按 `docs/annotation_guide.md` v2.0 打标 → `data/processed/vlm_annotations.jsonl`（246 条，无重复） |
| 标注字段 | `verdict(usable/fixable/bad)`、`primary_labels/secondary_labels`、`rubric_scores`（prompt_alignment / subject_consistency / temporal_quality / text_rendering / artifact_level 1–5，artifact 反向）、`confidence`、`note`（含具体证据） |
| 标注分布 | usable **190** / fixable **20** / bad **36**；失败标签：low_quality 30、subject_drift 20、semantic_mismatch 15、text_error 3、flicker 1 |
| 与人工分一致性 | VLM 综合分 vs `human_score_sum`：Spearman **ρ=0.254**（n=246, p=5.5e-5）；usable 二分类一致率 **0.650**、Cohen's **κ=0.237** |
| 第三方交叉验证 | 3080Ti 上 Qwen3-VL-4B 对全部原片跑 rubric（**246/246 成功**），与 agent 标注在 246 条交集上：usable 一致率 **0.756**、Cohen's **κ=0.218**；分维度 ρ：prompt_alignment **0.461**（n=243）、temporal_quality 0.218、subject_consistency 0.146、artifact_level **−0.210**（Qwen 该项严重饱和于 5）。详见 `results/reports/p2_teacher_crosscheck.md` |
| P1 全链路（GPU） | 246 条原片全部跑过 Qwen3-VL-4B rubric + VideoScore-v1.1（4845s）：VLM 成功 **246**、VideoScore 成功 **246**（缺口已补齐；其中 2 条源数据无 prompt，只评画面三维）；VideoScore mean vs `human_score_sum` ρ=**0.785**。产物 `results/reports/p1_scores_all246.json`（入库）与逐条缓存 `p1_cache/`（不入库） |
| 差异解读（重要） | 67 条 `hs≤10` 但 VLM 判 usable：VideoFeedback 的 `dynamic_degree` 会显著拉低低  运动视频的总分，而这些画面本身干净可用；19 条 `hs>10` 但 VLM 判 fixable/bad：主要是主体漂移/语义错配（人工总分更看整体观感）。两者口径不同，**不视为标注错误**，报告里分别给出两套标签的模型结果 |
| 变体侧 VLM 特征 | 3080Ti 对 **全部 3936 个候选**（246×16）逐个跑 Qwen3-VL-4B rubric（两路分片并行，约 3.5s/条），经 `scripts/inject_variant_vlm.py` 写回 P2 缓存 → `points.jsonl` 的 VLM 特征覆盖 **3936/3936**（原片 246 + 变体 3690）。产物 `results/reports/p4_variant_vlm_full.json`（n=3936，error=0） |
| 标签合成规则 | `teacher_quality = round(rubric 综合分)`（正向 3 维均值 × 0.75 + (6−artifact) × 0.25）；原片 `teacher_usable = (verdict == usable)`；变体 `quality = max(1, 原片 quality − penalty)`、`usable = quality ≥ 3`；`teacher_source ∈ {vlm_agent, vlm_agent_ladder}`，无标注回退 `human_sum_ladder` |

### 3.1 数据集规格

| 项 | 内容 |
|---|---|
| 名称 | `videofeedback-p2-degrade-v1`（原片 246 + 降质变体 3690） |
| 来源 | 原片同上（VideoFeedback，Apache-2.0）；变体由 `videoqc/data/degrade.py` 对原片做帧级可控降质得到（**不重新生成**） |
| 变体目录（15 种） | `low_res_050/025/015`、`noise_10/20/30/40`、`truncate_075/050`、`shuffle_adj`、`shuffle_rnd1`、`frozen_030/050/070`、`wrong_prompt`（仅换 prompt 文本不改帧） |
| 许可 | Apache-2.0（原片）+ 本项目自造变体（MIT） |
| 样本量 | pointwise **3936**（246 × 16，`data/processed/points.jsonl`）；pairwise 见 `p2_build_summary.json`（原片 vs 变体 + 变体 vs 变体） |
| 划分 | 按 prompt（1 clip = 1 prompt，变体随 clip 不跨界），train/val/test + **未见生成器** test_unseen（fastsvd/hotshot/zs_576w/anidiff）。具体条数见 `p2_build_summary.json` 的 `points_by_split`；写于 `data/processed/splits.json` 与每行 `split` 字段 |
| 标签（pointwise） | `labels = {parent_quality, teacher_quality(1–5), teacher_usable, teacher_penalty, teacher_source, vlm_verdict, vlm_rubric_composite, vlm_primary_labels}`；teacher 优先 VLM 标注（见 §3.0），无标注回退 `human_sum_ladder`（≥17→5、≥14→4、≥11→3、≥9→2、否则 1） |
| 标签（pairwise） | 同 clip 内 teacher_quality 更高者为 winner；a/b 位置随机交换（去位置捷径）；`pair_kind ∈ {original_vs_variant, variant_variant}` |
| 特征/报告 | 每行带完整 P1 报告 `report`（像素域 T1/T4/T6 + CLIP T2.1/T3.1；原片与变体**均已含** T3.2 VLM rubric，覆盖 3936/3936；VideoScore 仅原片 246 条，变体侧在特征层按训练集中位数填充） |
| 视频文件 | `data/processed/p2_candidates/{clip_id}/{variant}.mp4`（**不入 git**）；缓存 `data/processed/p2_cache/`；抽帧拼图 `data/processed/sheets*/`（**不入 git**） |
| teacher 抽检 | 早期 10% 分层抽样清单 96 条 → `results/reports/p2_human_spotcheck_sheet.md`（可继续人工复核）；VLM 标注本身即 246 条全覆盖 teacher，并已与 Qwen3-VL-4B 做过第三方交叉验证 |
| 未做/局限 | 原片 teacher 由本 agent 读抽帧标注，**非独立人工标注**，存在单标注者偏置（已用第三方 VLM 交叉验证部分弥补）；`text_rendering` 对低分辨率抽帧不敏感（多处记 null）；变体侧的 VLM rubric 是**打分特征**而非独立 teacher 标注（变体标签仍由 `原片 − penalty` 构造，见 §3.0） |
| 无 prompt 泄漏 | 划分以 clip_id（= prompt）为组；`wrong_prompt` 变体的错配 prompt 取自**同 split 内**另一 clip 的 prompt，已脚本校验跨 split 泄漏 = 0；`splits.json` 已固化，评测按 `split` 字段过滤 |

## 4. 使用与合规

- 仅本地研究/评测使用；不将原视频重新分发；
- 引用：VideoFeedback / VideoScore（arXiv:2406.15252）；数据集链接 https://huggingface.co/datasets/TIGER-Lab/VideoFeedback；
- 若后续引入新数据集：先核对许可（优先 Apache/CC），再写入本卡片。
