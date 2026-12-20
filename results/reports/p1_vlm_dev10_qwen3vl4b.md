# VideoQC P1 T3.2 VLM rubric dev10 验证报告

> 生成时间：2026-12-20 10:31:00　|　样本：`data/processed/p0_human_init.jsonl`（n=10，仅已人工初判 10 条）　|　耗时 407.81s
> 模型：`/model/ModelScope/Qwen/Qwen3-VL-4B-Instruct`（4-bit nf4，GPU）　|　每条 12 帧（max_side 480）　|　n_samples=3（分数取中位数）　|　evidence_first=True　|　配置 `configs/metrics.yaml` v0.4
> T3.2 raw = `prompt_alignment`（1–5），normalized = (raw-1)/4；`flag_below` 暂设 null（Qwen2.5-VL-3B dev10 上 ≤2 为 0 TP/3 FP）；failure_labels 由各维度分数按阈值推导（prompt_alignment≤2→semantic_mismatch，subject_consistency≤2→subject_drift，temporal_quality≤2→flicker，artifact_level≥4→low_quality）；模型自报原始标签保留在 JSON 的 `model_failure_labels`。

## 1. 逐条结果

| # | clip_id | verdict | 人工 labels | pa | sc | tq | al | mean | VLM failure_labels | rationale |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `vf_test_6004924` | fixable | flicker | 1.5 | 2.5 | 3.5 | 4 | 2.7 | semantic_mismatch, low_quality, text_error | 画面主体不匹配 prompt，且人物外观在帧间有变化，画质低且有文字水印。 | 画面无爱森尼亚风格，主体身份变化，水印干 |
| 2 | `vf_test_1002899` | bad | subject_drift | 1 | 5 | 4 | 5 | 3.75 | semantic_mismatch, low_quality | 画面无未来感，人物面部在末帧突变，帧间有轻微抖动，不符合futuristic要求 | 画面为现实风格，无未来感元素，与  |
| 3 | `vf_test_8000234` | bad | subject_drift | 1 | 1 | 5 | 5 | 3.0 | semantic_mismatch, subject_drift, low_quality | 画面内容与prompt要求完全不符，无钢琴、无脚部动作、无老鞋，仅为纸张堆叠，属严重语义错位。 | 画面无钢琴、无脚部挣 |
| 4 | `vf_test_5000831` | bad | semantic_mismatch | 1 | 5 | 5 | 5 | 4.0 | semantic_mismatch, low_quality | 画面无大象、无坑、无挣扎，主体为拟人化动物，帧完全静止。 | 画面为静止小猪，无婴儿大象，无丛林坑洞，无挣扎动作，无恐惧 |
| 5 | `vf_test_4000159` | fixable | subject_drift | 1 | 5 | 5 | 5 | 4.0 | semantic_mismatch, low_quality | 画面无‘coition’动作，实际为牵手散步，与prompt描述严重不符。 | 画面无性行为，与 prompt 要求动作 |
| 6 | `vf_test_0000037` | usable | - | 5 | 5 | 5 | 5 | 5.0 | low_quality | 人物身份明确，动作连贯，无伪影或帧跳变，完全符合prompt描述。 | 人物身份明确，动作连贯，无伪影或帧跳变，完全符合 |
| 7 | `vf_test_2000623` | bad | subject_drift | 3 | 5 | 5 | 5 | 4.5 | low_quality | 未呈现调整瞄准镜动作，且无镜头缩放，与 prompt 动作描述不符。 | 画面主体一致，动作连贯，无伪影，符合 prom |
| 8 | `vf_test_4003452` | usable | - | 3 | 5 | 5 | 5 | 4.5 | low_quality | 画面无动态，未体现‘如我们自身’的类比，星系静态对比不满足prompt核心要求 | 画面无动态主体，未体现拟人化对比，仅 |
| 9 | `vf_test_4000524` | usable | - | 5 | 5 | 5 | 5 | 5.0 | low_quality | 模特动作连贯，服装一致，无伪影，符合猫步走秀场景，无文字错误。 | 模特动作连贯，服装一致，无伪影，帧间无跳变，符合猫步 |
| 10 | `vf_test_9000025` | usable | - | 5 | 5 | 5 | 5 | 5.0 | low_quality | 画面稳定，主体清晰，无帧跳变或伪影，遥控器与碗位置微调但结构一致。 | 画面稳定无伪影，主体一致，符合prompt要求， |

`pa`=prompt_alignment，`sc`=subject_consistency，`tq`=temporal_quality，`al`=artifact_level（1=无伪影，5=严重伪影；反向维度，分析时反向看）。

## 2. 分组统计

| 分组 | n | clips | prompt_alignment | subject_consistency | temporal_quality | mean_score |
|---|---|---|---|---|---|---|
| flicker | 1 | vf_test_6004924 | 1.5 / 1.5–1.5 | 2.5 / 2.5–2.5 | 3.5 / 3.5–3.5 | 2.7 / 2.7–2.7 |
| semantic_mismatch | 1 | vf_test_5000831 | 1.0 / 1.0–1.0 | 5.0 / 5.0–5.0 | 5.0 / 5.0–5.0 | 4.0 / 4.0–4.0 |
| subject_drift | 4 | vf_test_1002899, vf_test_8000234, vf_test_4000159, vf_test_2000623 | 1.5 / 1.0–3.0 | 4.0 / 1.0–5.0 | 4.75 / 4.0–5.0 | 3.812 / 3.0–4.5 |
| usable | 4 | vf_test_0000037, vf_test_4003452, vf_test_4000524, vf_test_9000025 | 4.5 / 3.0–5.0 | 5.0 / 5.0–5.0 | 5.0 / 5.0–5.0 | 4.875 / 4.5–5.0 |

## 3. 区分度与标签对照

- **subject_consistency（越低越像 subject_drift）**：drift 均值 4.0 vs usable 均值 5.0，AUC(lower) = **0.625**，drift 值 `[1.0, 5.0, 5.0, 5.0]`，usable 值 `[5.0, 5.0, 5.0, 5.0]`
- **prompt_alignment**：semantic_mismatch `['vf_test_5000831']` = `[1]`，VLM labels = `[['semantic_mismatch', 'low_quality']]`；usable 均值 4.5
- **temporal_quality**：flicker `['vf_test_6004924']` = `[3.5]`，VLM labels = `[['semantic_mismatch', 'low_quality', 'text_error']]`；其余均值 4.889

- **与数据集原始 `text_to_video_alignment` 分（1–4）对照**：≤2 分的 clips `['vf_test_6004924', 'vf_test_1002899', 'vf_test_8000234', 'vf_test_5000831', 'vf_test_4000159']` 的 prompt_alignment = `[1.5, 1.0, 1.0, 1.0, 1.0]`；≥3 分的 clips `['vf_test_0000037', 'vf_test_2000623', 'vf_test_4003452', 'vf_test_4000524', 'vf_test_9000025']` = `[5.0, 3.0, 3.0, 5.0, 5.0]`；AUC(lower) = **1.0**。（注：这是 VideoFeedback 的 5 维人工分之一，与下面 P0 单标签 failure_labels 不是同一口径；单标签只记录主导问题，VLM 可能同时检出真实的次要问题）

**标签级对照（预测 = VLM failure_labels，人工 = P0 单标签）**

| 标签 | VLM 预测阳 | 人工阳 | TP | FP | FN | VLM 预测为阳的 clips |
|---|---|---|---|---|---|---|
| flicker | 0 | 1 | 0 | 0 | 1 | - |
| subject_drift | 1 | 4 | 1 | 0 | 3 | vf_test_8000234 |
| semantic_mismatch | 5 | 1 | 1 | 4 | 0 | vf_test_6004924, vf_test_1002899, vf_test_8000234, vf_test_5000831, vf_test_4000159 |
| low_quality | 10 | 0 | 0 | 10 | 0 | vf_test_6004924, vf_test_1002899, vf_test_8000234, vf_test_5000831, vf_test_4000159, vf_test_0000037, vf_test_2000623, vf_test_4003452, vf_test_4000524, vf_test_9000025 |
| frozen | 0 | 0 | 0 | 0 | 0 | - |

## 4. 口径与局限

- n=10 仅作方向/工程验证；n_samples=3（分数取中位数），evidence_first=True；parse 失败样本数 1；无人工一致性/微调，结论需扩标复核。
- artifact_level 为反向维度（1=干净，5=严重伪影），聚合时需反向；prompt_alignment 作 T3.2 raw 是当前临时约定。
- 与 T2.1/T3.1 同一 evaluator 口径：12 帧均匀抽帧、max_side 480。

## 5. 原始产物

- 逐条 JSON：`results/reports/p1_vlm_dev10_qwen3vl4b.json`
- 代码：`videoqc/judge/vlm_judge.py`、`scripts/run_vlm_dev.py`
