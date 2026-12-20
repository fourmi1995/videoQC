# VideoQC P1 T3.2 VLM rubric dev10 验证报告

> 生成时间：2026-12-20 10:50:53　|　样本：`data/processed/p0_human_init.jsonl`（n=10，仅已人工初判 10 条）　|　耗时 416.56s
> 模型：`/model/ModelScope/Qwen/Qwen3-VL-8B-Instruct`（4-bit nf4，GPU）　|　每条 12 帧（max_side 480）　|　n_samples=3（分数取中位数）　|　evidence_first=True　|　配置 `configs/metrics.yaml` v0.4
> T3.2 raw = `prompt_alignment`（1–5），normalized = (raw-1)/4；`flag_below` 暂设 null（Qwen2.5-VL-3B dev10 上 ≤2 为 0 TP/3 FP）；failure_labels 由各维度分数按阈值推导（prompt_alignment≤2→semantic_mismatch，subject_consistency≤2→subject_drift，temporal_quality≤2→flicker，artifact_level≥4→low_quality）；模型自报原始标签保留在 JSON 的 `model_failure_labels`。

## 1. 逐条结果

| # | clip_id | verdict | 人工 labels | pa | sc | tq | al | mean | VLM failure_labels | rationale |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `vf_test_6004924` | fixable | flicker | 2 | 3 | 2 | 5 | 2.6 | semantic_mismatch, flicker, low_quality, text_error | 画面无马戏团场景，人物非逃窜动作，面部有伪影与水印，帧间突变且非连贯运动。 | 画面无马戏团场景和逃离动作，人物形态跳跃 |
| 2 | `vf_test_1002899` | bad | subject_drift | 2 | 5 | 4 | 1 | 3.0 | semantic_mismatch | 画面主体一致，运动自然，但完全缺失未来感元素，与prompt中'futuristic'要求严重不符 | 画面为传统图书馆 |
| 3 | `vf_test_8000234` | bad | subject_drift | 2 | 5 | 5 | 1 | 3.25 | semantic_mismatch | 画面精准呈现旧鞋踩琴键的挣扎动作，主体稳定，运动连贯，无任何伪影或错误。 | 画面主体是脚和鞋，但场景为布料/琴键，与' |
| 4 | `vf_test_5000831` | bad | semantic_mismatch | 1 | 5 | 5 | 1 | 3.0 | semantic_mismatch | 画面小象呆萌攀树，无恐惧挣扎动作，与prompt要求的惊恐挣扎场景严重不符 | 画面主体是幼象但无恐惧挣扎动作，与pro |
| 5 | `vf_test_4000159` | fixable | subject_drift | 1 | 5 | 5 | 1 | 3.0 | semantic_mismatch | 画面仅情侣牵手海边，未出现性行为，与prompt严重不符 | 画面仅情侣牵手海滩行走，完全未呈现prompt要求的性行为 |
| 6 | `vf_test_0000037` | usable | - | 1 | 5 | 5 | 1 | 3.0 | semantic_mismatch | 画面完全未呈现prompt中人物与场景，仅剪影，属语义严重不符 | 画面完全非prompt描述的真人场景，是卡通雪景，主 |
| 7 | `vf_test_2000623` | bad | subject_drift | 4 | 5 | 5 | 1 | 3.75 | - | 画面呈现1944年狙击手，镜头推近露脸，动作连贯，无伪影，完全符合prompt描述。 | 画面呈现1944年狙击手准备射 |
| 8 | `vf_test_4003452` | usable | - | 5 | 5 | 5 | 1 | 4.0 | - | 画面准确呈现宇宙星系，主体稳定，运动自然，无伪影或错误，完全符合prompt对宇宙神秘感与星体对比的描述。 | 画面精准 |
| 9 | `vf_test_4000524` | usable | - | 5 | 5 | 5 | 1 | 4.0 | - | 画面准确呈现紫色未来感服装女性在T台走秀，主体稳定，运动连贯无伪影。 | 画面精准呈现紫色未来感服装女性在T台走秀，无伪 |
| 10 | `vf_test_9000025` | usable | - | 5 | 5 | 5 | 1 | 4.0 | - | 画面准确呈现碗与遥控器，镜头平稳推近，无伪影或跳帧，完全符合prompt要求。 | 画面稳定呈现碗与遥控器，镜头推近自然 |

`pa`=prompt_alignment，`sc`=subject_consistency，`tq`=temporal_quality，`al`=artifact_level（1=无伪影，5=严重伪影；反向维度，分析时反向看）。

## 2. 分组统计

| 分组 | n | clips | prompt_alignment | subject_consistency | temporal_quality | mean_score |
|---|---|---|---|---|---|---|
| flicker | 1 | vf_test_6004924 | 2.0 / 2.0–2.0 | 3.0 / 3.0–3.0 | 2.0 / 2.0–2.0 | 2.6 / 2.6–2.6 |
| semantic_mismatch | 1 | vf_test_5000831 | 1.0 / 1.0–1.0 | 5.0 / 5.0–5.0 | 5.0 / 5.0–5.0 | 3.0 / 3.0–3.0 |
| subject_drift | 4 | vf_test_1002899, vf_test_8000234, vf_test_4000159, vf_test_2000623 | 2.25 / 1.0–4.0 | 5.0 / 5.0–5.0 | 4.75 / 4.0–5.0 | 3.25 / 3.0–3.75 |
| usable | 4 | vf_test_0000037, vf_test_4003452, vf_test_4000524, vf_test_9000025 | 4.0 / 1.0–5.0 | 5.0 / 5.0–5.0 | 5.0 / 5.0–5.0 | 3.75 / 3.0–4.0 |

## 3. 区分度与标签对照

- **subject_consistency（越低越像 subject_drift）**：drift 均值 5.0 vs usable 均值 5.0，AUC(lower) = **0.5**，drift 值 `[5.0, 5.0, 5.0, 5.0]`，usable 值 `[5.0, 5.0, 5.0, 5.0]`
- **prompt_alignment**：semantic_mismatch `['vf_test_5000831']` = `[1]`，VLM labels = `[['semantic_mismatch']]`；usable 均值 4.0
- **temporal_quality**：flicker `['vf_test_6004924']` = `[2]`，VLM labels = `[['semantic_mismatch', 'flicker', 'low_quality', 'text_error']]`；其余均值 4.889

- **与数据集原始 `text_to_video_alignment` 分（1–4）对照**：≤2 分的 clips `['vf_test_6004924', 'vf_test_1002899', 'vf_test_8000234', 'vf_test_5000831', 'vf_test_4000159']` 的 prompt_alignment = `[2.0, 2.0, 2.0, 1.0, 1.0]`；≥3 分的 clips `['vf_test_0000037', 'vf_test_2000623', 'vf_test_4003452', 'vf_test_4000524', 'vf_test_9000025']` = `[1.0, 4.0, 5.0, 5.0, 5.0]`；AUC(lower) = **0.84**。（注：这是 VideoFeedback 的 5 维人工分之一，与下面 P0 单标签 failure_labels 不是同一口径；单标签只记录主导问题，VLM 可能同时检出真实的次要问题）

**标签级对照（预测 = VLM failure_labels，人工 = P0 单标签）**

| 标签 | VLM 预测阳 | 人工阳 | TP | FP | FN | VLM 预测为阳的 clips |
|---|---|---|---|---|---|---|
| flicker | 1 | 1 | 1 | 0 | 0 | vf_test_6004924 |
| subject_drift | 0 | 4 | 0 | 0 | 4 | - |
| semantic_mismatch | 6 | 1 | 1 | 5 | 0 | vf_test_6004924, vf_test_1002899, vf_test_8000234, vf_test_5000831, vf_test_4000159, vf_test_0000037 |
| low_quality | 1 | 0 | 0 | 1 | 0 | vf_test_6004924 |
| frozen | 0 | 0 | 0 | 0 | 0 | - |

## 4. 口径与局限

- n=10 仅作方向/工程验证；n_samples=3（分数取中位数），evidence_first=True；parse 失败样本数 0；无人工一致性/微调，结论需扩标复核。
- artifact_level 为反向维度（1=干净，5=严重伪影），聚合时需反向；prompt_alignment 作 T3.2 raw 是当前临时约定。
- 与 T2.1/T3.1 同一 evaluator 口径：12 帧均匀抽帧、max_side 480。

## 5. 原始产物

- 逐条 JSON：`results/reports/p1_vlm_dev10_qwen3vl8b.json`
- 代码：`videoqc/judge/vlm_judge.py`、`scripts/run_vlm_dev.py`
