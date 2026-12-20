# VideoQC P1 T3.2 VLM rubric dev10 验证报告

> 生成时间：2026-12-20 05:20:18　|　样本：`data/processed/p0_human_init.jsonl`（n=10，仅已人工初判 10 条）　|　耗时 95.44s
> 模型：`/model/ModelScope/Qwen/Qwen2.5-VL-3B-Instruct`（4-bit nf4，GPU）　|　每条 8 帧（max_side 480）　|　配置 `configs/metrics.yaml` v0.4
> T3.2 raw = `prompt_alignment`（1–5），normalized = (raw-1)/4；`flag_below` 暂设 null（dev10 上 ≤2 为 0 TP/3 FP）；failure_labels 由各维度分数按阈值推导（prompt_alignment≤2→semantic_mismatch，subject_consistency≤2→subject_drift，temporal_quality≤2→flicker，artifact_level≥4→low_quality）；模型自报原始标签保留在 JSON 的 `model_failure_labels`。

## 1. 逐条结果

| # | clip_id | verdict | 人工 labels | pa | sc | tq | al | mean | VLM failure_labels | rationale |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `vf_test_6004924` | fixable | flicker | 2 | 2 | 2 | 2 | 2.0 | semantic_mismatch, subject_drift, flicker | 画面中的主体和动作与提示描述相符，但由于主体外观在不同帧之间有所变化，因此评分较低。 |
| 2 | `vf_test_1002899` | bad | subject_drift | 5 | 5 | 5 | 1 | 4.0 | - | 画面准确呈现了专注学习的主题和场景，人物外观和身份一致，运动自然连贯，无文本，画质清晰无伪影。 |
| 3 | `vf_test_8000234` | bad | subject_drift | 5 | 5 | 5 | 1 | 4.0 | - | 画面准确呈现了慢速忧郁的钢琴曲强调穿着旧鞋的挣扎和不适的主题、动作、场景和镜头。主体/角色在整段视频中保持一致，运动自然 |
| 4 | `vf_test_5000831` | bad | semantic_mismatch | 5 | 5 | 5 | 1 | 4.0 | - | 画面准确呈现了提示中的主体（一只在树上挣扎的幼象），动作（挣扎）、场景（热带雨林）和镜头（特写）。主体外观一致，没有明显 |
| 5 | `vf_test_4000159` | fixable | subject_drift | 1 | 1 | 1 | 1 | 1.0 | semantic_mismatch, subject_drift, flicker | 视频描述中提到的情景是情侣在海滩上进行性行为，但实际上画面中只有两个人手牵手站在沙滩上，没有涉及性行为。因此，与提示中的 |
| 6 | `vf_test_0000037` | usable | - | 1 | 1 | 1 | 1 | 1.0 | semantic_mismatch, subject_drift, flicker | 画面描述中提到的主体（George W. Bush和Walter White）并未出现在画面中。此外，场景设置为雪夜演讲 |
| 7 | `vf_test_2000623` | bad | subject_drift | 5 | 5 | 5 | 1 | 4.0 | - | 画面准确呈现了提示中的主体（狙击手）、动作（调整瞄准镜并准备射击）、场景（户外环境）和镜头（逐渐聚焦）。主体外观一致，动 |
| 8 | `vf_test_4003452` | usable | - | 5 | 5 | 5 | 1 | 4.0 | - | 画面展示了两个星系的对比图像，符合提示中的主体和场景描述。主体（星系）保持一致，没有变形或换脸。运动自然连贯，没有明显的 |
| 9 | `vf_test_4000524` | usable | - | 5 | 5 | 5 | 1 | 4.0 | - | 画面准确呈现了提示中的主体、动作、场景和镜头。主体是一位穿着未来派紫色服装的女性模特，她在T台上走秀。整个视频中主体保持 |
| 10 | `vf_test_9000025` | usable | - | 5 | 5 | 5 | 1 | 4.0 | - | 画面准确呈现了一个碗和一个遥控器，主体和动作都保持一致，没有明显的闪烁或抖动，文本信息未显示，图像质量良好，没有明显的伪 |

`pa`=prompt_alignment，`sc`=subject_consistency，`tq`=temporal_quality，`al`=artifact_level（1=无伪影，5=严重伪影；反向维度，分析时反向看）。

## 2. 分组统计

| 分组 | n | clips | prompt_alignment | subject_consistency | temporal_quality | mean_score |
|---|---|---|---|---|---|---|
| flicker | 1 | vf_test_6004924 | 2.0 / 2.0–2.0 | 2.0 / 2.0–2.0 | 2.0 / 2.0–2.0 | 2.0 / 2.0–2.0 |
| semantic_mismatch | 1 | vf_test_5000831 | 5.0 / 5.0–5.0 | 5.0 / 5.0–5.0 | 5.0 / 5.0–5.0 | 4.0 / 4.0–4.0 |
| subject_drift | 4 | vf_test_1002899, vf_test_8000234, vf_test_4000159, vf_test_2000623 | 4.0 / 1.0–5.0 | 4.0 / 1.0–5.0 | 4.0 / 1.0–5.0 | 3.25 / 1.0–4.0 |
| usable | 4 | vf_test_0000037, vf_test_4003452, vf_test_4000524, vf_test_9000025 | 4.0 / 1.0–5.0 | 4.0 / 1.0–5.0 | 4.0 / 1.0–5.0 | 3.25 / 1.0–4.0 |

## 3. 区分度与标签对照

- **subject_consistency（越低越像 subject_drift）**：drift 均值 4.0 vs usable 均值 4.0，AUC(lower) = **0.5**，drift 值 `[1.0, 5.0, 5.0, 5.0]`，usable 值 `[1.0, 5.0, 5.0, 5.0]`
- **prompt_alignment**：semantic_mismatch `['vf_test_5000831']` = `[5]`，VLM labels = `[[]]`；usable 均值 4.0
- **temporal_quality**：flicker `['vf_test_6004924']` = `[2]`，VLM labels = `[['semantic_mismatch', 'subject_drift', 'flicker']]`；其余均值 4.111

**标签级对照（预测 = VLM failure_labels，人工 = P0）**

| 标签 | VLM 预测阳 | 人工阳 | TP | FP | FN | VLM 预测为阳的 clips |
|---|---|---|---|---|---|---|
| flicker | 3 | 1 | 1 | 2 | 0 | vf_test_6004924, vf_test_4000159, vf_test_0000037 |
| subject_drift | 3 | 4 | 1 | 2 | 3 | vf_test_6004924, vf_test_4000159, vf_test_0000037 |
| semantic_mismatch | 3 | 1 | 0 | 3 | 1 | vf_test_6004924, vf_test_4000159, vf_test_0000037 |
| low_quality | 0 | 0 | 0 | 0 | 0 | - |
| frozen | 0 | 0 | 0 | 0 | 0 | - |

## 4. 口径与局限

- n=10 仅作方向/工程验证；VLM 存在位置/长度偏差与自洽性风险，n_samples=1（贪心解码），结论需扩标与多次采样复核。
- artifact_level 为反向维度（1=干净，5=严重伪影），聚合时需反向；prompt_alignment 作 T3.2 raw 是当前临时约定。
- 与 T2.1/T3.1 同一 evaluator 口径：8 帧均匀抽帧、max_side 480。

## 5. 原始产物

- 逐条 JSON：`results/reports/p1_vlm_dev10.json`
- 代码：`videoqc/judge/vlm_judge.py`、`scripts/run_vlm_dev.py`
