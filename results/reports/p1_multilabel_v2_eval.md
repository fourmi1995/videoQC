# dev10 多标签口径（v2）指标重算

> 真值：`data/processed/p0_human_init.jsonl` v2 标注；多标签集合 = **primary ∪ secondary**（`candidate` 不计入）。
> 已确认：`2000623=usable`、`6004924/4000159=bad`、`0000037=usable`；v2 复评由 `assistant_frame_review` 完成、其余 6 条待人工确认/二标，n=10 仅作方向验证。
> 标签分布（union）：`{'semantic_mismatch': 6, 'flicker': 2, 'low_quality': 3, 'subject_drift': 4}`；verdict：`{'usable': 5, 'bad': 5}`。

## 1. 每条 clip 的 v2 真值与分数

| clip | verdict | primary | secondary | union | candidate | rubric pa/sc/tq/art | T2.1 raw | T3.1 raw |
|---|---|---|---|---|---|---|---|---|
| 0000037 | usable | [] | ['semantic_mismatch'] | ['semantic_mismatch'] | [] | 3/5/5/2 | 0.9948 | 0.2664 |
| 1002899 | bad | ['subject_drift'] | ['flicker', 'low_quality', 'semantic_mismatch'] | ['flicker', 'low_quality', 'semantic_mismatch', 'subject_drift'] | [] | 2/1/2/4 | 0.9374 | 0.2804 |
| 2000623 | usable | [] | [] | [] | ['subject_drift'] | 3/5/4/2 | 0.9883 | 0.3253 |
| 4000159 | bad | ['semantic_mismatch'] | ['subject_drift'] | ['semantic_mismatch', 'subject_drift'] | [] | 1/3/4/3 | 0.9721 | 0.3248 |
| 4000524 | usable | [] | [] | [] | [] | 4/5/4/2 | 0.9793 | 0.3673 |
| 4003452 | usable | [] | [] | [] | ['semantic_mismatch'] | 3/5/4/2 | 0.9954 | 0.2626 |
| 5000831 | bad | ['semantic_mismatch'] | [] | ['semantic_mismatch'] | [] | 1/5/4/2 | 0.9965 | 0.2799 |
| 6004924 | bad | ['flicker', 'subject_drift'] | ['low_quality', 'semantic_mismatch'] | ['flicker', 'low_quality', 'semantic_mismatch', 'subject_drift'] | [] | 2/1/1/5 | 0.8427 | 0.2556 |
| 8000234 | bad | ['subject_drift'] | ['low_quality', 'semantic_mismatch'] | ['low_quality', 'semantic_mismatch', 'subject_drift'] | [] | 2/2/2/4 | 0.9559 | 0.2750 |
| 9000025 | usable | [] | [] | [] | [] | 5/5/5/2 | 0.9858 | 0.2535 |

## 2. CLIP 指标（T2.1 / T3.1）

### T2.1 `frame_frame_similarity`（越低越像 subject_drift）

| 评估口径 | 正样本 | 负样本 | AUC(lower) | 阈值 0.97 混淆 (TP/FP/FN/TN) |
|---|---|---|---|---|
| **union vs 全部负样本** | 4 (['1002899', '4000159', '6004924', '8000234']) | 6 | **1.0** | 3/0/1/6 |
| union vs usable | 4 | 5 | **1.0** | 3/0/1/5 |
| primary-only vs 全部（旧口径对照） | 3 | 7 | 1.0 | — |

- 正样本 raw：`[0.9374, 0.9721, 0.8427, 0.9559]`；负样本 raw 最小 `0.9793` → **v2 下完全分离（AUC=1.0）**。
- 现配置阈值 `0.97`：TP 3/4（漏 `4000159` raw 0.9721）；若暂用候选阈值 `0.976`：`TP/FP/FN/TN=4/0/0/6`（n=10 过拟合风险，仅建议）。

### T3.1 `clip_i`（更低 → semantic_mismatch）

| 评估口径 | 正样本 | 负样本 | AUC(lower) | 正样本 raw | 负样本 raw |
|---|---|---|---|---|---|
| **union** | 6 (['0000037', '1002899', '4000159', '5000831', '6004924', '8000234']) | 4 | **0.542** | [0.2664, 0.2804, 0.3248, 0.2799, 0.2556, 0.275] | [0.3253, 0.3673, 0.2626, 0.2535] |
| primary-only（旧口径） | 2 (['4000159', '5000831']) | 8 | **0.312** | [0.3248, 0.2799] | [0.2664, 0.2804, 0.3253, 0.3673, 0.2626, 0.2556, 0.275, 0.2535] |

- T3.1 在 union 口径下仍无法分离（`0000037` 为 usable+secondary semantic_mismatch，CLIP-I 未识别身份/动作语义；`4000159` raw 0.3248 高于部分负样本）。

## 3. VLM 标签级指标（union 口径）

### semantic_mismatch（union 正样本 6 条）

| 模型 | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-3B | 3 | 0 | 3 | 1.0 | 0.5 | 0.667 |
| Qwen3-VL-4B | 5 | 0 | 1 | 1.0 | 0.833 | 0.909 |
| Qwen3-VL-8B | 6 | 0 | 0 | 1.0 | 1.0 | 1.0 |

### subject_drift（union 正样本 4 条）

| 模型 | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-3B | 2 | 1 | 2 | 0.667 | 0.5 | 0.572 |
| Qwen3-VL-4B | 1 | 0 | 3 | 1.0 | 0.25 | 0.4 |
| Qwen3-VL-8B | 0 | 0 | 4 | None | 0.0 | 0.0 |

### flicker（union 正样本 2 条）

| 模型 | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-3B | 1 | 2 | 1 | 0.333 | 0.5 | 0.4 |
| Qwen3-VL-4B | 0 | 0 | 2 | None | 0.0 | 0.0 |
| Qwen3-VL-8B | 1 | 0 | 1 | 1.0 | 0.5 | 0.667 |

### low_quality（union 正样本 3 条）

| 模型 | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-3B | 0 | 0 | 3 | None | 0.0 | 0.0 |
| Qwen3-VL-4B | 3 | 7 | 0 | 0.3 | 1.0 | 0.462 |
| Qwen3-VL-8B | 1 | 0 | 2 | 1.0 | 0.333 | 0.5 |

### text_error（union 正样本 0 条）

| 模型 | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-3B | 0 | 0 | 0 | None | None | None |
| Qwen3-VL-4B | 0 | 1 | 0 | 0.0 | None | 0.0 |
| Qwen3-VL-8B | 0 | 1 | 0 | 0.0 | None | 0.0 |

### 旧口径（primary-only）对照：semantic_mismatch

| 模型 | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-3B | 1 | 2 | 1 | 0.333 | 0.5 | 0.4 |
| Qwen3-VL-4B | 2 | 3 | 0 | 0.4 | 1.0 | 0.571 |
| Qwen3-VL-8B | 2 | 4 | 0 | 0.333 | 1.0 | 0.5 |

### 标签集合一致性（union，5 类核心标签）

| 模型 | exact match (条/10) | mean Jaccard |
|---|---|---|
| Qwen2.5-VL-3B | 4/10 | 0.575 |
| Qwen3-VL-4B | 1/10 | 0.273 |
| Qwen3-VL-8B | 6/10 | 0.768 |

## 4. VLM 分数 AUC（union 口径）

| 模型 | subject_consistency → subject_drift (lower) | prompt_alignment → semantic_mismatch (lower) | temporal_quality → flicker (lower) | artifact_level → low_quality (higher) |
|---|---|---|---|---|
| Qwen2.5-VL-3B | 0.646 | 0.75 | 0.562 | 0.667 |
| Qwen3-VL-4B | 0.75 | 0.875 | 1.0 | 0.333 |
| Qwen3-VL-8B | 0.625 | 1.0 | 1.0 | 0.667 |
| *人工 v2 rubric 分（上界参考）* | 1.0 | 0.958 | 0.969 | 1.0 |

## 5. 关键结论

1. **subject_drift：T2.1 CLIP 帧间相似度在 v2 多标签口径下完美分离**（AUC=1.0；4 条正样本 raw 0.8427–0.9721 vs 6 条负样本 0.9793–0.9965；vs usable 5 条同样 1.0）。旧口径 AUC 0.875 的主因是把 `2000623` 当正样本（实际复核为 usable）、把 `4000159` 当负样本；v2 修正后标签与 CLIP 信号一致。现阈值 0.97 漏 `4000159`（raw 0.9721），候选阈值 0.976 可达 TP4/FP0。
2. **semantic_mismatch：多标签口径把 6 条都算正样本（含 usable `0000037` 的次要问题）后，Qwen3-VL-8B 标签级 P/R=1.0（6/6 且 0 FP）**；Qwen3-VL-4B P=1.0/R=0.833（漏 `0000037`）；Qwen2.5-VL-3B P=1.0/R=0.5（漏 `1002899/8000234/5000831`）。旧 primary-only 口径下 4B 的 3 条（8B 的 4 条）FP 实际都是 union 正样本，说明此前“语义对齐只能当特征”的判断偏保守；Qwen3-8B 的语义标签已可直接做 dev10 分类，但 n=10 仍需扩标复核。
3. **subject_drift 仍是 VLM 短板**：分数 AUC 最高为 Qwen3-VL-4B 0.750（Qwen2.5 3B 0.646、Qwen3 8B 0.625）；标签 F1 最高为 Qwen2.5 3B（TP2/FP1/FN2，F1 0.571），8B 0/4 召回。与上一轮结论一致：主体漂移交给 T2.1，VLM 不用来当主体门禁。
4. **flicker / low_quality**：flicker 的 temporal_quality 分数 AUC：Qwen3 4B/8B = 1.0、Qwen2.5 3B = 0.563；标签级 8B TP1/FP0/FN1（漏 `1002899`，其 tq=4）。low_quality：4B 全标（TP3/FP7/F1 0.462）、8B 只标 `6004924`（TP1/FP0/FN2）。`text_error` 真值 0 条，4B/8B 都在 `6004924` 误报（图库水印）→ 需在 VLM prompt 中明确水印不计。
5. **口径提醒**：`candidate` 不计入任何指标；n=10 且 6 条 v2 复评待人工确认/二标，AUC 与阈值仅作方向；`p1_vlm_dev10*.{md,json}` 等历史报告仍为 v1 标签口径，后续引用以本报告为准。

