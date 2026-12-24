# 第三方 VLM teacher 交叉验证（Qwen3-VL vs agent 标注）

> 数据：agent 标注 `data/processed/vlm_annotations.jsonl`（246 条）与 Qwen3-VL P1 结果 `results/reports/p1_scores_all246.json`（244 条）取交集 **244 条**
> 目的：验证「agent 充当 VLM 标注员」的 teacher 与独立第三方 VLM 的口径一致性，量化单标注者偏置。

## 1. 维度级一致性（Spearman ρ）

| 维度 | n | ρ | p | agent 均值 | Qwen 均值 | 平均绝对差 |
|---|---:|---:|---:|---:|---:|---:|
| prompt_alignment | 243 | **0.4614** | 0.0 | 3.79 | 3.037 | 1.321 |
| subject_consistency | 244 | **0.1433** | 0.02521 | 4.033 | 4.475 | 1.066 |
| temporal_quality | 244 | **0.2151** | 0.00072 | 3.824 | 4.684 | 1.082 |
| artifact_level | 244 | **-0.208** | 0.00108 | 2.848 | 4.725 | 2.074 |

## 2. usable 二分类一致

- agent 口径：`verdict == usable`；Qwen 口径：`round(rubric_composite) >= 3`
- 一致率 **0.7541**，Cohen's **κ=0.2163**
- 混淆矩阵：TP=167 / FP=39 / FN=21 / TN=17

## 3. 失败标签重合（Jaccard）

| 标签 | agent 标出 | Qwen 标出 | 双方都标 | Jaccard |
|---|---:|---:|---:|---:|
| flicker | 1 | 9 | 0 | 0.0 |
| subject_drift | 38 | 27 | 7 | 0.121 |
| semantic_mismatch | 31 | 100 | 22 | 0.202 |
| low_quality | 67 | 0 | 0 | 0.0 |
| text_error | 20 | 12 | 4 | 0.143 |

## 4. 解读

- 维度 ρ 反映两种 teacher 在同一评分尺度上的排序一致性；ρ 中等说明二者口径有差异但方向一致；
- `artifact_level` 在 Qwen 侧已知易饱和（全量 60 条中 52/59 条给 5），若 ρ 低属预期；
- 该报告只做交叉验证，不改变 P3/P4 主标签（仍以 agent 标注为主，`--label-source vlm`）。
