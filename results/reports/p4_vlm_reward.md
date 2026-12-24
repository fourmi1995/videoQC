# P4 补充实验：VLM-as-reward vs 训练好的 GBDT reward

> 生成时间：2026-12-24　|　完整打分候选池：**246 clips × 16 候选**（split：test, test_unseen, train, val，共 3936 条候选被 Qwen3-VL 打过分）
> 目的：不训练任何模型、直接拿 VLM rubric 综合分当 reward，能否替代 P3 GBDT？

## 1. 分数与真实质量的相关性（16 候选池内，3936 条候选）

| 分数 | Spearman ρ（vs `teacher_quality`） | p |
|---|---:|---:|
| vlm_vs_teacher_quality | **0.1831** | 0.0 |
| gbdt_reward_vs_teacher_quality | **0.6262** | 0.0 |
| vlm_vs_gbdt_reward | **0.2** | 0.0 |

## 2. Best-of-N：VLM 选择器 vs GBDT reward

| N | random | vlm | reward | oracle |
|---:|---:|---:|---:|---:|
| 1 | 1.7799 | 1.7799 | 1.7799 | 1.7799 |
| 2 | 1.7737 | 1.8092 | 2.1696 | 2.2569 |
| 4 | 1.7754 | 1.7832 | 2.5715 | 2.7632 |
| 8 | 1.7786 | 1.7032 | 2.9391 | 3.1826 |
| 16 | 1.7927 | 1.6504 | 3.2398 | 3.6829 |

usable 率：

| N | random | vlm | reward | oracle |
|---:|---:|---:|---:|---:|
| 1 | 0.2545 | 0.2545 | 0.2545 | 0.2545 |
| 2 | 0.2553 | 0.2679 | 0.414 | 0.4352 |
| 4 | 0.2544 | 0.2578 | 0.5818 | 0.6338 |
| 8 | 0.2539 | 0.2282 | 0.7032 | 0.7501 |
| 16 | 0.2439 | 0.1911 | 0.7642 | 0.7724 |

## 3. 各变体的 VLM 均分 vs 真实质量

| 变体 | n | VLM 综合分均值 | teacher_quality 均值 |
|---|---:|---:|---:|
| frozen_030 | 246 | 3.339 | 2.695 |
| frozen_050 | 246 | 3.307 | 1.854 |
| frozen_070 | 246 | 3.332 | 1.11 |
| low_res_015 | 246 | 3.349 | 1.11 |
| low_res_025 | 246 | 3.333 | 1.854 |
| low_res_050 | 246 | 3.393 | 2.695 |
| noise_10 | 246 | 3.345 | 2.695 |
| noise_20 | 246 | 3.343 | 1.0 |
| noise_30 | 246 | 3.384 | 1.0 |
| noise_40 | 246 | 3.414 | 1.0 |
| original | 246 | 3.394 | 3.683 |
| shuffle_adj | 246 | 3.361 | 1.11 |
| shuffle_rnd1 | 246 | 3.381 | 1.11 |
| truncate_050 | 246 | 3.332 | 1.854 |
| truncate_075 | 246 | 3.329 | 2.695 |
| wrong_prompt | 246 | 2.538 | 1.0 |

## 4. 解读

- vlm 策略 = 直接用 Qwen3-VL rubric 综合分（prompt_alignment/subject_consistency/temporal_quality 均值×0.75 + (6-artifact)×0.25）argmax；
- reward 策略 = P3 GBDT p_usable argmax（需要训练 + 62 维特征）；
- 两策略的可比前提：同一批 clip、同一 16 候选池、同一真实质量口径。
