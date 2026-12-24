# VideoQC P3 Reward 模型与校准报告（Track A）

> 生成时间：2026-12-25 01:53:58　|　数据：`data/processed/points.jsonl`（n=3936）与 `prefs.jsonl`（n=17622）
> 标签口径：**VLM agent 标注（本 agent 直接审阅每条视频的 4 帧 contact sheet 后打 verdict + 1–5 rubric）**
> 说明：原片 teacher_usable = (verdict == usable)，teacher_quality = round(rubric 综合分)；降质变体 quality = max(1, 原片 quality − penalty)、usable = quality ≥ 3
> 划分（按 prompt，同 clip 变体不跨 split）：{'train': 1824, 'val': 608, 'test': 608, 'test_unseen': 896}；未见生成器 test_unseen：896 条

## 1. 关键结论（先看这里）

- Track A 主模型：`gbdt(HistGradientBoosting, 300 iters, depth=3, class_weight=balanced)`，特征 = P1 全部维度 normalized/raw/details + prompt 特征 + VLM rubric + VideoScore（VLM rubric 原片/变体均覆盖；VideoScore 仅原片有，变体缺失按训练集中位数填充）。
- **标签口径决定结论**：VLM 标签按「画面可用性 + prompt 对齐」严格判定，与 VideoFeedback 的 5 维总分口径不同（实测 ρ=0.254、κ=0.237，见 `p2_vlm_annotation_report.md`）；因此 pointwise AUC 反映的是「模型能否复原 VLM 判定」，**pairwise 一致率与原片 Spearman 更有参考价值**
- 结果：全特征 test AUC **0.811**、pairwise 一致率 **0.853**、test_unseen AUC **0.805** / pairwise **0.845**；原片 Spearman 在 test n=38 上 0.087、test_unseen n=56 上 -0.001（**原片子集很小，波动大**）；test ECE 原始 0.116 → Platt 0.057（val 上拟合的校准器在 test 上略升，说明小样本下 Platt 会过拟合，见 §4）。
- 消融：`pixel` 组是跨 split 最稳的底座（test AUC 0.752 / unseen 0.720）；加 `clip` 后 test AUC 0.787 / unseen 0.780；加 `vlm`（变体侧已由 Qwen3-VL 补齐）后 test AUC 0.787 / unseen 0.780、pairwise test 0.824 / unseen 0.817；`+vs` 后 test AUC 0.811 / unseen 0.805、原片 Spearman test 0.087 / unseen -0.001（原片 AUC 0.446 仅 n=38，方向参考）；logreg 全特征 test AUC 0.738，与 GBDT 差距说明特征间存在非线性交互。
- teacher 来源：246 条原片的 teacher 标签来自本 agent 的抽帧标注（`data/processed/vlm_annotations.jsonl`），变体按降质阶梯派生；第三方 Qwen3-VL 的交叉验证见 `p2_teacher_crosscheck.md`。T3.2/VideoScore 特征来自 3080Ti 远程主机：原片 246/246 全覆盖（`p1_scores_all246.json`），变体侧 T3.2 由 `p4_variant_vlm_full.json` 注入（`scripts/inject_variant_vlm.py`）；VideoScore 仍只在原片有。

## 2. 模型与特征

- 主模型产物：`results/models/reward_gbdt_p3_vlm.joblib`（joblib 模型包 + 同名 .json 元信息）；校准器 `results/models/calibrator_p3_<label_source>.json`。
- 特征总数 62：vlm 组 6 个、vs 组 6 个。
- 预处理：列方向中位数填充缺失（训练集统计量随模型包保存）。

## 3. 特征分组消融（train→test / 未见生成器）

| 特征组 | #feat | test AUC (all) | test AUC (原片) | test pairwise acc | test_unseen AUC (all) | test_unseen pairwise acc | test_unseen Spearman(原片, human_sum) |
|---|---:|---:|---:|---:|---:|---:|---:|
| pixel | 37 | 0.752 | 0.338 | 0.773 | 0.720 | 0.758 | -0.412 |
| pixel+clip | 50 | 0.787 | 0.438 | 0.823 | 0.780 | 0.812 | -0.180 |
| pixel+clip+vlm | 56 | 0.787 | 0.458 | 0.824 | 0.780 | 0.817 | -0.210 |
| pixel+clip+vlm+vs | 62 | 0.811 | 0.446 | 0.853 | 0.805 | 0.845 | -0.001 |

> 注：`auc (原片)` 只在原片（variant=original）上算，避免「有 VLM/VS 特征 = 是原片」的捷径；test 原片数量少（见 §4 n），数值波动大，仅作方向参考。

## 4. 主模型（gbdt_full）分 split 指标

| split | n (原片 n) | pos_rate | AUC | pairwise acc (n) | Spearman 原片 vs human_sum | ECE(raw) | ECE(Platt) | Brier(Platt) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 1824 (114) | 0.245 | 0.983 | 0.896 (7951) | 0.314 (n=114) | 0.121 | - | - |
| val | 608 (38) | 0.265 | 0.866 | 0.853 (2751) | 0.500 (n=38) | 0.070 | 0.044 | 0.129 |
| test | 608 (38) | 0.252 | 0.811 | 0.853 (2746) | 0.087 (n=38) | 0.116 | 0.057 | 0.145 |
| test_unseen | 896 (56) | 0.27 | 0.805 | 0.845 (4160) | -0.001 (n=56) | 0.080 | 0.076 | 0.157 |

### 校准曲线（test 集，Platt）

| bin | 预测均值 | 标签均值 | n |
|---|---:|---:|---:|
| [0.049, 0.0505] | 0.0497 | 0.0 | 61 |
| [0.0506, 0.0566] | 0.0529 | 0.082 | 61 |
| [0.0567, 0.0675] | 0.0623 | 0.1311 | 61 |
| [0.0679, 0.0893] | 0.0762 | 0.0984 | 61 |
| [0.0895, 0.1358] | 0.1085 | 0.082 | 61 |
| [0.1386, 0.2033] | 0.1662 | 0.1803 | 61 |
| [0.2044, 0.4082] | 0.2806 | 0.2951 | 61 |
| [0.4098, 0.6201] | 0.5233 | 0.4098 | 61 |
| [0.6215, 0.7339] | 0.6843 | 0.5167 | 60 |
| [0.7348, 0.8447] | 0.7942 | 0.7333 | 60 |

### 阈值与三档决策（val 校准 → test 评估）

- 选定阈值：`accept_threshold = 0.5`，`retry_threshold = 0.3153`（accept=0.5（高置信，误放优先控制）；retry=val 上 balanced_accuracy 最优阈值（低 base rate 下偏保守回收））
- 说明：p_usable 经 Platt 校准到实际 base rate（train pos_rate≈0.08–0.13），绝对概率偏低属正常；阈值需按业务预算调整

三档（见 `docs/metric_definitions.md §4.2`）：p_usable ≥ accept_threshold → accept；≤ retry_threshold → reject；中间 → retry。

- val 上 best_threshold（balanced accuracy）: **0.1827**（value=0.7602）
- test @ val best_threshold：precision=0.4844 recall=0.8105 误放率=0.2901 误拒率=0.1895 balanced_acc=0.7602
- test @ 0.5：balanced_acc=0.7216 误放率=0.1516 误拒率=0.4052

## 5. 模型对比（gbdt vs logreg，全特征）

| 模型 | test AUC | test pairwise | test_unseen AUC | test_unseen pairwise |
|---|---:|---:|---:|---:|
| logreg_full | 0.738 | 0.839 | 0.798 | 0.836 |
| gbdt_full | 0.811 | 0.853 | 0.805 | 0.845 |

## 6. 特征重要性 Top（gbdt_full，permutation importance on val）

| # | feature | 组 | importance (ΔAUC) | std |
|---:|---|---|---:|---:|
| 1 | `T4.1_raw` | pixel | 0.08699 | 0.01232 |
| 2 | `T4.2_raw` | pixel | 0.06233 | 0.01731 |
| 3 | `vid_duration_s` | pixel | 0.04254 | 0.00431 |
| 4 | `T3.1_min` | clip | 0.00925 | 0.00182 |
| 5 | `T2.1_raw` | clip | 0.00914 | 0.00614 |
| 6 | `T1.1_raw` | pixel | 0.0089 | 0.00585 |
| 7 | `VS_mean` | vs | 0.00637 | 0.00074 |
| 8 | `T1.2_mag_mean` | pixel | 0.00574 | 0.00211 |
| 9 | `T3.1_raw` | clip | 0.00516 | 0.00088 |
| 10 | `T4.3_raw` | pixel | 0.00497 | 0.00174 |
| 11 | `T3.1_max` | clip | 0.00463 | 0.00208 |
| 12 | `T2.1_adj_min` | clip | 0.00357 | 0.00067 |
| 13 | `VS_VQ` | vs | 0.0031 | 0.00195 |
| 14 | `VS_TVA` | vs | 0.00255 | 0.00083 |
| 15 | `VS_DD` | vs | 0.00228 | 0.0011 |

## 7. Track B（Qwen3-VL 4-bit QLoRA）

- 模型：`/model/ModelScope/Qwen/Qwen3-VL-4B-Instruct`，4-bit nf4 + LoRA r=8，pairwise Bradley-Terry 目标，训练对 1200 条 × 1 epoch，梯度累积 4、lr=0.0001、每候选 8 帧
- 评估样本：test / test_unseen 原片共 94 条

| split | n | AUC（1–5 期望分作为正类分数） |
|---|---:|---:|
| test | 38 | 0.5958 |
| test_unseen | 56 | 0.6101 |

- 产物：adapter `results/models/vlm_lora_p3`，指标 `results/reports/reward_p3_lora.json`
- 对比 Track A（GBDT 全特征）：Track B 不依赖手工指标，直接读帧 + prompt；1 epoch / 1200 对的训练量远小于常规做法，主要用于验证「小 VLM 可在 12GB 卡上做 reward 微调」这条路线可行。

## 7.1 两套标签口径对比（vlm vs human）

同一份 `points.jsonl` 换标签重训的结果（详见 `reward_p3_vlm.md` / `reward_p3_human.md`）：

| 标签口径 | test AUC | test pairwise | test_unseen AUC | test_unseen pairwise |
|---|---:|---:|---:|---:|
| **vlm**（VLM agent 标注） | 0.811 | 0.853 | 0.805 | 0.845 |
| human（human_score_sum>10） | 0.776 | 0.585 | 0.785 | 0.562 |

> 解读：两套标签的 pointwise AUC 接近，但 **pairwise 一致率差距大**。原因是人工总分口径下「原片 vs 轻降质变体」的标签几乎相同（都 >10 或都 ≤10），排序信号被抹平；VLM 口径明确区分「画面可用 vs 主体崩坏」，因此更适合做 Best-of-N 的 reward 监督。

## 8. 局限与下一步

- 数据为单数据集 246 条原片 + 合成降质变体，teacher 为单标注者 VLM 标注（非人工 pairwise 金标）；96 条人工抽检显示阶梯标签系统性偏严且无单调性（`p2_human_spotcheck_report.md`）。
- VLM 特征：原片与变体均已覆盖（变体侧由 `p4_variant_vlm_full.json` 注入）；VideoScore 仍只在原片有，消融里 `+vs` 的提升部分来自分布差异，已单独给「原片 AUC」。
- 下一步：P4 用变体侧 VLM 特征重跑 Best-of-N；Track B LoRA 加大训练量；用 P4 的过优化实验检验 reward 可靠性。

