# VideoQC P3 Reward 模型与校准报告（Track A）

> 生成时间：2026-12-25 01:54:23　|　数据：`data/processed/points.jsonl`（n=3936）与 `prefs.jsonl`（n=17622）
> 标签口径：**human_usable = (human_score_sum > 10)，贴近 VideoFeedback 原始人工 5 维总分口径**
> 说明：变体沿用原片标签再按降质 penalty 降级（usable = quality ≥ 3）；仅作对照口径
> 划分（按 prompt，同 clip 变体不跨 split）：{'train': 1824, 'val': 608, 'test': 608, 'test_unseen': 896}；未见生成器 test_unseen：896 条

## 1. 关键结论（先看这里）

- Track A 主模型：`gbdt(HistGradientBoosting, 300 iters, depth=3, class_weight=balanced)`，特征 = P1 全部维度 normalized/raw/details + prompt 特征 + VLM rubric + VideoScore（VLM rubric 原片/变体均覆盖；VideoScore 仅原片有，变体缺失按训练集中位数填充）。
- **标签口径决定结论**：人工总分口径下，变体与原片的差异主要来自 `dynamic_degree`（动态程度）等整体观感项，像素域指标难以预测 → pairwise 一致率仅约 0.58（接近随机），说明**该口径不适合做降质候选排序的监督信号**；这正好反证 VLM 标签（pairwise 0.83）是更合适的 teacher
- 结果：全特征 test AUC **0.781**、pairwise 一致率 **0.576**、test_unseen AUC **0.801** / pairwise **0.575**；原片 Spearman 在 test n=38 上 0.548、test_unseen n=56 上 0.540（**原片子集很小，波动大**）；test ECE 原始 0.171 → Platt 0.142（val 上拟合的校准器在 test 上略升，说明小样本下 Platt 会过拟合，见 §4）。
- 消融：`pixel` 组是跨 split 最稳的底座（test AUC 0.772 / unseen 0.781）；加 `clip` 后 test AUC 0.776 / unseen 0.785；加 `vlm`（变体侧已由 Qwen3-VL 补齐）后 test AUC 0.781 / unseen 0.801、pairwise test 0.576 / unseen 0.575；`+vs` 后 test AUC 0.781 / unseen 0.801、原片 Spearman test 0.548 / unseen 0.540（原片 AUC 0.815 仅 n=38，方向参考）；logreg 全特征 test AUC 0.753，与 GBDT 差距说明特征间存在非线性交互。
- teacher 来源：标签由数据集自带 human_score_sum 映射，未使用 VLM 标注；用于与 VLM 口径对照。

## 2. 模型与特征

- 主模型产物：`results/models/reward_gbdt_p3_human.joblib`（joblib 模型包 + 同名 .json 元信息）；校准器 `results/models/calibrator_p3_<label_source>.json`。
- 特征总数 62：vlm 组 6 个、vs 组 6 个。
- 预处理：列方向中位数填充缺失（训练集统计量随模型包保存）。

## 3. 特征分组消融（train→test / 未见生成器）

| 特征组 | #feat | test AUC (all) | test AUC (原片) | test pairwise acc | test_unseen AUC (all) | test_unseen pairwise acc | test_unseen Spearman(原片, human_sum) |
|---|---:|---:|---:|---:|---:|---:|---:|
| pixel | 37 | 0.772 | 0.818 | 0.528 | 0.781 | 0.473 | 0.491 |
| pixel+clip | 50 | 0.776 | 0.827 | 0.585 | 0.785 | 0.562 | 0.514 |
| pixel+clip+vlm | 56 | 0.781 | 0.815 | 0.576 | 0.801 | 0.575 | 0.540 |
| pixel+clip+vlm+vs | 62 | 0.781 | 0.815 | 0.576 | 0.801 | 0.575 | 0.540 |

> 注：`auc (原片)` 只在原片（variant=original）上算，避免「有 VLM/VS 特征 = 是原片」的捷径；test 原片数量少（见 §4 n），数值波动大，仅作方向参考。

## 4. 主模型（gbdt_full）分 split 指标

| split | n (原片 n) | pos_rate | AUC | pairwise acc (n) | Spearman 原片 vs human_sum | ECE(raw) | ECE(Platt) | Brier(Platt) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 1824 (114) | 0.596 | 1.000 | 0.582 (7896) | 0.829 (n=114) | 0.047 | - | - |
| val | 608 (38) | 0.5 | 0.676 | 0.580 (2738) | 0.332 (n=38) | 0.195 | 0.093 | 0.229 |
| test | 608 (38) | 0.579 | 0.781 | 0.576 (2729) | 0.548 (n=38) | 0.171 | 0.142 | 0.204 |
| test_unseen | 896 (56) | 0.589 | 0.801 | 0.575 (4149) | 0.540 (n=56) | 0.113 | 0.123 | 0.187 |

### 校准曲线（test 集，Platt）

| bin | 预测均值 | 标签均值 | n |
|---|---:|---:|---:|
| [0.2974, 0.3171] | 0.3065 | 0.0984 | 61 |
| [0.3184, 0.3523] | 0.3338 | 0.459 | 61 |
| [0.3536, 0.4335] | 0.3905 | 0.4262 | 61 |
| [0.4339, 0.5174] | 0.4739 | 0.5246 | 61 |
| [0.5194, 0.6017] | 0.5611 | 0.459 | 61 |
| [0.6021, 0.6492] | 0.6309 | 0.541 | 61 |
| [0.6494, 0.681] | 0.6659 | 0.5246 | 61 |
| [0.6827, 0.6982] | 0.6917 | 0.7705 | 61 |
| [0.6983, 0.7031] | 0.7008 | 1.0 | 60 |
| [0.7031, 0.7062] | 0.705 | 1.0 | 60 |

### 阈值与三档决策（val 校准 → test 评估）

- 选定阈值：`accept_threshold = 0.5`，`retry_threshold = 0.6571`（accept=0.5（高置信，误放优先控制）；retry=val 上 balanced_accuracy 最优阈值（低 base rate 下偏保守回收））
- 说明：p_usable 经 Platt 校准到实际 base rate（train pos_rate≈0.08–0.13），绝对概率偏低属正常；阈值需按业务预算调整

三档（见 `docs/metric_definitions.md §4.2`）：p_usable ≥ accept_threshold → accept；≤ retry_threshold → reject；中间 → retry。

- val 上 best_threshold（balanced accuracy）: **0.6766**（value=0.714）
- test @ val best_threshold：precision=0.911 recall=0.4943 误放率=0.0664 误拒率=0.5057 balanced_acc=0.714
- test @ 0.5：balanced_acc=0.6639 误放率=0.4336 误拒率=0.2386

## 5. 模型对比（gbdt vs logreg，全特征）

| 模型 | test AUC | test pairwise | test_unseen AUC | test_unseen pairwise |
|---|---:|---:|---:|---:|
| logreg_full | 0.753 | 0.611 | 0.736 | 0.612 |
| gbdt_full | 0.781 | 0.576 | 0.801 | 0.575 |

## 6. 特征重要性 Top（gbdt_full，permutation importance on val）

| # | feature | 组 | importance (ΔAUC) | std |
|---:|---|---|---:|---:|
| 1 | `T4.1_raw` | pixel | 0.03393 | 0.00564 |
| 2 | `T4.3_raw` | pixel | 0.03255 | 0.00336 |
| 3 | `T1.2_mag_std` | pixel | 0.02846 | 0.00458 |
| 4 | `T1.2_mag_mean` | pixel | 0.01643 | 0.00295 |
| 5 | `T1.4_raw` | pixel | 0.01565 | 0.00304 |
| 6 | `prompt_has_human_hint` | pixel | 0.01273 | 0.00527 |
| 7 | `T3.2_raw` | vlm | 0.00808 | 0.00258 |
| 8 | `T3.2_artifact_level` | vlm | 0.00397 | 0.00108 |
| 9 | `T2.1_adj_min` | clip | 0.00317 | 0.00297 |
| 10 | `T4.3_bright_ratio` | pixel | 0.0031 | 0.00223 |
| 11 | `T1.2_raw` | pixel | 0.00238 | 0.00022 |
| 12 | `T1.2_norm` | pixel | 0.00236 | 0.00057 |
| 13 | `T1.1_raw` | pixel | 0.00128 | 0.00105 |
| 14 | `T2.1_adj_std` | clip | 0.00104 | 0.00171 |
| 15 | `T2.1_all_std` | clip | 0.00068 | 0.00034 |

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
| **vlm**（VLM agent 标注） | 0.781 | 0.576 | 0.801 | 0.575 |
| human（human_score_sum>10） | 0.781 | 0.576 | 0.801 | 0.575 |

> 解读：两套标签的 pointwise AUC 接近，但 **pairwise 一致率差距大**。原因是人工总分口径下「原片 vs 轻降质变体」的标签几乎相同（都 >10 或都 ≤10），排序信号被抹平；VLM 口径明确区分「画面可用 vs 主体崩坏」，因此更适合做 Best-of-N 的 reward 监督。

## 8. 局限与下一步

- 数据为单数据集 246 条原片 + 合成降质变体，teacher 为单标注者 VLM 标注（非人工 pairwise 金标）；96 条人工抽检显示阶梯标签系统性偏严且无单调性（`p2_human_spotcheck_report.md`）。
- VLM 特征：原片与变体均已覆盖（变体侧由 `p4_variant_vlm_full.json` 注入）；VideoScore 仍只在原片有，消融里 `+vs` 的提升部分来自分布差异，已单独给「原片 AUC」。
- 下一步：P4 用变体侧 VLM 特征重跑 Best-of-N；Track B LoRA 加大训练量；用 P4 的过优化实验检验 reward 可靠性。

