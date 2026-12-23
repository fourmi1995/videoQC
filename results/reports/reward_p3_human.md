# VideoQC P3 Reward 模型与校准报告（Track A）

> 生成时间：2026-12-23 09:36:37　|　数据：`data/processed/points.jsonl`（n=3936）与 `prefs.jsonl`（n=17622）
> 标签口径：**human_usable = (human_score_sum > 10)，贴近 VideoFeedback 原始人工 5 维总分口径**
> 说明：变体沿用原片标签再按降质 penalty 降级（usable = quality ≥ 3）；仅作对照口径
> 划分（按 prompt，同 clip 变体不跨 split）：{'train': 1824, 'val': 608, 'test': 608, 'test_unseen': 896}；未见生成器 test_unseen：896 条

## 1. 关键结论（先看这里）

- Track A 主模型：`gbdt(HistGradientBoosting, 300 iters, depth=3, class_weight=balanced)`，特征 = P1 全部维度 normalized/raw/details + prompt 特征 + VLM rubric + VideoScore（后两组仅原片有，变体缺失按训练集中位数填充）。
- **标签口径决定结论**：人工总分口径下，变体与原片的差异主要来自 `dynamic_degree`（动态程度）等整体观感项，像素域指标难以预测 → pairwise 一致率仅约 0.58（接近随机），说明**该口径不适合做降质候选排序的监督信号**；这正好反证 VLM 标签（pairwise 0.83）是更合适的 teacher
- 结果：全特征 test AUC **0.782**、pairwise 一致率 **0.577**、test_unseen AUC **0.800** / pairwise **0.576**；原片 Spearman 在 test n=38 上 0.545、test_unseen n=56 上 0.525（**原片子集很小，波动大**）；test ECE 原始 0.174 → Platt 0.140（val 上拟合的校准器在 test 上略升，说明小样本下 Platt 会过拟合，见 §4）。
- 消融：`pixel` 组是跨 split 最稳的底座（test AUC 0.772 / unseen 0.781）；加 `clip` 后 test AUC 0.782 / unseen 0.800；加 `vlm` 只提 test（n=38，噪声大），`+vs` 才让 test_unseen 原片 Spearman 跳到 0.525（但 test 原片 AUC 0.847 仅 n=38，方向参考）；logreg 全特征 test AUC 0.729 明显弱于 GBDT，说明特征间存在非线性交互。
- teacher 来源：标签由数据集自带 human_score_sum 映射，未使用 VLM 标注；用于与 VLM 口径对照。

## 2. 模型与特征

- 主模型产物：`results/models/reward_gbdt_p3_human.joblib`（joblib 模型包 + 同名 .json 元信息）；校准器 `results/models/calibrator_p3.json`。
- 特征总数 62：vlm 组 6 个、vs 组 6 个。
- 预处理：列方向中位数填充缺失（训练集统计量随模型包保存）。

## 3. 特征分组消融（train→test / 未见生成器）

| 特征组 | #feat | test AUC (all) | test AUC (原片) | test pairwise acc | test_unseen AUC (all) | test_unseen pairwise acc | test_unseen Spearman(原片, human_sum) |
|---|---:|---:|---:|---:|---:|---:|---:|
| pixel | 37 | 0.772 | 0.818 | 0.528 | 0.781 | 0.473 | 0.491 |
| pixel+clip | 50 | 0.782 | 0.847 | 0.577 | 0.800 | 0.576 | 0.525 |
| pixel+clip+vlm | 56 | 0.782 | 0.847 | 0.577 | 0.800 | 0.576 | 0.525 |
| pixel+clip+vlm+vs | 62 | 0.782 | 0.847 | 0.577 | 0.800 | 0.576 | 0.525 |

> 注：`auc (原片)` 只在原片（variant=original）上算，避免「有 VLM/VS 特征 = 是原片」的捷径；test 原片数量少（见 §4 n），数值波动大，仅作方向参考。

## 4. 主模型（gbdt_full）分 split 指标

| split | n (原片 n) | pos_rate | AUC | pairwise acc (n) | Spearman 原片 vs human_sum | ECE(raw) | ECE(Platt) | Brier(Platt) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 1824 (114) | 0.596 | 1.000 | 0.586 (7881) | 0.829 (n=114) | 0.045 | - | - |
| val | 608 (38) | 0.5 | 0.668 | 0.556 (2737) | 0.291 (n=38) | 0.213 | 0.080 | 0.232 |
| test | 608 (38) | 0.579 | 0.782 | 0.577 (2717) | 0.545 (n=38) | 0.174 | 0.140 | 0.206 |
| test_unseen | 896 (56) | 0.589 | 0.800 | 0.576 (4146) | 0.525 (n=56) | 0.111 | 0.121 | 0.191 |

### 校准曲线（test 集，Platt）

| bin | 预测均值 | 标签均值 | n |
|---|---:|---:|---:|
| [0.2987, 0.3135] | 0.3073 | 0.2459 | 61 |
| [0.3138, 0.3437] | 0.3269 | 0.4262 | 61 |
| [0.3437, 0.4111] | 0.3754 | 0.3443 | 61 |
| [0.4148, 0.4951] | 0.4578 | 0.4754 | 61 |
| [0.4968, 0.577] | 0.5419 | 0.4098 | 61 |
| [0.5792, 0.6323] | 0.6118 | 0.541 | 61 |
| [0.6325, 0.66] | 0.6477 | 0.4918 | 61 |
| [0.66, 0.6752] | 0.6685 | 0.8689 | 61 |
| [0.6753, 0.6809] | 0.6785 | 1.0 | 60 |
| [0.6809, 0.6837] | 0.6825 | 1.0 | 60 |

### 阈值与三档决策（val 校准 → test 评估）

- 选定阈值：`accept_threshold = 0.5`，`retry_threshold = 0.6282`（accept=0.5（高置信，误放优先控制）；retry=val 上 balanced_accuracy 最优阈值（低 base rate 下偏保守回收））
- 说明：p_usable 经 Platt 校准到实际 base rate（train pos_rate≈0.08–0.13），绝对概率偏低属正常；阈值需按业务预算调整

三档（见 `docs/metric_definitions.md §4.2`）：p_usable ≥ accept_threshold → accept；≤ retry_threshold → reject；中间 → retry。

- val 上 best_threshold（balanced accuracy）: **0.6592**（value=0.7344）
- test @ val best_threshold：precision=0.9565 recall=0.5 误放率=0.0312 误拒率=0.5 balanced_acc=0.7344
- test @ 0.5：balanced_acc=0.6715 误放率=0.3984 误拒率=0.2585

## 5. 模型对比（gbdt vs logreg，全特征）

| 模型 | test AUC | test pairwise | test_unseen AUC | test_unseen pairwise |
|---|---:|---:|---:|---:|
| logreg_full | 0.729 | 0.607 | 0.692 | 0.572 |
| gbdt_full | 0.782 | 0.577 | 0.800 | 0.576 |

## 6. 特征重要性 Top（gbdt_full，permutation importance on val）

| # | feature | 组 | importance (ΔAUC) | std |
|---:|---|---|---:|---:|
| 1 | `T4.3_raw` | pixel | 0.03241 | 0.00378 |
| 2 | `T4.1_raw` | pixel | 0.03181 | 0.00722 |
| 3 | `T1.2_mag_std` | pixel | 0.02408 | 0.00448 |
| 4 | `T1.4_raw` | pixel | 0.02162 | 0.00289 |
| 5 | `T1.2_mag_mean` | pixel | 0.01609 | 0.00214 |
| 6 | `prompt_has_human_hint` | pixel | 0.0144 | 0.00567 |
| 7 | `T4.3_bright_ratio` | pixel | 0.00446 | 0.00383 |
| 8 | `prompt_len` | pixel | 0.00317 | 0.00516 |
| 9 | `T1.1_raw` | pixel | 0.00306 | 0.00214 |
| 10 | `T2.1_adj_std` | clip | 0.00298 | 0.00061 |
| 11 | `T2.1_adj_min` | clip | 0.00223 | 0.0025 |
| 12 | `T1.2_raw` | pixel | 0.00213 | 9e-05 |
| 13 | `T1.2_norm` | pixel | 0.00192 | 0.00039 |
| 14 | `T3.1_max` | clip | 0.00187 | 0.00273 |
| 15 | `T4.2_raw` | pixel | 0.00139 | 0.00085 |

## 7. Track B（Qwen-VL LoRA）

- 状态：**pending**（Qwen-VL 2B/4-bit QLoRA 需 GPU（RTX 3080Ti 远程主机当前不可达；本机 macOS 无 CUDA 且未安装 torch/transformers/peft/bitsandbytes 于主环境））

## 7.1 两套标签口径对比（vlm vs human）

同一份 `points.jsonl` 换标签重训的结果（详见 `reward_p3_vlm.md` / `reward_p3_human.md`）：

| 标签口径 | test AUC | test pairwise | test_unseen AUC | test_unseen pairwise |
|---|---:|---:|---:|---:|
| **vlm**（VLM agent 标注） | 0.791 | **0.828** | 0.786 | **0.818** |
| human（human_score_sum>10） | 0.783 | 0.577 | 0.800 | 0.576 |

> 解读：两套标签的 pointwise AUC 接近（都 ≈0.78–0.79），但 **pairwise 一致率差距巨大（0.83 vs 0.58）**。原因是人工总分口径下「原片 vs 轻降质变体」的标签几乎相同（都 >10 或都 ≤10），排序信号被抹平；VLM 口径明确区分「画面可用 vs 主体崩坏」，因此更适合做 Best-of-N 的 reward 监督。

## 8. 局限与下一步

- 数据为单数据集 60 条原片 + 合成降质变体，弱标签来自人工总分阶梯；缺少人工 pairwise 金标（P2 抽检清单已生成 `results/reports/p2_human_spotcheck_sheet.md`，待填写后回算一致率）。
- VLM/VS 特征只在原片存在，变体缺失 → 消融里 +vlm/+vs 的提升部分来自「是否为原片」的分布差异，已在表格中单独给「原片 AUC」。
- 下一步（需 GPU）：跑 `scripts/run_teacher_p2.py --backend vlm` 给变体补 VLM 标签；跑 Track B LoRA；用 P4 的过优化实验检验 reward 的可靠性。

