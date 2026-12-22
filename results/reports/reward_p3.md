# VideoQC P3 Reward 模型与校准报告（Track A）

> 生成时间：2026-12-22 22:21:42　|　数据：`data/processed/points.jsonl`（n=960）与 `prefs.jsonl`（n=2852）
> 标签：`labels.teacher_usable`（**弱标签**：P2 阶梯 teacher，基于 VideoFeedback 人工总分 human_score_sum 映射 + 降质严重度扣分；**不是人工金标**）
> 划分（按 prompt，同 clip 变体不跨 split）：{'train': 448, 'val': 144, 'test': 160, 'test_unseen': 208}；未见生成器 test_unseen：208 条

## 1. 关键结论（先看这里）

- Track A 主模型：`gbdt(HistGradientBoosting, 300 iters, depth=3, class_weight=balanced)`，特征 = P1 全部维度 normalized/raw/details + prompt 特征 + VLM rubric + VideoScore（后两组仅原片有，变体缺失按训练集中位数填充）。
- **pointwise AUC 偏乐观**：pointwise 标签由 `human_score_sum` 阶梯生成，原片与变体的差异很多是像素域指标（flicker/frozen/sharpness）能直接区分的；因此 pointwise AUC 主要说明「模型能复原阶梯规则」，真正有价值的是 **pairwise 一致率**（变体间排序）与 **原片上与 human_score_sum 的 Spearman**。
- 结果：全特征 test AUC **0.866**、pairwise 一致率 **0.796**、test_unseen AUC **0.827** / pairwise **0.754**；原片 Spearman 在 test n=10 上 0.573、test_unseen n=13 上 0.707（**原片子集很小，波动大**）；test ECE 原始 0.041 → Platt 0.078（val 上拟合的校准器在 test 上略升，说明小样本下 Platt 会过拟合，见 §4）。
- 消融：`pixel` 组是跨 split 最稳的底座（test AUC 0.793 / unseen 0.739）；加 `clip` 后 test AUC 0.863 / unseen 0.770；加 `vlm` 只提 test（n=10，噪声大），`+vs` 才让 test_unseen 原片 Spearman 跳到 0.707（但 test 原片 AUC 1.000 仅 n=10，方向参考）；logreg 全特征 test AUC 0.693 明显弱于 GBDT，说明特征间存在非线性交互。
- VLM teacher（Qwen-VL pointwise/pairwise）未在本机运行：远程 GPU 主机 117.50.160.117 当前不可达（端口 23 超时，已确认），本机无 CUDA；`data/processed/points.jsonl` 的 VLM/VS 字段来自此前 3080Ti 已产出的 `p1_scores_full_all60.json`（仅原片），变体没有 VLM/VS。

## 2. 模型与特征

- 主模型产物：`results/models/reward_gbdt_p3.joblib`（joblib 模型包 + 同名 .json 元信息）；校准器 `results/models/calibrator_p3.json`。
- 特征总数 62：vlm 组 6 个、vs 组 6 个。
- 预处理：列方向中位数填充缺失（训练集统计量随模型包保存）。

## 3. 特征分组消融（train→test / 未见生成器）

| 特征组 | #feat | test AUC (all) | test AUC (原片) | test pairwise acc | test_unseen AUC (all) | test_unseen pairwise acc | test_unseen Spearman(原片, human_sum) |
|---|---:|---:|---:|---:|---:|---:|---:|
| pixel | 37 | 0.793 | 0.714 | 0.739 | 0.739 | 0.677 | 0.083 |
| pixel+clip | 50 | 0.863 | 0.667 | 0.764 | 0.770 | 0.757 | 0.141 |
| pixel+clip+vlm | 56 | 0.934 | 0.667 | 0.818 | 0.788 | 0.723 | -0.091 |
| pixel+clip+vlm+vs | 62 | 0.866 | 1.000 | 0.796 | 0.827 | 0.754 | 0.707 |

> 注：`auc (原片)` 只在原片（variant=original）上算，避免「有 VLM/VS 特征 = 是原片」的捷径；test 原片数量少（见 §4 n），数值波动大，仅作方向参考。

## 4. 主模型（gbdt_full）分 split 指标

| split | n (原片 n) | pos_rate | AUC | pairwise acc (n) | Spearman 原片 vs human_sum | ECE(raw) | ECE(Platt) | Brier(Platt) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 448 (28) | 0.078 | 1.000 | 0.803 (1198) | 0.851 (n=28) | 0.017 | - | - |
| val | 144 (9) | 0.125 | 0.874 | 0.758 (471) | 0.744 (n=9) | 0.060 | 0.049 | 0.072 |
| test | 160 (10) | 0.094 | 0.866 | 0.796 (504) | 0.573 (n=10) | 0.041 | 0.078 | 0.053 |
| test_unseen | 208 (13) | 0.144 | 0.827 | 0.754 (671) | 0.707 (n=13) | 0.066 | 0.053 | 0.087 |

### 校准曲线（test 集，Platt）

| bin | 预测均值 | 标签均值 | n |
|---|---:|---:|---:|
| [0.0585, 0.0586] | 0.0585 | 0.0 | 16 |
| [0.0586, 0.0589] | 0.0587 | 0.0 | 16 |
| [0.0589, 0.0593] | 0.0591 | 0.0 | 16 |
| [0.0594, 0.0597] | 0.0596 | 0.0 | 16 |
| [0.0598, 0.0611] | 0.0605 | 0.1875 | 16 |
| [0.0611, 0.0632] | 0.0619 | 0.0 | 16 |
| [0.0633, 0.0733] | 0.0674 | 0.0 | 16 |
| [0.0747, 0.096] | 0.0841 | 0.125 | 16 |
| [0.1019, 0.2187] | 0.1461 | 0.0625 | 16 |
| [0.2336, 0.9962] | 0.7232 | 0.5625 | 16 |

### 阈值与三档决策（val 校准 → test 评估）

- 选定阈值：`accept_threshold = 0.5`，`retry_threshold = 0.0755`（accept=0.5（高置信，误放优先控制）；retry=val 上 balanced_accuracy 最优阈值（低 base rate 下偏保守回收））
- 说明：p_usable 经 Platt 校准到实际 base rate（train pos_rate≈0.08–0.13），绝对概率偏低属正常；阈值需按业务预算调整

三档（见 `docs/metric_definitions.md §4.2`）：p_usable ≥ accept_threshold → accept；≤ retry_threshold → reject；中间 → retry。

- val 上 best_threshold（balanced accuracy）: **0.1959**（value=0.8057）
- test @ val best_threshold：precision=0.5556 recall=0.6667 误放率=0.0552 误拒率=0.3333 balanced_acc=0.8057
- test @ 0.5：balanced_acc=0.7563 误放率=0.0207 误拒率=0.4667

## 5. 模型对比（gbdt vs logreg，全特征）

| 模型 | test AUC | test pairwise | test_unseen AUC | test_unseen pairwise |
|---|---:|---:|---:|---:|
| logreg_full | 0.693 | 0.737 | 0.705 | 0.773 |
| gbdt_full | 0.866 | 0.796 | 0.827 | 0.754 |

## 6. 特征重要性 Top（gbdt_full，permutation importance on val）

| # | feature | 组 | importance (ΔAUC) | std |
|---:|---|---|---:|---:|
| 1 | `T1.2_mag_std` | pixel | 0.04092 | 0.00505 |
| 2 | `T4.3_bright_ratio` | pixel | 0.03228 | 0.01003 |
| 3 | `T4.1_raw` | pixel | 0.02937 | 0.01288 |
| 4 | `T4.2_raw` | pixel | 0.02628 | 0.0151 |
| 5 | `T2.1_adj_min` | clip | 0.01852 | 0.00615 |
| 6 | `vid_duration_s` | pixel | 0.01799 | 0.00749 |
| 7 | `T1.1_raw` | pixel | 0.01684 | 0.00905 |
| 8 | `T3.1_raw` | clip | 0.0134 | 0.00384 |
| 9 | `VS_FC` | vs | 0.01182 | 0.00302 |
| 10 | `VS_TVA` | vs | 0.01129 | 0.00391 |
| 11 | `T2.1_raw` | clip | 0.01014 | 0.00623 |
| 12 | `VS_VQ` | vs | 0.0075 | 0.00068 |
| 13 | `VS_mean` | vs | 0.00591 | 0.00138 |
| 14 | `T3.1_min` | clip | 0.00441 | 0.01366 |
| 15 | `T1.2_static_ratio` | pixel | 0.00379 | 0.00581 |

## 7. Track B（Qwen-VL LoRA）

- 状态：**pending**（Qwen-VL 2B/4-bit QLoRA 需 GPU（RTX 3080Ti 远程主机当前不可达；本机 macOS 无 CUDA 且未安装 torch/transformers/peft/bitsandbytes 于主环境））

## 8. 局限与下一步

- 数据为单数据集 60 条原片 + 合成降质变体，弱标签来自人工总分阶梯；缺少人工 pairwise 金标（P2 抽检清单已生成 `results/reports/p2_human_spotcheck_sheet.md`，待填写后回算一致率）。
- VLM/VS 特征只在原片存在，变体缺失 → 消融里 +vlm/+vs 的提升部分来自「是否为原片」的分布差异，已在表格中单独给「原片 AUC」。
- 下一步（需 GPU）：跑 `scripts/run_teacher_p2.py --backend vlm` 给变体补 VLM 标签；跑 Track B LoRA；用 P4 的过优化实验检验 reward 的可靠性。

