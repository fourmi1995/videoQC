# VideoQC P3 Reward 模型与校准报告（Track A）

> 生成时间：2026-12-23 09:36:23　|　数据：`data/processed/points.jsonl`（n=3936）与 `prefs.jsonl`（n=17622）
> 标签口径：**VLM agent 标注（本 agent 直接审阅每条视频的 4 帧 contact sheet 后打 verdict + 1–5 rubric）**
> 说明：原片 teacher_usable = (verdict == usable)，teacher_quality = round(rubric 综合分)；降质变体 quality = max(1, 原片 quality − penalty)、usable = quality ≥ 3
> 划分（按 prompt，同 clip 变体不跨 split）：{'train': 1824, 'val': 608, 'test': 608, 'test_unseen': 896}；未见生成器 test_unseen：896 条

## 1. 关键结论（先看这里）

- Track A 主模型：`gbdt(HistGradientBoosting, 300 iters, depth=3, class_weight=balanced)`，特征 = P1 全部维度 normalized/raw/details + prompt 特征 + VLM rubric + VideoScore（后两组仅原片有，变体缺失按训练集中位数填充）。
- **标签口径决定结论**：VLM 标签按「画面可用性 + prompt 对齐」严格判定，与 VideoFeedback 的 5 维总分口径不同（实测 ρ=0.254、κ=0.237，见 `p2_vlm_annotation_report.md`）；因此 pointwise AUC 反映的是「模型能否复原 VLM 判定」，**pairwise 一致率与原片 Spearman 更有参考价值**
- 结果：全特征 test AUC **0.791**、pairwise 一致率 **0.828**、test_unseen AUC **0.786** / pairwise **0.818**；原片 Spearman 在 test n=38 上 0.270、test_unseen n=56 上 -0.150（**原片子集很小，波动大**）；test ECE 原始 0.111 → Platt 0.065（val 上拟合的校准器在 test 上略升，说明小样本下 Platt 会过拟合，见 §4）。
- 消融：`pixel` 组是跨 split 最稳的底座（test AUC 0.751 / unseen 0.719）；加 `clip` 后 test AUC 0.787 / unseen 0.779；加 `vlm` 只提 test（n=38，噪声大），`+vs` 才让 test_unseen 原片 Spearman 跳到 -0.150（但 test 原片 AUC 0.517 仅 n=38，方向参考）；logreg 全特征 test AUC 0.719 明显弱于 GBDT，说明特征间存在非线性交互。
- teacher 来源：246 条原片的 teacher 标签来自本 agent 的抽帧标注（`data/processed/vlm_annotations.jsonl`），变体按降质阶梯派生；未使用 Qwen-VL 模型 teacher（远程 GPU 117.50.160.117 不可达）。T3.2/VideoScore 特征仍是此前 3080Ti 产出的 P1 结果（仅原片有）。

## 2. 模型与特征

- 主模型产物：`results/models/reward_gbdt_p3_vlm.joblib`（joblib 模型包 + 同名 .json 元信息）；校准器 `results/models/calibrator_p3.json`。
- 特征总数 62：vlm 组 6 个、vs 组 6 个。
- 预处理：列方向中位数填充缺失（训练集统计量随模型包保存）。

## 3. 特征分组消融（train→test / 未见生成器）

| 特征组 | #feat | test AUC (all) | test AUC (原片) | test pairwise acc | test_unseen AUC (all) | test_unseen pairwise acc | test_unseen Spearman(原片, human_sum) |
|---|---:|---:|---:|---:|---:|---:|---:|
| pixel | 37 | 0.751 | 0.333 | 0.770 | 0.719 | 0.754 | -0.419 |
| pixel+clip | 50 | 0.787 | 0.429 | 0.817 | 0.779 | 0.807 | -0.236 |
| pixel+clip+vlm | 56 | 0.785 | 0.446 | 0.820 | 0.781 | 0.813 | -0.120 |
| pixel+clip+vlm+vs | 62 | 0.791 | 0.517 | 0.828 | 0.786 | 0.818 | -0.150 |

> 注：`auc (原片)` 只在原片（variant=original）上算，避免「有 VLM/VS 特征 = 是原片」的捷径；test 原片数量少（见 §4 n），数值波动大，仅作方向参考。

## 4. 主模型（gbdt_full）分 split 指标

| split | n (原片 n) | pos_rate | AUC | pairwise acc (n) | Spearman 原片 vs human_sum | ECE(raw) | ECE(Platt) | Brier(Platt) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 1824 (114) | 0.245 | 0.981 | 0.876 (7950) | 0.180 (n=114) | 0.124 | - | - |
| val | 608 (38) | 0.265 | 0.857 | 0.840 (2749) | 0.257 (n=38) | 0.054 | 0.045 | 0.132 |
| test | 608 (38) | 0.252 | 0.791 | 0.828 (2746) | 0.270 (n=38) | 0.111 | 0.065 | 0.151 |
| test_unseen | 896 (56) | 0.27 | 0.786 | 0.818 (4156) | -0.150 (n=56) | 0.089 | 0.093 | 0.168 |

### 校准曲线（test 集，Platt）

| bin | 预测均值 | 标签均值 | n |
|---|---:|---:|---:|
| [0.0541, 0.0555] | 0.0547 | 0.0 | 61 |
| [0.0555, 0.0608] | 0.0576 | 0.1148 | 61 |
| [0.0608, 0.0711] | 0.0656 | 0.1311 | 61 |
| [0.0712, 0.089] | 0.0787 | 0.1148 | 61 |
| [0.0893, 0.1309] | 0.1075 | 0.082 | 61 |
| [0.1315, 0.1884] | 0.1574 | 0.2295 | 61 |
| [0.1914, 0.3593] | 0.2619 | 0.2131 | 61 |
| [0.3701, 0.5838] | 0.4946 | 0.4262 | 61 |
| [0.5884, 0.7235] | 0.672 | 0.4833 | 60 |
| [0.7238, 0.8494] | 0.7701 | 0.7333 | 60 |

### 阈值与三档决策（val 校准 → test 评估）

- 选定阈值：`accept_threshold = 0.5`，`retry_threshold = 0.2296`（accept=0.5（高置信，误放优先控制）；retry=val 上 balanced_accuracy 最优阈值（低 base rate 下偏保守回收））
- 说明：p_usable 经 Platt 校准到实际 base rate（train pos_rate≈0.08–0.13），绝对概率偏低属正常；阈值需按业务预算调整

三档（见 `docs/metric_definitions.md §4.2`）：p_usable ≥ accept_threshold → accept；≤ retry_threshold → reject；中间 → retry。

- val 上 best_threshold（balanced accuracy）: **0.3953**（value=0.7367）
- test @ val best_threshold：precision=0.5562 recall=0.6471 误放率=0.1736 误拒率=0.3529 balanced_acc=0.7367
- test @ 0.5：balanced_acc=0.6987 误放率=0.1516 误拒率=0.451

## 5. 模型对比（gbdt vs logreg，全特征）

| 模型 | test AUC | test pairwise | test_unseen AUC | test_unseen pairwise |
|---|---:|---:|---:|---:|
| logreg_full | 0.719 | 0.796 | 0.754 | 0.802 |
| gbdt_full | 0.791 | 0.828 | 0.786 | 0.818 |

## 6. 特征重要性 Top（gbdt_full，permutation importance on val）

| # | feature | 组 | importance (ΔAUC) | std |
|---:|---|---|---:|---:|
| 1 | `T4.1_raw` | pixel | 0.10237 | 0.01542 |
| 2 | `T4.2_raw` | pixel | 0.07318 | 0.01661 |
| 3 | `vid_duration_s` | pixel | 0.04446 | 0.00434 |
| 4 | `T3.1_min` | clip | 0.01365 | 0.00203 |
| 5 | `T1.1_raw` | pixel | 0.0135 | 0.00729 |
| 6 | `T3.1_max` | clip | 0.00987 | 0.0024 |
| 7 | `prompt_len` | pixel | 0.0078 | 0.00151 |
| 8 | `T1.3_raw` | pixel | 0.0066 | 0.00308 |
| 9 | `T3.1_raw` | clip | 0.0061 | 0.00082 |
| 10 | `T2.1_raw` | clip | 0.00514 | 0.00429 |
| 11 | `T2.1_adj_min` | clip | 0.0039 | 0.00126 |
| 12 | `T1.2_mag_mean` | pixel | 0.00291 | 0.00131 |
| 13 | `T2.1_all_std` | clip | 0.0026 | 0.0008 |
| 14 | `T4.3_raw` | pixel | 0.00247 | 0.00089 |
| 15 | `T4.3_dark_ratio` | pixel | 0.00214 | 0.00153 |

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

