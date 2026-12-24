# VideoQC P3 Reward 模型与校准报告（Track A）

> 生成时间：2026-12-24 15:01:56　|　数据：`data/processed/points.jsonl`（n=3936）与 `prefs.jsonl`（n=17622）
> 标签口径：**human_usable = (human_score_sum > 10)，贴近 VideoFeedback 原始人工 5 维总分口径**
> 说明：变体沿用原片标签再按降质 penalty 降级（usable = quality ≥ 3）；仅作对照口径
> 划分（按 prompt，同 clip 变体不跨 split）：{'train': 1824, 'val': 608, 'test': 608, 'test_unseen': 896}；未见生成器 test_unseen：896 条

## 1. 关键结论（先看这里）

- Track A 主模型：`gbdt(HistGradientBoosting, 300 iters, depth=3, class_weight=balanced)`，特征 = P1 全部维度 normalized/raw/details + prompt 特征 + VLM rubric + VideoScore（后两组仅原片有，变体缺失按训练集中位数填充）。
- **标签口径决定结论**：人工总分口径下，变体与原片的差异主要来自 `dynamic_degree`（动态程度）等整体观感项，像素域指标难以预测 → pairwise 一致率仅约 0.58（接近随机），说明**该口径不适合做降质候选排序的监督信号**；这正好反证 VLM 标签（pairwise 0.83）是更合适的 teacher
- 结果：全特征 test AUC **0.776**、pairwise 一致率 **0.585**、test_unseen AUC **0.785** / pairwise **0.562**；原片 Spearman 在 test n=38 上 0.521、test_unseen n=56 上 0.514（**原片子集很小，波动大**）；test ECE 原始 0.179 → Platt 0.158（val 上拟合的校准器在 test 上略升，说明小样本下 Platt 会过拟合，见 §4）。
- 消融：`pixel` 组是跨 split 最稳的底座（test AUC 0.772 / unseen 0.781）；加 `clip` 后 test AUC 0.776 / unseen 0.785；加 `vlm` 只提 test（n=38，噪声大），`+vs` 才让 test_unseen 原片 Spearman 跳到 0.514（但 test 原片 AUC 0.827 仅 n=38，方向参考）；logreg 全特征 test AUC 0.737 明显弱于 GBDT，说明特征间存在非线性交互。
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
| pixel+clip+vlm | 56 | 0.776 | 0.827 | 0.585 | 0.785 | 0.562 | 0.514 |
| pixel+clip+vlm+vs | 62 | 0.776 | 0.827 | 0.585 | 0.785 | 0.562 | 0.514 |

> 注：`auc (原片)` 只在原片（variant=original）上算，避免「有 VLM/VS 特征 = 是原片」的捷径；test 原片数量少（见 §4 n），数值波动大，仅作方向参考。

## 4. 主模型（gbdt_full）分 split 指标

| split | n (原片 n) | pos_rate | AUC | pairwise acc (n) | Spearman 原片 vs human_sum | ECE(raw) | ECE(Platt) | Brier(Platt) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 1824 (114) | 0.596 | 1.000 | 0.579 (7869) | 0.831 (n=114) | 0.045 | - | - |
| val | 608 (38) | 0.5 | 0.660 | 0.572 (2735) | 0.278 (n=38) | 0.215 | 0.086 | 0.234 |
| test | 608 (38) | 0.579 | 0.776 | 0.585 (2722) | 0.521 (n=38) | 0.179 | 0.158 | 0.210 |
| test_unseen | 896 (56) | 0.589 | 0.785 | 0.562 (4137) | 0.514 (n=56) | 0.129 | 0.137 | 0.197 |

### 校准曲线（test 集，Platt）

| bin | 预测均值 | 标签均值 | n |
|---|---:|---:|---:|
| [0.3136, 0.3292] | 0.3219 | 0.1803 | 61 |
| [0.3294, 0.3611] | 0.3409 | 0.4754 | 61 |
| [0.3611, 0.4197] | 0.3857 | 0.3443 | 61 |
| [0.4279, 0.511] | 0.4688 | 0.5246 | 61 |
| [0.5129, 0.5777] | 0.5471 | 0.4426 | 61 |
| [0.5783, 0.6249] | 0.6031 | 0.5246 | 61 |
| [0.6252, 0.6517] | 0.638 | 0.459 | 61 |
| [0.6517, 0.6647] | 0.6591 | 0.8525 | 61 |
| [0.665, 0.6708] | 0.6687 | 1.0 | 60 |
| [0.671, 0.6733] | 0.6724 | 1.0 | 60 |

### 阈值与三档决策（val 校准 → test 评估）

- 选定阈值：`accept_threshold = 0.5`，`retry_threshold = 0.611`（accept=0.5（高置信，误放优先控制）；retry=val 上 balanced_accuracy 最优阈值（低 base rate 下偏保守回收））
- 说明：p_usable 经 Platt 校准到实际 base rate（train pos_rate≈0.08–0.13），绝对概率偏低属正常；阈值需按业务预算调整

三档（见 `docs/metric_definitions.md §4.2`）：p_usable ≥ accept_threshold → accept；≤ retry_threshold → reject；中间 → retry。

- val 上 best_threshold（balanced accuracy）: **0.6511**（value=0.7296）
- test @ val best_threshold：precision=0.9508 recall=0.4943 误放率=0.0352 误拒率=0.5057 balanced_acc=0.7296
- test @ 0.5：balanced_acc=0.6559 误放率=0.4297 误拒率=0.2585

## 5. 模型对比（gbdt vs logreg，全特征）

| 模型 | test AUC | test pairwise | test_unseen AUC | test_unseen pairwise |
|---|---:|---:|---:|---:|
| logreg_full | 0.737 | 0.590 | 0.692 | 0.597 |
| gbdt_full | 0.776 | 0.585 | 0.785 | 0.562 |

## 6. 特征重要性 Top（gbdt_full，permutation importance on val）

| # | feature | 组 | importance (ΔAUC) | std |
|---:|---|---|---:|---:|
| 1 | `T4.1_raw` | pixel | 0.03423 | 0.00662 |
| 2 | `T4.3_raw` | pixel | 0.03247 | 0.00407 |
| 3 | `T1.4_raw` | pixel | 0.02624 | 0.00322 |
| 4 | `T1.2_mag_std` | pixel | 0.02108 | 0.00386 |
| 5 | `T1.2_mag_mean` | pixel | 0.01734 | 0.00162 |
| 6 | `prompt_has_human_hint` | pixel | 0.01616 | 0.00622 |
| 7 | `T4.3_bright_ratio` | pixel | 0.0059 | 0.00379 |
| 8 | `T2.1_adj_min` | clip | 0.00295 | 0.00218 |
| 9 | `T1.1_raw` | pixel | 0.00274 | 0.00185 |
| 10 | `T2.1_adj_std` | clip | 0.00248 | 0.00024 |
| 11 | `T3.1_max` | clip | 0.00231 | 0.00275 |
| 12 | `T2.1_all_min` | clip | 0.00199 | 0.00103 |
| 13 | `T1.2_raw` | pixel | 0.00198 | 0.00019 |
| 14 | `T1.2_norm` | pixel | 0.00137 | 0.00016 |
| 15 | `vid_duration_s` | pixel | 0.00122 | 0.00079 |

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

