# VideoQC 开源评测模型榜单（Leaderboard）

> 更新：2026-12-25　|　数据：VideoFeedback 子集（原片 246 条，`data/processed/clips_all.jsonl`，Apache-2.0）
> 真值：VideoFeedback 自带 5 维人工评分 1–4 → `human_score_sum`（范围 7–20）；可用判定 = `human_score_sum > 10`
> **注意各表样本量不同（VideoScore/P1 基线为旧 60 条，P3/P4 为扩样后 246 条），仅作项目内方向对照。** 所有数字可回溯到 `results/reports/*.json`。
> **口径定义**：`Spearman ρ` / `AUC` / `pairwise 一致率` / `balanced accuracy` / `teacher_quality` / `usable` 等分数的计算方式与含义，见 [`docs/retrospective.md` §0 分数口径](../docs/retrospective.md)。

## 1. 主榜：整体质量排序能力（Spearman ρ vs human_score_sum）

| 模型/方法 | 类型 | 样本 n | 输出 | Spearman ρ | p | 说明 / 出处 |
|---|---|---:|---|---:|---:|---|
| **VideoScore-v1.1**（TIGER-Lab, Mantis-Idefics2 3B 回归头，4-bit） | 学习式 VLM 回归器 | 60（旧子集） | 5 维 1–4 + mean | **+0.815** | <0.0001 | 最强单信号；[`calibration_pack_v1.md`](reports/calibration_pack_v1.md) / [`videoscore_all60.json`](../videoscore_all60.json) |
| P1 像素域组合（GBDT 预测 VideoScore mean） | 手工指标 + 树模型 | 59（旧子集） | 0–1 | +0.581 | — | 70/30 split test 集；[`gbdt_p1_vs_videoscore.md`](reports/gbdt_p1_vs_videoscore.md) |
| P1 单一最强指标 T1.2_flow_warp_error | 手工指标 | 59（旧子集） | 原始值 | +0.612 | — | 同上 |
| **P3 GBDT reward（全特征，VLM teacher）** | 手工指标 + CLIP + VLM + VS → 树模型 | 原片 246 + 变体 3690；test 原片 n=38 / unseen n=56 | p_usable | test AUC **0.811** / unseen **0.805**，pairwise **0.853 / 0.845** | — | teacher = agent VLM 标注（246 条全覆盖）；VLM 特征已补齐到变体侧 3936/3936；[`reward_p3_vlm.md`](reports/reward_p3_vlm.md) |
| P3 GBDT reward（同特征，human teacher） | 同上 | 同上 | p_usable | test AUC 0.781 / unseen 0.801，pairwise **0.576 / 0.575** | — | 对照口径：人工总分标签下候选池无区分度；[`reward_p3_human.md`](reports/reward_p3_human.md) |
| P3 逻辑回归（全特征，VLM teacher） | 线性基线 | 同上 | p_usable | test AUC 0.738 / unseen 0.798 | — | 同报告 §5 |
| P3 Track B：Qwen3-VL-4B 4-bit QLoRA | 小 VLM 偏好微调 | test 原片 38 / unseen 56 | 1–5 期望分 | test AUC **0.596** / unseen **0.610** | — | 1200 对 × 1 epoch；训练量不足但高于随机；[`reward_p3_lora.json`](reports/reward_p3_lora.json) |
| Qwen3-VL-4B + QLoRA r=16（Track B **加强版**） | 小 VLM 偏好微调 | test+unseen 候选 1504 | 1–5 期望分 | test AUC **0.787** / unseen **0.824**；pairwise 0.814 / 0.794 | — | 7954 对 × 2 epoch（8.7h）；**跨生成器 AUC 反超 GBDT 的 0.805**，但同分布与 pairwise 仍落后；原片内部 test 仅 0.529；[`reward_p3_lora_full.json`](reports/reward_p3_lora_full.json) |
| P4 VLM-as-reward（Qwen3-VL rubric 直接 argmax） | 无训练、VLM 打分当 reward | **246 clip × 16 候选（3936 条全打分）** | teacher_quality | N=16 质量 **1.650**（**低于 random 1.793**），ρ(vs quality) **0.183** | — | **负结果**：VLM 对像素级降质无感，候选越多越稳定挑错；[`p4_vlm_reward.md`](reports/p4_vlm_reward.md) |
| **VideoScore-v1.1 全量 246 条** | 学习式 VLM 回归器 | 246/246 成功 | 5 维 1–4 + mean | **+0.785** | <0.0001 | 扩样后仍是最强单信号；[`p1_scores_all246.json`](reports/p1_scores_all246.json) |
| Qwen3-VL-4B（VideoScore 同款 5 维 prompt，4-bit） | 生成式 VLM | 60（旧子集） | 5 维 1–4 + mean | **-0.233** | 0.073 | 生成式打分与人工总分负相关；[`videoscore_qwen3vl4b_report.md`](reports/videoscore_qwen3vl4b_report.md) |
| Qwen3-VL-4B + Qwen3-VL-8B（VideoQC rubric judge） | 生成式 VLM rubric | 10（dev10） | prompt_alignment 等 4 维 | prompt_alignment 与原始 TVA 分层 AUC=1.0（4B）/0.84（8B） | — | 只作语义弱特征，不作总分；[`p1_vlm_dev10_qwen3vl4b.md`](reports/p1_vlm_dev10_qwen3vl4b.md) / [`p1_vlm_dev10_qwen3vl8b.md`](reports/p1_vlm_dev10_qwen3vl8b.md) |
| Qwen2.5-VL-3B 4-bit（VideoQC rubric judge） | 生成式 VLM rubric | 10 | 4 维 1–5 | 区分度不足（subject_consistency AUC=0.500） | — | [`p1_vlm_dev10.md`](reports/p1_vlm_dev10.md) |
| VBench 16 维（官方 11 维 + Qwen 代理 5 维） | 学术 benchmark 套件 | 10（dev10） | 16 维 0–1 | 见 [`vbench_dev10.md`](reports/vbench_dev10.md) | — | 仅 dev10 试跑，未扩 60 条 |

## 2. 二分类（可用 vs 不可用）对照

| 方法 | n | 阈值 | balanced accuracy | 误放/误拒 | 出处 |
|---|---:|---|---:|---|---|
| VideoScore mean | 60（旧子集） | 2.350 | **0.875** | —（F1 0.857） | [`calibration_pack_v1.md`](reports/calibration_pack_v1.md) |
| P1 v0.8 decision（T1.2 主导 + T3.1 语义短路 + VS fallback gate） | 60（旧子集） | 0.70 / 0.40 + VS 1.967/2.474 | accuracy 0.800（bad 召回 20/24，good accept 28/36） | 见报告 | [`p1_report_full_all60.md`](reports/p1_report_full_all60.md) |
| P3 GBDT reward（test split，VLM teacher） | 608 | val 校准 | 见 [`reward_p3_vlm.md`](reports/reward_p3_vlm.md) §4 | 见报告 | 标签为 VLM agent 标注（非人工金标） |

## 3. 榜单口径与局限

1. **真值口径**：`human_score_sum` 是 5 维 1–4 分之和（7–20），来自 VideoFeedback 原始标注；不是 pairwise 偏好，也不是我们自己的金标；
2. **n=60 很小**：相关系数置信区间宽（如 ρ=0.815, n=60 的 95% CI 约 [0.71, 0.88]）；分维度/分生成器结论更不稳定；
3. **模型间不可完全横比**：VideoScore 用 48 帧 + 专有回归头；Qwen3-VL 用 16 帧 + 文本 prompt；P1 手工指标用 16 帧 + 像素域/CLIP 特征；
4. **P3 reward 标签是 VLM agent 标注**：246 条原片由本 agent 审阅 4 帧 contact sheet 后打标，与数据集人工分一致性 κ=0.237（口径不同）；**不是人工 pairwise 金标**，单标注者无第二人交叉验证，但已用 3080Ti 上的 Qwen3-VL-4B 做第三方交叉验证（246 条，usable 一致率 0.756 / κ=0.218），详见 [`p2_vlm_annotation_report.md`](reports/p2_vlm_annotation_report.md) 与 [`p2_teacher_crosscheck.md`](reports/p2_teacher_crosscheck.md)；
5. **复现**：各表数字分别来自对应 JSON；重新生成：
   ```bash
   python scripts/build_p2_dataset.py   # P2 候选与弱标签（需 CLIP）
   python scripts/train_reward.py       # P3 模型与报告
   python scripts/run_bon.py            # P4 BoN 报告
   python scripts/analyze_vlm_annotations.py  # VLM 标注一致率
   python scripts/calibration_pack_v1.py  # 榜单里的 VideoScore/P1 基线数字（旧 60 条子集）
   ```
6. **本榜单不含 P6**：GRPO 是「改生成器」的在线 RL 实验（`p6_grpo*.json`），不是新的打分校准器，因此不进入排序榜；其结论见 [`docs/report.md`](../docs/report.md) §5.8 与 [`docs/retrospective.md`](../docs/retrospective.md) §8.4（人眼 6/8 改善但训练用 aesthetic 反降）。
