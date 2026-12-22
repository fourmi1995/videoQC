# VideoQC 开源评测模型榜单（Leaderboard）

> 更新：2026-12-22　|　数据：VideoFeedback P1 子集 60 条（`data/processed/clips.jsonl`，Apache-2.0）
> 真值：VideoFeedback 自带 5 维人工评分 1–4 → `human_score_sum`（范围 7–20）；可用判定 = `human_score_sum > 10`（30/36）
> **样本量很小（n=60；dev10 仅 n=10），仅作项目内方向对照，不构成对模型的全面评价。** 所有数字可回溯到 `results/reports/*.json`。

## 1. 主榜：整体质量排序能力（Spearman ρ vs human_score_sum）

| 模型/方法 | 类型 | 样本 n | 输出 | Spearman ρ | p | 说明 / 出处 |
|---|---|---:|---|---:|---:|---|
| **VideoScore-v1.1**（TIGER-Lab, Mantis-Idefics2 3B 回归头，4-bit） | 学习式 VLM 回归器 | 60 | 5 维 1–4 + mean | **+0.815** | <0.0001 | 最强单信号；[`calibration_pack_v1.md`](reports/calibration_pack_v1.md) / [`videoscore_all60.json`](../videoscore_all60.json) |
| P1 像素域组合（GBDT 预测 VideoScore mean） | 手工指标 + 树模型 | 59 | 0–1 | +0.581 | — | 70/30 split test 集；[`gbdt_p1_vs_videoscore.md`](reports/gbdt_p1_vs_videoscore.md) |
| P1 单一最强指标 T1.2_flow_warp_error | 手工指标 | 59 | 原始值 | +0.612 | — | 同上 |
| **P3 GBDT reward（全特征）** | 手工指标 + CLIP + VLM + VS → 树模型 | 原片 60（+变体 900）；test 原片 n=10 / unseen n=13 | p_usable | test 原片 0.573（n=10）；test_unseen 原片 **0.707**（n=13） | — | 训练标签为弱监督（人工总分阶梯）；test AUC 0.866 / unseen 0.827，pairwise 0.796/0.754；[`reward_p3.md`](reports/reward_p3.md) |
| P3 逻辑回归（全特征） | 线性基线 | 同上 | p_usable | test AUC 0.693 / unseen 0.705 | — | 同报告 §5 |
| Qwen3-VL-4B（VideoScore 同款 5 维 prompt，4-bit） | 生成式 VLM | 60 | 5 维 1–4 + mean | **-0.233** | 0.073 | 生成式打分与人工总分负相关；[`videoscore_qwen3vl4b_report.md`](reports/videoscore_qwen3vl4b_report.md) |
| Qwen3-VL-4B + Qwen3-VL-8B（VideoQC rubric judge） | 生成式 VLM rubric | 10（dev10） | prompt_alignment 等 4 维 | prompt_alignment 与原始 TVA 分层 AUC=1.0（4B）/0.84（8B） | — | 只作语义弱特征，不作总分；[`p1_vlm_dev10_qwen3vl4b.md`](reports/p1_vlm_dev10_qwen3vl4b.md) / [`p1_vlm_dev10_qwen3vl8b.md`](reports/p1_vlm_dev10_qwen3vl8b.md) |
| Qwen2.5-VL-3B 4-bit（VideoQC rubric judge） | 生成式 VLM rubric | 10 | 4 维 1–5 | 区分度不足（subject_consistency AUC=0.500） | — | [`p1_vlm_dev10.md`](reports/p1_vlm_dev10.md) |
| VBench 16 维（官方 11 维 + Qwen 代理 5 维） | 学术 benchmark 套件 | 10（dev10） | 16 维 0–1 | 见 [`vbench_dev10.md`](reports/vbench_dev10.md) | — | 仅 dev10 试跑，未扩 60 条 |

## 2. 二分类（可用 vs 不可用）对照

| 方法 | n | 阈值 | balanced accuracy | 误放/误拒 | 出处 |
|---|---:|---|---:|---|---|
| VideoScore mean | 60 | 2.350 | **0.875** | —（F1 0.857） | [`calibration_pack_v1.md`](reports/calibration_pack_v1.md) |
| P1 v0.8 decision（T1.2 主导 + T3.1 语义短路 + VS fallback gate） | 60 | 0.70 / 0.40 + VS 1.967/2.474 | accuracy 0.800（bad 召回 20/24，good accept 28/36） | 见报告 | [`p1_report_full_all60.md`](reports/p1_report_full_all60.md) |
| P3 GBDT reward（test split） | 见报告 | val 校准 | 见 [`reward_p3.md`](reports/reward_p3.md) | 见报告 | P3 报告（注意标签为弱监督） |

## 3. 榜单口径与局限

1. **真值口径**：`human_score_sum` 是 5 维 1–4 分之和（7–20），来自 VideoFeedback 原始标注；不是 pairwise 偏好，也不是我们自己的金标；
2. **n=60 很小**：相关系数置信区间宽（如 ρ=0.815, n=60 的 95% CI 约 [0.71, 0.88]）；分维度/分生成器结论更不稳定；
3. **模型间不可完全横比**：VideoScore 用 48 帧 + 专有回归头；Qwen3-VL 用 16 帧 + 文本 prompt；P1 手工指标用 16 帧 + 像素域/CLIP 特征；
4. **P3 reward 标签是弱监督**：来自人工总分阶梯 + 降质严重度，不是人工 pairwise 金标；与「人工真实偏好」的差距见 [`reward_p3.md`](reports/reward_p3.md) 局限；
5. **复现**：各表数字分别来自对应 JSON；重新生成：
   ```bash
   python scripts/build_p2_dataset.py   # P2 候选与弱标签（需 CLIP）
   python scripts/train_reward.py       # P3 模型与报告
   python scripts/run_bon.py            # P4 BoN 报告
   python scripts/calibration_pack_v1.py  # 榜单里的 VideoScore/P1 基线数字
   ```
