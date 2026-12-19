# VideoQC P1 报告（CPU 初始档）

> 生成时间：2026-12-19 19:57:07　|　manifest：`data/processed/clips.jsonl`　|　n=12　|　耗时 62.92s
> 说明：P1 本地 CPU 档：仅 T1/T4/T6 像素域指标；T2/T3/T5 unavailable（需 GPU/模型）。数据来自 TIGER-Lab/VideoFeedback（Apache-2.0），人工分为 1–4 维度评分。

## 1. 逐条结果

| clip | model | 人工 vq/tc/align | 和 | ssim | flow_err | jitter | flicker | sharp | frozen | luma | flags |
|---|---|---|---|---|---|---|---|---|---|---|---|
| vf_test_1001366 | t2vz | 1/1/- | 8 | 0.59 | 0.03106 | 24.39 | 4.81 | 1728 | 0.0667 | 160.3 | - |
| vf_test_1004776 | t2vz | 1/1/- | 8 | 0.1972 | 0.03634 | 29.07 | 3.545 | 2259 | 0.0667 | 80.77 | - |
| vf_test_8000454 | zs_576w | 1/1/- | 8 | 0.6738 | 0.01875 | 18.36 | 0.344 | 1031 | 0.3333 | 120.2 | frozen |
| vf_test_0004307 | pika | 2/2/- | 10 | 0.7334 | 0.01654 | 11.18 | 0.648 | 115.8 | 0 | 73.67 | - |
| vf_test_5000283 | anidiff | 3/1/- | 10 | 0.4494 | 0.05932 | 50.38 | 5.047 | 172 | 0.0667 | 133.4 | - |
| vf_test_3000063 | ms | 2/2/- | 11 | 0.9608 | 0.00675 | 2.48 | 0.459 | 525 | 0 | 108.8 | - |
| vf_test_0002944 | pika | 2/3/- | 12 | 0.9139 | 0.00697 | 4.95 | 0.166 | 309.8 | 0 | 46.72 | - |
| vf_test_5000624 | anidiff | 3/2/- | 12 | 0.7576 | 0.01 | 8.255 | 0.202 | 361.1 | 0.0667 | 96.05 | - |
| vf_test_7000107 | hotshot | 2/2/- | 13 | 0.7014 | 0.00992 | 6.475 | 0.323 | 323.6 | 0 | 76.18 | - |
| vf_test_7003462 | hotshot | 2/2/- | 13 | 0.5442 | 0.01855 | 11.18 | 0.27 | 1208 | 0 | 127.4 | - |
| vf_test_0001732 | pika | 3/3/- | 15 | 0.6138 | 0.04227 | 17.61 | 1.115 | 214 | 0 | 52.42 | - |
| vf_test_9000754 | fastsvd | 4/4/- | 20 | 0.7283 | 0.00802 | 9.005 | 0.459 | 41.94 | 0.1333 | 84.15 | frozen |

## 2. 指标分布

| 指标 | n | mean | min | max |
|---|---|---|---|---|
| T1.1_frame_ssim | 12 | 0.6553 | 0.1972 | 0.9608 |
| T1.2_flow_warp_error | 12 | 0.022 | 0.0067 | 0.0593 |
| T1.3_temporal_jitter | 12 | 16.1107 | 2.48 | 50.38 |
| T1.4_flicker | 12 | 1.449 | 0.166 | 5.047 |
| T4.1_sharpness | 12 | 690.8922 | 41.943 | 2259.471 |
| T4.2_frozen_ratio | 12 | 0.0611 | 0.0 | 0.3333 |
| T4.3_exposure | 12 | 96.6642 | 46.72 | 160.26 |

**flag 计数**：`frozen`=2

## 3. 探索性相关性（样本量小，仅作 sanity check）

| 对比 | Spearman ρ | p |
|---|---|---|
| human_temporal_consistency_vs_T1.1_frame_ssim | 0.567 | 0.055 |
| human_temporal_consistency_vs_T1.2_flow_warp_error | -0.563 | 0.057 |
| human_temporal_consistency_vs_T1.3_temporal_jitter | -0.668 | 0.018 |
| human_temporal_consistency_vs_T1.4_flicker | -0.479 | 0.116 |
| human_visual_quality_vs_T4.1_sharpness | -0.773 | 0.003 |
| human_visual_quality_vs_T4.2_frozen_ratio | -0.056 | 0.862 |

> 注意：n=12 的相关系数只能用于检查方向是否合理（如 flow_err 应与人工 temporal_consistency 负相关），不能作为结论。

## 4. 原始产物

- 逐条 JSON：`results/reports/p1_scores.json`
- 视频：`data/raw/videofeedback/videos/`（已 gitignore，不入库）
