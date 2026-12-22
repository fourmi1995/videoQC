spawn ssh -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/tmp/g_known_hosts -p 23 root@117.50.160.117 cat /root/VideoQC/results/reports/p1_report_dev10_v06.md

root@117.50.160.117's password: 
# VideoQC P1 主评估报告

> 生成时间：2026-12-22 03:42:13　|　manifest：`data/processed/p0_human_init.jsonl`　|　n=10　|　耗时 64.33s
> 说明：P1 主评估：T1/T4/T6 像素域指标；T2/T3.1 需 CLIP 权重；T3.2 语义检测未启用（加 --vlm-semantic 或配置 vlm_judge.enabled=true）；T5 待 OCR。数据来自 TIGER-Lab/VideoFeedback（Apache-2.0），人工分为 1–4 维度评分。

## 1. 逐条结果

| clip | model | 人工 vq/tc/align | 和 | ssim | flow_err | jitter | flicker | sharp | frozen | luma | vlm_pa | vlm_labels | flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vf_test_6004924 | lvdm | 1/1/1 | 7 | 0.24 | 0.1093 | 83.71 | 44.5 | 781.8 | 0 | 125.5 | - | - | flicker, not_applicable, subject_drift |
| vf_test_1002899 | t2vz | 1/1/2 | 8 | 0.4844 | 0.0253 | 27.2 | 6.316 | 536.9 | 0.1333 | 124.9 | - | - | flicker, not_applicable, subject_drift |
| vf_test_8000234 | zs_576w | 1/1/2 | 8 | 0.5892 | 0.02241 | 23.71 | 1.516 | 582.6 | 0.2667 | 106.5 | - | - | not_applicable, subject_drift |
| vf_test_5000831 | anidiff | 3/3/1 | 10 | 0.9638 | 0.00369 | 1.993 | 0.104 | 127.2 | 0.0667 | 93.81 | - | - | not_applicable |
| vf_test_4000159 | lavie_base | 2/2/1 | 11 | 0.8833 | 0.00776 | 5.947 | 0.407 | 718.1 | 0 | 200.6 | - | - | not_applicable, subject_drift |
| vf_test_0000037 | pika | 2/2/3 | 12 | 0.9711 | 0.00249 | 1.301 | 0.111 | 56.17 | 0.3333 | 79.14 | - | - | not_applicable |
| vf_test_2000623 | vc2 | 2/2/3 | 11 | 0.6777 | 0.0132 | 21.12 | 0.745 | 443.6 | 0.2 | 108.1 | - | - | not_applicable |
| vf_test_4003452 | lavie_base | 3/3/3 | 15 | 0.9287 | 0.00235 | 1.471 | 0.074 | 198.8 | 0.0667 | 9.88 | - | - | not_applicable |
| vf_test_4000524 | lavie_base | 3/3/3 | 15 | 0.6221 | 0.01544 | 19.78 | 3.605 | 1111 | 0 | 130.6 | - | - | not_applicable |
| vf_test_9000025 | fastsvd | 4/4/4 | 20 | 0.7687 | 0.00845 | 8.711 | 0.947 | 220.8 | 0.1333 | 53.29 | - | - | not_applicable |

## 2. 指标分布

| 指标 | n | mean | min | max |
|---|---|---|---|---|
| T1.1_frame_ssim | 10 | 0.7129 | 0.24 | 0.9711 |
| T1.2_flow_warp_error | 10 | 0.021 | 0.0024 | 0.1093 |
| T1.3_temporal_jitter | 10 | 19.4943 | 1.301 | 83.706 |
| T1.4_flicker | 10 | 5.8321 | 0.074 | 44.496 |
| T4.1_sharpness | 10 | 477.6705 | 56.175 | 1110.796 |
| T4.2_frozen_ratio | 10 | 0.12 | 0.0 | 0.3333 |
| T4.3_exposure | 10 | 103.226 | 9.88 | 200.6 |
| T3.2_vlm_rubric | 0 | None | None | None |

**flag 计数**：`flicker`=3，`not_applicable`=10，`subject_drift`=4

## 3. 探索性相关性（样本量小，仅作 sanity check）

| 对比 | Spearman ρ | p |
|---|---|---|
| human_temporal_consistency_vs_T1.1_frame_ssim | 0.598 | 0.068 |
| human_temporal_consistency_vs_T1.2_flow_warp_error | -0.636 | 0.048 |
| human_temporal_consistency_vs_T1.3_temporal_jitter | -0.636 | 0.048 |
| human_temporal_consistency_vs_T1.4_flicker | -0.535 | 0.111 |
| human_visual_quality_vs_T4.1_sharpness | -0.359 | 0.309 |
| human_visual_quality_vs_T4.2_frozen_ratio | -0.186 | 0.607 |
| human_dynamic_degree_vs_T1.3_temporal_jitter | 0.442 | 0.201 |
| human_dynamic_degree_vs_T4.2_frozen_ratio | -0.179 | 0.62 |
| human_t2v_alignment_vs_T2.1_frame_frame_similarity | 0.35 | 0.322 |
| human_temporal_consistency_vs_T2.1_frame_frame_similarity | 0.711 | 0.021 |
| human_visual_quality_vs_T2.1_frame_frame_similarity | 0.711 | 0.021 |
| human_score_sum_vs_T2.1_frame_frame_similarity | 0.569 | 0.086 |

> 注意：n=10 的相关系数只用于检查方向是否合理（如 flow_err 应与人工 temporal_consistency 负相关），不能直接作为最终结论。

## 4. 原始产物

- 逐条 JSON：`results/reports/p1_scores_dev10_v06.json`
- 视频：`data/raw/videofeedback/videos/`（已 gitignore，不入库）
