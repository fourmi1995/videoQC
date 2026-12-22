# VideoQC P1 主评估报告

> 生成时间：2026-12-22 11:24:35　|　manifest：`data/processed/clips.jsonl`　|　n=60　|　耗时 1344.73s
> 说明：P1 主评估：T1/T4/T6 像素域指标 + T3.2 Qwen3-VL-8B 语义/rubric 检测（12 帧 + 3 采样 + evidence-first；prompt_alignment≤2 → semantic_mismatch）；T2/T3.1/T5 视依赖可用；+ VideoScore-v1.1 fallback gate（meta.videoscore_mean，阈值 1.967/2.474）。数据来自 TIGER-Lab/VideoFeedback（Apache-2.0），人工分为 1–4 维度评分。
> T3.2 语义：模型 `/model/ModelScope/Qwen/Qwen3-VL-4B-Instruct`；按标签计数 {'semantic_mismatch': 21, 'subject_drift': 5, 'flicker': 2, 'low_quality': 52, 'text_error': 4}；flag {'semantic_mismatch': 21}（阈值 `prompt_alignment ≤ 2`，见 configs/metrics.yaml v0.5）。
> VideoScore：模型 `/root/.cache/huggingface/models/TIGER-Lab/VideoScore-v1.1`；n=60 mean=2.2175 min=1.5813 max=2.7687；vs human_sum ρ=0.816；decision {'accept': 32, 'reject': 5, 'retry': 23}；gate 触发 4 条。

## 1. 逐条结果

| clip | model | 人工 vq/tc/align | 和 | ssim | flow_err | jitter | flicker | sharp | frozen | luma | vlm_pa | vlm_labels | flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vf_test_3003801 | ms | 2/2/1 | 7 | 0.9773 | 0.01002 | 3.655 | 0.154 | 3910 | 0 | 126.8 | 1 | semantic_mismatch, subject_drift, flicker, low_quality | not_applicable, semantic_mismatch |
| vf_test_3005701 | ms | 1/2/1 | 7 | 0.9604 | 0.01112 | 4.176 | 0.102 | 2984 | 0 | 108.5 | 1 | semantic_mismatch, low_quality | not_applicable, semantic_mismatch |
| vf_test_6004924 | lvdm | 1/1/1 | 7 | 0.24 | 0.1093 | 83.71 | 44.5 | 781.8 | 0 | 125.5 | 1 | semantic_mismatch, subject_drift, text_error | flicker, not_applicable, semantic_mismatch, subject_drift |
| vf_test_1001356 | t2vz | 1/1/2 | 8 | 0.372 | 0.02601 | 22.48 | 3.024 | 1828 | 0.0667 | 113.5 | 2 | semantic_mismatch, low_quality | not_applicable, semantic_mismatch, subject_drift |
| vf_test_1001916 | t2vz | 1/1/2 | 8 | 0.5036 | 0.02379 | 19.23 | 3.133 | 702.7 | 0.0667 | 87.3 | 5 | low_quality | not_applicable, subject_drift |
| vf_test_1002899 | t2vz | 1/1/2 | 8 | 0.4844 | 0.0253 | 27.2 | 6.316 | 536.9 | 0.1333 | 124.9 | 1 | semantic_mismatch, low_quality | flicker, not_applicable, semantic_mismatch, subject_drift |
| vf_test_3000397 | ms | 2/2/1 | 8 | 0.9342 | 0.00962 | 3.724 | 0.101 | 701.7 | 0 | 106.9 | 3 | low_quality | not_applicable |
| vf_test_3002204 | ms | 2/1/1 | 8 | 0.9594 | 0.01497 | 3.459 | 1.273 | 956.2 | 0 | 129.4 | 5 | low_quality | not_applicable |
| vf_test_6000890 | lvdm | 1/1/3 | 8 | 0.745 | 0.02675 | 27.41 | 9.157 | 1063 | 0 | 118.9 | 5 | low_quality | flicker, not_applicable, subject_drift |
| vf_test_8000234 | zs_576w | 1/1/2 | 8 | 0.5892 | 0.02241 | 23.71 | 1.516 | 582.6 | 0.2667 | 106.5 | 1 | semantic_mismatch, low_quality | not_applicable, semantic_mismatch, subject_drift |
| vf_test_8000454 | zs_576w | 1/1/2 | 8 | 0.6738 | 0.01875 | 18.36 | 0.344 | 1031 | 0.3333 | 120.2 | 3 | low_quality | not_applicable |
| vf_test_1000858 | t2vz | 1/2/2 | 9 | 0.4374 | 0.02431 | 31.56 | 4.778 | 3943 | 0.2 | 130 | 5 | low_quality | not_applicable |
| vf_test_1003660 | t2vz | 1/1/3 | 9 | 0.3429 | 0.02879 | 23.25 | 2.285 | 2794 | 0.0667 | 104.8 | 5 | low_quality | not_applicable, subject_drift |
| vf_test_1004653 | t2vz | 1/1/3 | 9 | 0.1911 | 0.03693 | 29.46 | 3.273 | 3579 | 0.0667 | 83.88 | 3 | - | not_applicable, subject_drift |
| vf_test_3002312 | ms | 2/1/1 | 9 | 0.7118 | 0.03253 | 20.85 | 1.229 | 6255 | 0 | 133.9 | 3 | low_quality | not_applicable, subject_drift |
| vf_test_4003301 | lavie_base | 2/2/1 | 9 | 0.4581 | 0.02383 | 17.77 | 0.301 | 2401 | 0 | 115.2 | 1 | semantic_mismatch, subject_drift, low_quality | not_applicable, semantic_mismatch, subject_drift |
| vf_test_6001604 | lvdm | 1/2/3 | 9 | 0.8328 | 0.02664 | 14.54 | 1.968 | 4538 | 0 | 109.8 | 5 | low_quality | not_applicable |
| vf_test_6004601 | lvdm | 1/2/2 | 9 | 0.7483 | 0.02775 | 17.27 | 3.708 | 1253 | 0 | 134.1 | 3 | - | not_applicable |
| vf_test_9000281 | fastsvd | 1/1/3 | 9 | 0.7829 | 0.01158 | 8.223 | 0.515 | 810.3 | 0.1333 | 82.44 | 3 | low_quality | not_applicable |
| vf_test_3000229 | ms | 2/1/2 | 10 | 0.6409 | 0.02429 | 22.56 | 2.956 | 412.4 | 0 | 121.4 | 5 | low_quality | not_applicable, subject_drift |
| vf_test_3000530 | ms | 2/1/2 | 10 | 0.3171 | 0.04347 | 44.01 | 1.87 | 1135 | 0 | 123.1 | 5 | - | not_applicable, subject_drift |
| vf_test_5000831 | anidiff | 3/3/1 | 10 | 0.9638 | 0.00369 | 1.993 | 0.104 | 127.2 | 0.0667 | 93.81 | 1 | semantic_mismatch, subject_drift, low_quality | not_applicable, semantic_mismatch |
| vf_test_6000388 | lvdm | 2/1/3 | 10 | 0.5825 | 0.04697 | 29.08 | 8.801 | 3491 | 0 | 111.6 | 1 | semantic_mismatch, low_quality | flicker, not_applicable, semantic_mismatch, subject_drift |
| vf_test_7000837 | hotshot | 2/2/1 | 10 | 0.2609 | 0.02964 | 19.48 | 1.318 | 2544 | 0 | 66.12 | 3 | low_quality | not_applicable, subject_drift |
| vf_test_0000145 | pika | 2/3/2 | 11 | 0.9442 | 0.00462 | 2.928 | 0.215 | 57.47 | 0 | 80.42 | 5 | low_quality | not_applicable |
| vf_test_2000623 | vc2 | 2/2/3 | 11 | 0.6777 | 0.0132 | 21.12 | 0.745 | 443.6 | 0.2 | 108.1 | 3 | low_quality | not_applicable |
| vf_test_3000532 | ms | 2/1/3 | 11 | 0.6601 | 0.03685 | 27.61 | 9.065 | 2286 | 0 | 116.5 | 3 | text_error | flicker, not_applicable, subject_drift |
| vf_test_4000159 | lavie_base | 2/2/1 | 11 | 0.8833 | 0.00776 | 5.947 | 0.407 | 718.1 | 0 | 200.6 | 1 | semantic_mismatch, low_quality | not_applicable, semantic_mismatch, subject_drift |
| vf_test_6001069 | lvdm | 2/2/3 | 11 | 0.7153 | 0.0309 | 12.45 | 4.57 | 782.1 | 0 | 128.4 | 1 | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_7002235 | hotshot | 2/2/3 | 11 | 0.5146 | 0.01898 | 12.42 | 0.318 | 1020 | 0 | 76.47 | 1 | semantic_mismatch, low_quality | not_applicable, semantic_mismatch, subject_drift |
| vf_test_0000037 | pika | 2/2/3 | 12 | 0.9711 | 0.00249 | 1.301 | 0.111 | 56.17 | 0.3333 | 79.14 | 5 | low_quality | not_applicable |
| vf_test_0002196 | pika | 3/3/1 | 12 | 0.9527 | 0.00406 | 1.098 | 0.184 | 15.62 | 0.4667 | 7.78 | 1 | semantic_mismatch, low_quality | not_applicable, semantic_mismatch |
| vf_test_2001594 | vc2 | 2/2/3 | 12 | 0.9415 | 0.00579 | 3.521 | 0.245 | 1145 | 0.2 | 101.8 | 5 | low_quality | not_applicable |
| vf_test_3000295 | ms | 3/2/2 | 12 | 0.9161 | 0.0162 | 5.739 | 0.786 | 1093 | 0 | 132 | 1 | semantic_mismatch, subject_drift, low_quality | not_applicable, semantic_mismatch |
| vf_test_3002539 | ms | 2/3/3 | 12 | 0.846 | 0.02191 | 10.24 | 0.277 | 2008 | 0 | 118.7 | 5 | low_quality | not_applicable |
| vf_test_4001412 | lavie_base | 2/2/2 | 12 | 0.5493 | 0.01296 | 21.64 | 1.588 | 211.8 | 0 | 127.3 | 3 | low_quality | not_applicable, subject_drift |
| vf_test_6001115 | lvdm | 2/3/3 | 12 | 0.3469 | 0.05118 | 40.76 | 3.426 | 4288 | 0 | 112.4 | 3 | low_quality, text_error | not_applicable, subject_drift |
| vf_test_7003310 | hotshot | 2/3/3 | 12 | 0.3957 | 0.03705 | 23.8 | 2.034 | 1278 | 0 | 55.87 | 5 | low_quality | not_applicable, subject_drift |
| vf_test_0001386 | pika | 3/3/3 | 13 | 0.9938 | 0.00326 | 0.848 | 0.39 | 567.6 | 0.6 | 39.02 | 1 | semantic_mismatch, low_quality | frozen, not_applicable, semantic_mismatch |
| vf_test_0002612 | pika | 3/3/3 | 13 | 0.992 | 0.00471 | 1.461 | 0.242 | 1225 | 0.2667 | 71.05 | 1 | semantic_mismatch, flicker, low_quality | not_applicable, semantic_mismatch |
| vf_test_2002231 | vc2 | 3/3/1 | 13 | 0.8016 | 0.01026 | 9.366 | 0.228 | 619.3 | 0.2 | 117.7 | 2 | semantic_mismatch, low_quality | not_applicable, semantic_mismatch |
| vf_test_4000066 | lavie_base | 2/2/3 | 13 | 0.5706 | 0.08415 | 35.85 | 15.03 | 5772 | 0.1333 | 85.5 | 3 | text_error | flicker, not_applicable, subject_drift |
| vf_test_4000507 | lavie_base | 2/2/3 | 13 | 0.6591 | 0.01214 | 8.8 | 0.551 | 1314 | 0.0667 | 45.14 | 5 | low_quality | not_applicable, subject_drift |
| vf_test_4002910 | lavie_base | 2/3/3 | 13 | 0.9527 | 0.00374 | 2.502 | 0.857 | 175.8 | 0 | 155.7 | 3 | low_quality | not_applicable |
| vf_test_7000492 | hotshot | 2/3/3 | 13 | 0.5692 | 0.01426 | 9.412 | 0.3 | 641 | 0 | 148.9 | 5 | low_quality | not_applicable |
| vf_test_7003885 | hotshot | 2/2/3 | 13 | 0.8333 | 0.0075 | 5.163 | 0.374 | 153.9 | 0 | 97.34 | - | - | not_applicable |
| vf_test_0000203 | pika | 3/3/3 | 14 | 0.9702 | 0.00956 | 2.964 | 0.81 | 27.16 | 0 | 118 | 2 | semantic_mismatch, low_quality | not_applicable, semantic_mismatch |
| vf_test_0001608 | pika | 3/3/3 | 14 | 0.9024 | 0.00706 | 5.701 | 1.63 | 266 | 0 | 42.34 | 5 | low_quality | not_applicable |
| vf_test_2000558 | vc2 | 2/3/3 | 14 | 0.7927 | 0.01277 | 13.06 | 0.415 | 1203 | 0.2 | 91.55 | 1 | semantic_mismatch, low_quality | not_applicable, semantic_mismatch |
| vf_test_2002330 | vc2 | 3/2/3 | 14 | 0.9313 | 0.00432 | 4.576 | 0.9 | 138.2 | 0.2 | 130.6 | 1 | semantic_mismatch, low_quality | not_applicable, semantic_mismatch |
| vf_test_2002540 | vc2 | 3/2/3 | 14 | 0.6921 | 0.01086 | 15.07 | 0.619 | 142.9 | 0.2 | 94.63 | 5 | low_quality | not_applicable |
| vf_test_4000393 | lavie_base | 3/2/3 | 14 | 0.4141 | 0.05114 | 31.27 | 6.58 | 1579 | 0.0667 | 141.1 | 2 | semantic_mismatch, low_quality | flicker, not_applicable, semantic_mismatch, subject_drift |
| vf_test_4003317 | lavie_base | 2/3/3 | 14 | 0.9199 | 0.01839 | 5.769 | 3.109 | 1147 | 0 | 140.7 | 3 | low_quality | not_applicable |
| vf_test_9000432 | fastsvd | 3/3/3 | 14 | 0.8606 | 0.01223 | 7.702 | 0.576 | 241.2 | 0.1333 | 72.68 | 5 | low_quality | not_applicable |
| vf_test_2000098 | vc2 | 3/3/3 | 15 | 0.8658 | 0.00788 | 7.356 | 0.282 | 508.2 | 0.2 | 125.7 | 5 | low_quality | not_applicable |
| vf_test_4000524 | lavie_base | 3/3/3 | 15 | 0.6221 | 0.01544 | 19.78 | 3.605 | 1111 | 0 | 130.6 | 5 | low_quality | not_applicable |
| vf_test_4003452 | lavie_base | 3/3/3 | 15 | 0.9287 | 0.00235 | 1.471 | 0.074 | 198.8 | 0.0667 | 9.88 | 3 | low_quality | not_applicable |
| vf_test_9000758 | fastsvd | 3/3/3 | 15 | 0.6928 | 0.00773 | 9.132 | 0.35 | 295 | 0.1333 | 130.5 | 5 | low_quality | not_applicable |
| vf_test_9000025 | fastsvd | 4/4/4 | 20 | 0.7687 | 0.00845 | 8.711 | 0.947 | 220.8 | 0.1333 | 53.29 | 5 | low_quality | not_applicable |
| vf_test_9000913 | fastsvd | 4/4/4 | 20 | 0.8327 | 0.00738 | 5.289 | 0.314 | 555.9 | 0.1333 | 73.87 | 5 | low_quality | not_applicable |

## 2. 指标分布

| 指标 | n | mean | min | max |
|---|---|---|---|---|
| T1.1_frame_ssim | 60 | 0.7099 | 0.1911 | 0.9938 |
| T1.2_flow_warp_error | 60 | 0.0206 | 0.0024 | 0.1093 |
| T1.3_temporal_jitter | 60 | 15.3162 | 0.848 | 83.706 |
| T1.4_flicker | 60 | 2.748 | 0.074 | 44.496 |
| T4.1_sharpness | 60 | 1364.4269 | 15.619 | 6254.794 |
| T4.2_frozen_ratio | 60 | 0.0889 | 0.0 | 0.6 |
| T4.3_exposure | 60 | 103.9947 | 7.78 | 200.6 |
| T3.2_vlm_rubric | 59 | 3.1356 | 1.0 | 5.0 |

**flag 计数**：`flicker`=9，`frozen`=1，`not_applicable`=62，`semantic_mismatch`=21，`subject_drift`=24

## 3. 探索性相关性（样本量小，仅作 sanity check）

| 对比 | Spearman ρ | p |
|---|---|---|
| human_temporal_consistency_vs_T1.1_frame_ssim | 0.444 | 0.0 |
| human_temporal_consistency_vs_T1.2_flow_warp_error | -0.556 | 0.0 |
| human_temporal_consistency_vs_T1.3_temporal_jitter | -0.527 | 0.0 |
| human_temporal_consistency_vs_T1.4_flicker | -0.452 | 0.0 |
| human_visual_quality_vs_T4.1_sharpness | -0.466 | 0.0 |
| human_visual_quality_vs_T4.2_frozen_ratio | 0.196 | 0.134 |
| human_dynamic_degree_vs_T1.3_temporal_jitter | 0.439 | 0.0 |
| human_dynamic_degree_vs_T4.2_frozen_ratio | 0.078 | 0.556 |
| human_t2v_alignment_vs_T3.2_vlm_prompt_alignment | 0.359 | 0.005 |
| human_t2v_alignment_vs_T2.1_frame_frame_similarity | 0.135 | 0.303 |
| human_temporal_consistency_vs_T2.1_frame_frame_similarity | 0.605 | 0.0 |
| human_visual_quality_vs_T2.1_frame_frame_similarity | 0.479 | 0.0 |
| human_score_sum_vs_T2.1_frame_frame_similarity | 0.384 | 0.002 |
| human_score_sum_vs_T3.2_vlm_prompt_alignment | 0.224 | 0.088 |

> 注意：n=60 的相关系数只用于检查方向是否合理（如 flow_err 应与人工 temporal_consistency 负相关），不能直接作为最终结论。

## 4. 全量 T3.2 语义检测与 T2.1 主体漂移 flag 分析

- **T3.2 覆盖**：59/60 条有 prompt 并完成打分（缺 1 条：['vf_test_7003885'] 未提供 prompt）；`prompt_alignment` 分布 {'1.0': 17, '2.0': 4, '3.0': 15, '5.0': 23}。
- **T3.2 semantic_mismatch flag**：**21/59**（35.6%）；VLM 全部标签计数 {'semantic_mismatch': 21, 'subject_drift': 5, 'flicker': 2, 'low_quality': 52, 'text_error': 4}。
- **按人工 text_to_video_alignment 分桶的均值 pa**：≤1 分 n=12 mean=1.92；≤2 分 n=24 mean=2.58；>2 分 n=35 mean=3.51；Spearman ρ=0.359。
- **按人工总分分桶的 flag 阳性率**：总分≤10 n=24 38% / > 10 n=35 34%；总分≤14 n=53 40% / > 14 n=6 0%。
- **分歧**：VLM 判 semantic_mismatch 但人工 align≥3 的有 **9** 条；VLM 未判 semantic_mismatch 但人工 align≤2 的有 **12** 条。说明全量分布下 T3.2 语义检测与人工对齐分只有弱相关，**不能直接当硬门禁**；dev10 的 P/R/F1=1.0 是小样本过拟合。
- **T2.1 subject_drift flag**：**24/60**（40.0%）；按人工总分≤10 / >10 阳性率 58% / 28%；与人工 temporal_consistency ρ=0.605、与人工 alignment ρ=0.135；阈值 0.976 来自 dev10（n=10），全量 60 条阳性率偏高，需扩标后重新校准（不建议未校准前当硬门禁）。
- **结论**：n=60 且全量无人工单条标签（只有 1–4 维度分），flag 阳性率只说明触发频率，不等于准确率；T3.2 在 dev10 的 P/R/F1=1.0 属 n=10 过拟合，全量下与人工对齐分仅弱相关。

## VideoScore fallback gate

- 覆盖 60/60 条；mean=2.2175（1.5813–2.7687）；与人工总分 ρ=0.816。
- gate 后 decision：{'accept': 32, 'reject': 5, 'retry': 23}。
- 触发改写：
  - `vf_test_3000397` VS=1.9578 → retry（VideoScore fallback: VS=1.96 ≤ 1.967 → accept→retry）
  - `vf_test_8000454` VS=1.6141 → retry（VideoScore fallback: VS=1.61 ≤ 1.967 → accept→retry）
  - `vf_test_3002539` VS=1.8859 → retry（VideoScore fallback: VS=1.89 ≤ 1.967 → accept→retry）
  - `vf_test_4000393` VS=2.5781 → retry（VideoScore fallback: VS=2.58 ≥ 2.474 → reject→retry）

## 5. 原始产物

- 逐条 JSON：`results/reports/p1_scores_full_all60.json`
- 视频：`data/raw/videofeedback/videos/`（已 gitignore，不入库）
