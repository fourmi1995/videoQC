# VideoQC P1 主评估报告

> 生成时间：2026-12-25 06:00:08　|　manifest：`data/processed/clips_all.jsonl`　|　n=246　|　耗时 4845.31s
> 说明：P1 主评估：T1/T4/T6 像素域指标 + T3.2 Qwen3-VL-4B-Instruct 语义/rubric 检测（8 帧 + 1 采样 + evidence-first；prompt_alignment≤2 → semantic_mismatch）；T5.1 OCR CER 仅在 prompt 含期望文字时适用；T2/T3.1 视依赖可用；+ VideoScore-v1.1 fallback gate（meta.videoscore_mean，阈值 1.967/2.474）。数据来自 TIGER-Lab/VideoFeedback（Apache-2.0），人工分为 1–4 维度评分。
> T3.2 语义：模型 `/model/ModelScope/Qwen/Qwen3-VL-4B-Instruct`；按标签计数 {'semantic_mismatch': 100, 'flicker': 9, 'subject_drift': 27, 'text_error': 12}；flag {'semantic_mismatch': 100}（阈值 `prompt_alignment ≤ 2`，见 configs/metrics.yaml v0.5）。
> VideoScore：模型 `/root/.cache/huggingface/models/TIGER-Lab/VideoScore-v1.1`；n=246 mean=2.2206 min=1.4438 max=3.8；vs human_sum ρ=0.785；decision {'accept': 122, 'reject': 27, 'retry': 97}；gate 触发 22 条。

## 1. 逐条结果

| clip | model | 人工 vq/tc/align | 和 | ssim | flow_err | jitter | flicker | sharp | frozen | luma | vlm_pa | vlm_labels | flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vf_test_0000037 | pika | 2/2/3 | 12 | 0.9711 | 0.00249 | 1.301 | 0.111 | 56.17 | 0.3333 | 79.14 | 5 | - | - | not_applicable |
| vf_test_0000145 | pika | 2/3/2 | 11 | 0.9442 | 0.00462 | 2.928 | 0.215 | 57.47 | 0 | 80.42 | 5 | - | - | not_applicable |
| vf_test_0000203 | pika | 3/3/3 | 14 | 0.9702 | 0.00956 | 2.964 | 0.81 | 27.16 | 0 | 118 | 2 | - | semantic_mismatch | not_applicable, semantic_mismatch |
| vf_test_0000234 | pika | 2/2/3 | 13 | 0.9121 | 0.00662 | 3.823 | 0.342 | 128.3 | 0 | 56.74 | 3 | - | - | not_applicable |
| vf_test_0000511 | pika | 3/3/3 | 14 | 0.9286 | 0.00606 | 3.739 | 0.42 | 146.1 | 0 | 67.7 | 5 | - | - | not_applicable |
| vf_test_0000781 | pika | 3/3/3 | 13 | 0.9962 | 0.00176 | 0.518 | 0.077 | 85.77 | 1 | 139.5 | 1 | - | semantic_mismatch | frozen, not_applicable, semantic_mismatch |
| vf_test_0000805 | pika | 3/3/2 | 12 | 0.9883 | 0.00194 | 0.694 | 0.082 | 43.84 | 0.9333 | 28.76 | 2 | - | semantic_mismatch | frozen, not_applicable, semantic_mismatch |
| vf_test_0001386 | pika | 3/3/3 | 13 | 0.9938 | 0.00326 | 0.848 | 0.39 | 567.6 | 0.6 | 39.02 | 1 | - | semantic_mismatch | frozen, not_applicable, semantic_mismatch |
| vf_test_0001608 | pika | 3/3/3 | 14 | 0.9024 | 0.00706 | 5.701 | 1.63 | 266 | 0 | 42.34 | 5 | - | - | not_applicable |
| vf_test_0001611 | pika | 3/2/2 | 12 | 0.7931 | 0.00947 | 7.054 | 0.808 | 93 | 0 | 69.01 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch |
| vf_test_0001697 | pika | 3/3/3 | 14 | 0.9788 | 0.0036 | 1.277 | 0.422 | 309.8 | 0.2667 | 73.79 | 2 | - | semantic_mismatch | not_applicable, semantic_mismatch |
| vf_test_0001732 | pika | 3/3/3 | 15 | 0.6138 | 0.04227 | 17.61 | 1.115 | 214 | 0 | 52.42 | 3 | - | - | not_applicable, subject_drift |
| vf_test_0002196 | pika | 3/3/1 | 12 | 0.9527 | 0.00406 | 1.098 | 0.184 | 15.62 | 0.4667 | 7.78 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch |
| vf_test_0002425 | pika | 2/3/2 | 13 | 0.9779 | 0.00261 | 1.485 | 0.087 | 106.7 | 0.4 | 100.8 | 5 | - | - | not_applicable |
| vf_test_0002588 | pika | 3/3/2 | 14 | 0.9155 | 0.01321 | 4.641 | 0.656 | 14.24 | 0 | 58.55 | 5 | - | - | not_applicable |
| vf_test_0002612 | pika | 3/3/3 | 13 | 0.992 | 0.00471 | 1.461 | 0.242 | 1225 | 0.2667 | 71.05 | 1 | - | semantic_mismatch, flicker | not_applicable, semantic_mismatch |
| vf_test_0002721 | pika | 3/3/3 | 13 | 0.9758 | 0.00226 | 1.237 | 0.158 | 43.38 | 0.3333 | 37.8 | 1 | - | semantic_mismatch, subject_drift | not_applicable, semantic_mismatch |
| vf_test_0002738 | pika | 3/3/1 | 10 | 0.8894 | 0.00846 | 5.746 | 1.382 | 14.13 | 0 | 144.1 | 1 | - | semantic_mismatch, subject_drift | not_applicable, semantic_mismatch |
| vf_test_0003021 | pika | 2/3/2 | 11 | 0.8861 | 0.00863 | 5.209 | 0.336 | 39 | 0 | 112.4 | 5 | - | - | not_applicable |
| vf_test_0003746 | pika | 2/3/2 | 12 | 0.8292 | 0.02341 | 8.581 | 1.253 | 40.78 | 0 | 83.4 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch |
| vf_test_0004059 | pika | 2/2/3 | 11 | 0.8661 | 0.0123 | 6.923 | 0.809 | 14.95 | 0 | 107.2 | 3 | - | - | not_applicable, subject_drift |
| vf_test_0004282 | pika | 3/3/3 | 14 | 0.913 | 0.02418 | 7.443 | 2.581 | 35.99 | 0 | 73.25 | 5 | - | - | not_applicable |
| vf_test_0004906 | pika | 3/3/2 | 12 | 0.9396 | 0.00475 | 3.496 | 0.288 | 118.8 | 0 | 108 | 3 | - | flicker | not_applicable |
| vf_test_0005171 | pika | 2/3/3 | 13 | 0.938 | 0.00548 | 3.378 | 0.162 | 54.67 | 0 | 76.46 | 5 | - | - | not_applicable |
| vf_test_0005184 | pika | 3/3/2 | 14 | 0.9501 | 0.00372 | 2.567 | 0.085 | 219.2 | 0 | 58.69 | 3 | - | - | not_applicable |
| vf_test_0005641 | pika | 2/2/2 | 11 | 0.9334 | 0.00752 | 3.481 | 0.209 | 182.5 | 0 | 123.5 | 5 | - | - | not_applicable |
| vf_test_0005799 | pika | 3/3/3 | 15 | 0.9606 | 0.00571 | 2.701 | 0.199 | 288.5 | 0 | 64.87 | 5 | - | - | not_applicable |
| vf_test_0006269 | pika | 2/3/1 | 9 | 0.9957 | 0.00245 | 0.647 | 0.106 | 653.6 | 0.7333 | 28.58 | 1 | - | semantic_mismatch, subject_drift | frozen, not_applicable, semantic_mismatch |
| vf_test_0006570 | pika | 3/3/1 | 9 | 0.9986 | 0.00468 | 0.36 | 0.007 | 4525 | 0.9333 | 146.2 | 5 | 1 | - | frozen, not_applicable, text_error |
| vf_test_0006655 | pika | 3/3/3 | 12 | 0.997 | 0.00165 | 0.459 | 0.056 | 110.4 | 1 | 74.7 | 5 | - | - | frozen, not_applicable |
| vf_test_0006762 | pika | 3/3/3 | 15 | 0.8129 | 0.00307 | 4.798 | 0.181 | 98.93 | 0 | 36.55 | 1 | - | semantic_mismatch, flicker | not_applicable, semantic_mismatch |
| vf_test_1000109 | t2vz | 1/2/1 | 8 | 0.8263 | 0.01673 | 11.42 | 4.9 | 384.4 | 0.0667 | 147.5 | 5 | - | - | not_applicable, subject_drift |
| vf_test_1000471 | t2vz | 1/1/2 | 8 | 0.6959 | 0.02077 | 16.12 | 1.9 | 527.3 | 0.0667 | 112 | 3 | - | - | not_applicable, subject_drift |
| vf_test_1000744 | t2vz | 1/2/2 | 9 | 0.8598 | 0.00685 | 9.092 | 3.213 | 206.5 | 0.0667 | 125.4 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_1000858 | t2vz | 1/2/2 | 9 | 0.4374 | 0.02431 | 31.56 | 4.778 | 3943 | 0.2 | 130 | 5 | - | - | not_applicable |
| vf_test_1001035 | t2vz | 1/2/2 | 9 | 0.6622 | 0.02536 | 15.14 | 4.041 | 2573 | 0.0667 | 70.8 | 3 | - | - | not_applicable, subject_drift |
| vf_test_1001263 | t2vz | 1/1/2 | 8 | 0.3078 | 0.03207 | 25.27 | 4.317 | 1580 | 0.0667 | 106.1 | 4 | - | - | not_applicable, subject_drift |
| vf_test_1001272 | t2vz | 1/1/2 | 8 | 0.7227 | 0.01394 | 12.64 | 2.565 | 426.5 | 0.0667 | 106.4 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_1001356 | t2vz | 1/1/2 | 8 | 0.372 | 0.02601 | 22.48 | 3.024 | 1828 | 0.0667 | 113.5 | 2 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_1001366 | t2vz | 1/1/2 | 8 | 0.59 | 0.03106 | 24.39 | 4.81 | 1728 | 0.0667 | 160.3 | 5 | - | - | not_applicable, subject_drift |
| vf_test_1001625 | t2vz | 1/2/1 | 8 | 0.5721 | 0.02184 | 15.47 | 5.569 | 238.4 | 0.1333 | 114.4 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_1001916 | t2vz | 1/1/2 | 8 | 0.5036 | 0.02379 | 19.23 | 3.133 | 702.7 | 0.0667 | 87.3 | 5 | - | - | not_applicable, subject_drift |
| vf_test_1002083 | t2vz | 1/1/2 | 8 | 0.2995 | 0.03054 | 27.8 | 3.96 | 2195 | 0.0667 | 55.27 | 4 | - | - | not_applicable, subject_drift |
| vf_test_1002369 | t2vz | 1/1/1 | 7 | 0.5199 | 0.02375 | 23.42 | 4.066 | 519.9 | 0.0667 | 109.1 | 2 | - | semantic_mismatch | not_applicable, semantic_mismatch |
| vf_test_1002436 | t2vz | 1/1/2 | 8 | 0.4774 | 0.02313 | 16.66 | 4.056 | 736.1 | 0.0667 | 98.87 | 5 | - | - | not_applicable, subject_drift |
| vf_test_1002491 | t2vz | 1/2/1 | 8 | 0.3739 | 0.02807 | 43.62 | 4.159 | 4240 | 0.2 | 128.5 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_1002565 | t2vz | 1/2/2 | 9 | 0.6821 | 0.01607 | 15.22 | 3.133 | 403 | 0.0667 | 122 | 3 | - | - | not_applicable, subject_drift |
| vf_test_1002748 | t2vz | 1/2/1 | 8 | 0.5501 | 0.02256 | 19.95 | 2.562 | 435.4 | 0.0667 | 91.64 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch |
| vf_test_1002899 | t2vz | 1/1/2 | 8 | 0.4844 | 0.0253 | 27.2 | 6.316 | 536.9 | 0.1333 | 124.9 | 1 | - | semantic_mismatch | flicker, not_applicable, semantic_mismatch, subject_drift |
| vf_test_1003649 | t2vz | 1/1/3 | 9 | 0.3571 | 0.02641 | 27.79 | 2.387 | 4123 | 0.2 | 84.3 | 2 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_1003660 | t2vz | 1/1/3 | 9 | 0.3429 | 0.02879 | 23.25 | 2.285 | 2794 | 0.0667 | 104.8 | 5 | - | - | not_applicable, subject_drift |
| vf_test_1003702 | t2vz | 1/1/3 | 9 | 0.2725 | 0.03267 | 28.81 | 3.034 | 3487 | 0.1333 | 90.21 | 1 | - | semantic_mismatch, subject_drift | not_applicable, semantic_mismatch, subject_drift |
| vf_test_1004206 | t2vz | 1/1/2 | 8 | 0.4925 | 0.0255 | 22.25 | 2.254 | 1556 | 0.0667 | 125.2 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_1004633 | t2vz | 1/1/3 | 9 | 0.7113 | 0.02313 | 12.7 | 2.171 | 176.2 | 0.0667 | 107.2 | 4 | - | - | not_applicable, subject_drift |
| vf_test_1004653 | t2vz | 1/1/3 | 9 | 0.1911 | 0.03693 | 29.46 | 3.273 | 3579 | 0.0667 | 83.88 | 3 | - | - | not_applicable, subject_drift |
| vf_test_1005423 | t2vz | 1/1/3 | 9 | 0.3811 | 0.02709 | 21.07 | 3.013 | 1888 | 0.0667 | 73.16 | 5 | - | - | not_applicable, subject_drift |
| vf_test_1006633 | t2vz | 1/1/2 | 9 | 0.5237 | 0.02413 | 18.32 | 6.489 | 1697 | 0.0667 | 115.5 | 5 | - | - | flicker, not_applicable, subject_drift |
| vf_test_1006820 | t2vz | 1/1/2 | 8 | 0.3236 | 0.01809 | 30.55 | 4.89 | 7341 | 0.2667 | 117.6 | 2 | - | semantic_mismatch | not_applicable, semantic_mismatch |
| vf_test_1006943 | t2vz | 1/1/2 | 8 | 0.438 | 0.02054 | 28.03 | 3.017 | 6034 | 0.2667 | 99.63 | 1 | - | semantic_mismatch, subject_drift | not_applicable, semantic_mismatch, subject_drift |
| vf_test_2000098 | vc2 | 3/3/3 | 15 | 0.8658 | 0.00788 | 7.356 | 0.282 | 508.2 | 0.2 | 125.7 | 5 | - | - | not_applicable |
| vf_test_2000225 | vc2 | 3/3/3 | 14 | 0.9251 | 0.01146 | 6.373 | 0.193 | 2622 | 0.2 | 114.2 | 5 | - | - | not_applicable |
| vf_test_2000380 | vc2 | 3/2/3 | 12 | 0.9879 | 0.00324 | 1.335 | 0.088 | 910.9 | 0.2 | 96.76 | 3 | 0.9597 | - | not_applicable, text_error |
| vf_test_2000558 | vc2 | 2/3/3 | 14 | 0.7927 | 0.01277 | 13.06 | 0.415 | 1203 | 0.2 | 91.55 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch |
| vf_test_2000623 | vc2 | 2/2/3 | 11 | 0.6777 | 0.0132 | 21.12 | 0.745 | 443.6 | 0.2 | 108.1 | 3 | - | - | not_applicable |
| vf_test_2000791 | vc2 | 3/3/3 | 14 | 0.8107 | 0.007 | 4.136 | 0.369 | 292.3 | 0.2 | 99.15 | 3 | - | - | not_applicable |
| vf_test_2000980 | vc2 | 3/3/3 | 14 | 0.8353 | 0.00748 | 3.27 | 0.425 | 117.2 | 0.2 | 113 | 5 | - | - | not_applicable, subject_drift |
| vf_test_2001186 | vc2 | 3/3/3 | 13 | 0.9751 | 0.0038 | 2.137 | 0.094 | 463.1 | 0.2 | 127.1 | 5 | - | - | not_applicable |
| vf_test_2001324 | vc2 | 3/3/3 | 15 | 0.883 | 0.0053 | 4.833 | 0.22 | 104.7 | 0.2 | 109.6 | 5 | - | - | not_applicable |
| vf_test_2001481 | vc2 | 3/2/1 | 10 | 0.7733 | 0.01232 | 10.35 | 0.608 | 475.4 | 0.2 | 109.4 | 1 | - | semantic_mismatch, subject_drift | not_applicable, semantic_mismatch |
| vf_test_2001594 | vc2 | 2/2/3 | 12 | 0.9415 | 0.00579 | 3.521 | 0.245 | 1145 | 0.2 | 101.8 | 5 | - | - | not_applicable |
| vf_test_2002051 | vc2 | 3/3/2 | 12 | 0.9036 | 0.00893 | 4.77 | 0.295 | 507 | 0.2 | 109.9 | 5 | - | - | not_applicable |
| vf_test_2002107 | vc2 | 3/3/3 | 14 | 0.8556 | 0.00972 | 7.72 | 0.563 | 712.1 | 0.2 | 115.3 | 5 | - | - | not_applicable |
| vf_test_2002229 | vc2 | 2/3/2 | 13 | 0.9104 | 0.00542 | 5.173 | 0.224 | 391.6 | 0.2 | 137.4 | 3 | - | - | not_applicable |
| vf_test_2002231 | vc2 | 3/3/1 | 13 | 0.8016 | 0.01026 | 9.366 | 0.228 | 619.3 | 0.2 | 117.7 | 2 | - | semantic_mismatch | not_applicable, semantic_mismatch |
| vf_test_2002330 | vc2 | 3/2/3 | 14 | 0.9313 | 0.00432 | 4.576 | 0.9 | 138.2 | 0.2 | 130.6 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch |
| vf_test_2002376 | vc2 | 2/3/3 | 14 | 0.8709 | 0.00863 | 8.194 | 0.365 | 220.3 | 0.2 | 113.5 | 3 | - | - | not_applicable |
| vf_test_2002540 | vc2 | 3/2/3 | 14 | 0.6921 | 0.01086 | 15.07 | 0.619 | 142.9 | 0.2 | 94.63 | 5 | - | - | not_applicable |
| vf_test_2002547 | vc2 | 3/3/3 | 15 | 0.7829 | 0.01253 | 8.948 | 0.305 | 965.6 | 0.2 | 120.4 | 3 | - | - | not_applicable |
| vf_test_2002753 | vc2 | 2/3/2 | 12 | 0.9841 | 0.00346 | 1.593 | 0.165 | 229.3 | 0.2 | 95.83 | 3 | - | - | not_applicable |
| vf_test_2002852 | vc2 | 3/2/2 | 12 | 0.9013 | 0.00889 | 5.488 | 0.499 | 987.1 | 0.2 | 86.9 | 5 | - | - | not_applicable |
| vf_test_2003138 | vc2 | 3/2/2 | 13 | 0.9022 | 0.00769 | 6.071 | 0.611 | 357.1 | 0.2 | 111.4 | 5 | - | - | not_applicable |
| vf_test_2003440 | vc2 | 3/3/3 | 14 | 0.8991 | 0.00787 | 5.271 | 0.261 | 535.4 | 0.2 | 91.95 | 5 | - | - | not_applicable |
| vf_test_2003670 | vc2 | 1/3/3 | 13 | 0.971 | 0.00308 | 1.898 | 0.096 | 185.1 | 0.2 | 121.2 | 5 | - | - | not_applicable |
| vf_test_2004932 | vc2 | 2/2/3 | 11 | 0.763 | 0.01349 | 11.46 | 1.345 | 626.8 | 0.2 | 93.69 | 3 | - | - | not_applicable, subject_drift |
| vf_test_2004947 | vc2 | 3/2/3 | 13 | 0.886 | 0.00522 | 6.674 | 0.295 | 167.9 | 0.2 | 111.8 | 5 | - | - | not_applicable |
| vf_test_2005169 | vc2 | 3/3/3 | 15 | 0.5869 | 0.00893 | 12.3 | 2.026 | 375.2 | 0.2 | 102.4 | 5 | - | - | not_applicable |
| vf_test_2005387 | vc2 | 3/3/3 | 14 | 0.8562 | 0.00795 | 5.257 | 0.062 | 709.1 | 0.2 | 87.95 | 1 | - | semantic_mismatch, subject_drift | not_applicable, semantic_mismatch |
| vf_test_2005543 | vc2 | 2/2/2 | 9 | 0.919 | 0.00426 | 2.423 | 0.044 | 352.9 | 0.2 | 84.54 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch |
| vf_test_2006646 | vc2 | 2/3/2 | 11 | 0.6086 | 0.01115 | 10.73 | 0.511 | 175.8 | 0.2 | 99.85 | 5 | - | - | not_applicable |
| vf_test_2006657 | vc2 | 1/2/3 | 10 | 0.8434 | 0.01195 | 7.548 | 0.152 | 1469 | 0.2 | 107.4 | 1 | - | semantic_mismatch, subject_drift | not_applicable, semantic_mismatch |
| vf_test_2006840 | vc2 | 2/3/3 | 14 | 0.9138 | 0.00585 | 5.281 | 0.946 | 104.2 | 0.2 | 140 | 5 | - | - | not_applicable |
| vf_test_2006901 | vc2 | 2/3/2 | 13 | 0.9366 | 0.0055 | 3.961 | 0.104 | 756.8 | 0.2 | 139.2 | 1 | - | semantic_mismatch, text_error | not_applicable, semantic_mismatch, subject_drift |
| vf_test_3000229 | ms | 2/1/2 | 10 | 0.6409 | 0.02429 | 22.56 | 2.956 | 412.4 | 0 | 121.4 | 5 | - | - | not_applicable, subject_drift |
| vf_test_3000287 | ms | 3/2/2 | 12 | 0.5562 | 0.02196 | 17.95 | 1.526 | 449.6 | 0 | 117.5 | 2 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_3000295 | ms | 3/2/2 | 12 | 0.9161 | 0.0162 | 5.739 | 0.786 | 1093 | 0 | 132 | 1 | - | semantic_mismatch, subject_drift | not_applicable, semantic_mismatch |
| vf_test_3000318 | ms | 3/2/1 | 10 | 0.7256 | 0.02242 | 11.35 | 0.316 | 1159 | 0 | 109.2 | 5 | - | - | not_applicable |
| vf_test_3000397 | ms | 2/2/1 | 8 | 0.9342 | 0.00962 | 3.724 | 0.101 | 701.7 | 0 | 106.9 | 3 | - | - | not_applicable |
| vf_test_3000464 | ms | 2/1/1 | 8 | 0.8937 | 0.00889 | 4.401 | 1.769 | 200 | 0 | 118.5 | 2 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_3000530 | ms | 2/1/2 | 10 | 0.3171 | 0.04347 | 44.01 | 1.87 | 1135 | 0 | 123.1 | 5 | - | - | not_applicable, subject_drift |
| vf_test_3000532 | ms | 2/1/3 | 11 | 0.6601 | 0.03685 | 27.61 | 9.065 | 2286 | 0 | 116.5 | 3 | - | text_error | flicker, not_applicable, subject_drift |
| vf_test_3000633 | ms | 2/3/1 | 8 | 0.9665 | 0.00741 | 2.578 | 0.12 | 684.5 | 0 | 120.2 | 3 | - | - | not_applicable |
| vf_test_3001363 | ms | 2/2/3 | 12 | 0.6488 | 0.02172 | 15.95 | 2.876 | 589 | 0 | 115.8 | 1 | - | semantic_mismatch, subject_drift | not_applicable, semantic_mismatch, subject_drift |
| vf_test_3001504 | ms | 1/1/1 | 7 | 0.1532 | 0.06465 | 29.67 | 2.208 | 624.9 | 0 | 122.2 | 1 | - | semantic_mismatch, subject_drift | not_applicable, semantic_mismatch, subject_drift |
| vf_test_3001521 | ms | 2/3/3 | 12 | 0.6211 | 0.01704 | 14.27 | 0.711 | 272.9 | 0 | 106.8 | 2 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_3001564 | ms | 1/2/2 | 10 | 0.8316 | 0.0183 | 11.02 | 0.501 | 1536 | 0 | 124 | 5 | - | - | not_applicable |
| vf_test_3001812 | ms | 2/1/1 | 8 | 0.5958 | 0.02475 | 14.88 | 0.974 | 873.4 | 0 | 125.7 | 5 | - | - | not_applicable, subject_drift |
| vf_test_3002204 | ms | 2/1/1 | 8 | 0.9594 | 0.01497 | 3.459 | 1.273 | 956.2 | 0 | 129.4 | 5 | - | - | not_applicable |
| vf_test_3002225 | ms | 2/1/1 | 8 | 0.4744 | 0.031 | 18.48 | 1.468 | 344 | 0 | 124.8 | 3 | - | - | not_applicable, subject_drift |
| vf_test_3002237 | ms | 3/2/3 | 14 | 0.4342 | 0.02767 | 23.18 | 2.303 | 779.2 | 0 | 103.9 | 5 | - | - | not_applicable, subject_drift |
| vf_test_3002312 | ms | 2/1/1 | 9 | 0.7118 | 0.03253 | 20.85 | 1.229 | 6255 | 0 | 133.9 | 3 | - | - | not_applicable, subject_drift |
| vf_test_3002527 | ms | 2/2/1 | 9 | 0.7273 | 0.01813 | 8.57 | 0.266 | 305.8 | 0 | 110.4 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_3002539 | ms | 2/3/3 | 12 | 0.846 | 0.02191 | 10.24 | 0.277 | 2008 | 0 | 118.7 | 5 | - | - | not_applicable |
| vf_test_3002561 | ms | 2/1/1 | 8 | 0.7785 | 0.02283 | 9.977 | 2.103 | 419.9 | 0 | 119.7 | 5 | - | - | not_applicable, subject_drift |
| vf_test_3002811 | ms | 2/1/1 | 8 | 0.7621 | 0.02457 | 12.1 | 1.097 | 179.5 | 0 | 117.4 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_3002821 | ms | 2/2/3 | 12 | 0.8348 | 0.0122 | 7.743 | 0.178 | 809.3 | 0 | 103 | 5 | - | - | not_applicable |
| vf_test_3002894 | ms | 2/2/2 | 11 | 0.5688 | 0.02887 | 9.252 | 1.362 | 134.3 | 0 | 123.8 | 5 | - | - | not_applicable, subject_drift |
| vf_test_3003218 | ms | 2/2/2 | 10 | 0.5934 | 0.01723 | 18.3 | 1.001 | 708.6 | 0 | 96.4 | 3 | - | - | not_applicable |
| vf_test_3003318 | ms | 3/3/1 | 13 | 0.8948 | 0.01093 | 6.396 | 0.206 | 700.7 | 0 | 118.4 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch |
| vf_test_3003801 | ms | 2/2/1 | 7 | 0.9773 | 0.01002 | 3.655 | 0.154 | 3910 | 0 | 126.8 | 1 | - | semantic_mismatch, subject_drift, flicker | not_applicable, semantic_mismatch |
| vf_test_3005372 | ms | 1/2/3 | 10 | 0.6784 | 0.03604 | 20.73 | 7.583 | 347.1 | 0 | 121.7 | 1 | - | semantic_mismatch | flicker, not_applicable, semantic_mismatch, subject_drift |
| vf_test_3005546 | ms | 2/2/3 | 11 | 0.289 | 0.02935 | 25.98 | 1.704 | 459.8 | 0 | 114.8 | 5 | - | - | not_applicable, subject_drift |
| vf_test_3005701 | ms | 1/2/1 | 7 | 0.9604 | 0.01112 | 4.176 | 0.102 | 2984 | 0 | 108.5 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch |
| vf_test_3005976 | ms | 1/1/2 | 8 | 0.3134 | 0.03949 | 40.02 | 2.547 | 788.8 | 0 | 111.3 | 5 | - | - | not_applicable, subject_drift |
| vf_test_3005993 | ms | 2/2/2 | 9 | 0.9661 | 0.00706 | 2.803 | 0.145 | 895.4 | 0 | 102.2 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch |
| vf_test_3006400 | ms | 2/3/2 | 12 | 0.5625 | 0.0264 | 22.68 | 0.615 | 3162 | 0 | 116.5 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch |
| vf_test_3006470 | ms | 1/1/3 | 9 | 0.3761 | 0.05345 | 25.02 | 2.321 | 691.3 | 0 | 111.2 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_3006890 | ms | 2/3/2 | 11 | 0.967 | 0.00544 | 1.838 | 0.27 | 335.9 | 0 | 118.9 | 3 | - | - | not_applicable |
| vf_test_4000066 | lavie_base | 2/2/3 | 13 | 0.5706 | 0.08415 | 35.85 | 15.03 | 5772 | 0.1333 | 85.5 | 3 | - | text_error | flicker, not_applicable, subject_drift |
| vf_test_4000117 | lavie_base | 3/3/3 | 15 | 0.9708 | 0.00585 | 2.127 | 0.384 | 736.7 | 0.1333 | 29.86 | 5 | - | - | not_applicable |
| vf_test_4000159 | lavie_base | 2/2/1 | 11 | 0.8833 | 0.00776 | 5.947 | 0.407 | 718.1 | 0 | 200.6 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_4000326 | lavie_base | 3/3/3 | 13 | 0.9992 | 0.00035 | 0.103 | 0.026 | 1946 | 1 | 33.63 | 2 | - | semantic_mismatch, flicker | frozen, not_applicable, semantic_mismatch |
| vf_test_4000393 | lavie_base | 3/2/3 | 14 | 0.4141 | 0.05114 | 31.27 | 6.58 | 1579 | 0.0667 | 141.1 | 2 | - | semantic_mismatch | flicker, not_applicable, semantic_mismatch, subject_drift |
| vf_test_4000455 | lavie_base | 3/3/3 | 15 | 0.8106 | 0.00547 | 6.203 | 1.892 | 460.9 | 0 | 24.98 | 5 | - | - | not_applicable, subject_drift |
| vf_test_4000498 | lavie_base | 3/3/1 | 13 | 0.9849 | 0.00088 | 0.671 | 0.107 | 389.5 | 0.8667 | 100.9 | 1 | - | semantic_mismatch | frozen, not_applicable, semantic_mismatch |
| vf_test_4000507 | lavie_base | 2/2/3 | 13 | 0.6591 | 0.01214 | 8.8 | 0.551 | 1314 | 0.0667 | 45.14 | 5 | - | - | not_applicable, subject_drift |
| vf_test_4000524 | lavie_base | 3/3/3 | 15 | 0.6221 | 0.01544 | 19.78 | 3.605 | 1111 | 0 | 130.6 | 5 | - | - | not_applicable |
| vf_test_4000970 | lavie_base | 3/2/3 | 13 | 0.3018 | 0.0376 | 35.55 | 8.683 | 801.1 | 0 | 42.51 | 4 | - | - | flicker, not_applicable, subject_drift |
| vf_test_4000997 | lavie_base | 3/3/3 | 14 | 0.9086 | 0.00263 | 4.544 | 0.272 | 211.5 | 0 | 33.39 | 1 | - | semantic_mismatch, subject_drift | not_applicable, semantic_mismatch |
| vf_test_4001055 | lavie_base | 3/3/2 | 12 | 0.8027 | 0.00631 | 4.046 | 0.064 | 1360 | 0 | 37.44 | 3 | - | - | not_applicable |
| vf_test_4001080 | lavie_base | 3/1/3 | 13 | 0.9579 | 0.00344 | 1.973 | 0.273 | 249.7 | 0.3333 | 122.5 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch |
| vf_test_4001137 | lavie_base | 3/3/3 | 15 | 0.9122 | 0.01091 | 5.658 | 0.159 | 4965 | 0 | 95.05 | 1 | - | semantic_mismatch, subject_drift | not_applicable, semantic_mismatch |
| vf_test_4001144 | lavie_base | 2/2/1 | 11 | 0.4614 | 0.05743 | 40.29 | 11.35 | 201.4 | 0 | 78.09 | 3 | - | - | flicker, not_applicable, subject_drift |
| vf_test_4001241 | lavie_base | 3/3/3 | 13 | 0.9126 | 0.00657 | 3.578 | 0.113 | 862.8 | 0 | 118.8 | 5 | - | - | not_applicable |
| vf_test_4001412 | lavie_base | 2/2/2 | 12 | 0.5493 | 0.01296 | 21.64 | 1.588 | 211.8 | 0 | 127.3 | 3 | - | - | not_applicable, subject_drift |
| vf_test_4001518 | lavie_base | 3/3/3 | 15 | 0.5069 | 0.05944 | 44.64 | 40.42 | 321.5 | 0 | 63.4 | 1 | - | semantic_mismatch | flicker, not_applicable, semantic_mismatch, subject_drift |
| vf_test_4001637 | lavie_base | 3/2/3 | 14 | 0.763 | 0.00952 | 11.27 | 0.765 | 230.3 | 0 | 78.95 | 1 | - | semantic_mismatch, subject_drift | not_applicable, semantic_mismatch |
| vf_test_4001899 | lavie_base | 2/1/1 | 10 | 0.7991 | 0.05546 | 23.27 | 10.4 | 1909 | 0.6667 | 132.3 | 1 | - | semantic_mismatch, text_error | flicker, frozen, not_applicable, semantic_mismatch, subject_drift |
| vf_test_4002910 | lavie_base | 2/3/3 | 13 | 0.9527 | 0.00374 | 2.502 | 0.857 | 175.8 | 0 | 155.7 | 3 | - | - | not_applicable |
| vf_test_4003301 | lavie_base | 2/2/1 | 9 | 0.4581 | 0.02383 | 17.77 | 0.301 | 2401 | 0 | 115.2 | 1 | - | semantic_mismatch, subject_drift | not_applicable, semantic_mismatch, subject_drift |
| vf_test_4003317 | lavie_base | 2/3/3 | 14 | 0.9199 | 0.01839 | 5.769 | 3.109 | 1147 | 0 | 140.7 | 3 | - | - | not_applicable |
| vf_test_4003452 | lavie_base | 3/3/3 | 15 | 0.9287 | 0.00235 | 1.471 | 0.074 | 198.8 | 0.0667 | 9.88 | 3 | - | - | not_applicable |
| vf_test_4004321 | lavie_base | 2/2/2 | 11 | 0.6584 | 0.0276 | 19.96 | 8.934 | 334.2 | 0 | 171.2 | 1 | - | semantic_mismatch, subject_drift | flicker, not_applicable, semantic_mismatch, subject_drift |
| vf_test_4004564 | lavie_base | 2/2/3 | 13 | 0.9015 | 0.00859 | 5.205 | 1.74 | 818.7 | 0 | 181.2 | 3 | - | - | low_quality, not_applicable |
| vf_test_4004604 | lavie_base | 1/1/1 | 8 | 0.6726 | 0.03208 | 20.46 | 7.285 | 305.7 | 0 | 170.2 | 1 | - | semantic_mismatch | flicker, low_quality, not_applicable, semantic_mismatch |
| vf_test_4004766 | lavie_base | 3/3/3 | 14 | 0.5512 | 0.02619 | 36.22 | 7.184 | 2227 | 0 | 75.34 | 5 | - | - | flicker, not_applicable, subject_drift |
| vf_test_5000070 | anidiff | 3/2/1 | 12 | 0.7664 | 0.01319 | 9.511 | 0.828 | 262.8 | 0.0667 | 146.2 | 2 | - | semantic_mismatch | not_applicable, semantic_mismatch |
| vf_test_5000283 | anidiff | 3/1/2 | 10 | 0.4494 | 0.05932 | 50.38 | 5.047 | 172 | 0.0667 | 133.4 | 2 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_5000289 | anidiff | 3/1/3 | 11 | 0.7809 | 0.01146 | 10.37 | 1.182 | 161.6 | 0.0667 | 55.94 | 5 | - | - | not_applicable |
| vf_test_5000365 | anidiff | 2/1/3 | 10 | 0.6108 | 0.0366 | 43.48 | 12.16 | 252.4 | 0.0667 | 113.3 | 5 | - | - | flicker, not_applicable, subject_drift |
| vf_test_5000831 | anidiff | 3/3/1 | 10 | 0.9638 | 0.00369 | 1.993 | 0.104 | 127.2 | 0.0667 | 93.81 | 1 | - | semantic_mismatch, subject_drift | not_applicable, semantic_mismatch |
| vf_test_5000852 | anidiff | 2/2/3 | 12 | 0.8362 | 0.00888 | 5.259 | 0.42 | 149.7 | 0.0667 | 84.52 | 1 | - | semantic_mismatch, flicker | not_applicable, semantic_mismatch |
| vf_test_5000990 | anidiff | 3/2/3 | 13 | 0.8721 | 0.00876 | 5.36 | 0.174 | 436 | 0.0667 | 100.3 | 3 | - | - | not_applicable |
| vf_test_5001522 | anidiff | 2/3/2 | 12 | 0.9045 | 0.00506 | 2.814 | 0.139 | 336 | 0.0667 | 53.98 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch |
| vf_test_5001820 | anidiff | 3/2/1 | 10 | 0.8265 | 0.00762 | 5.357 | 0.557 | 680.8 | 0.0667 | 91.53 | 5 | - | - | not_applicable |
| vf_test_6000039 | lvdm | 1/1/3 | 9 | 0.6134 | 0.03349 | 23.23 | 3.351 | 1870 | 0 | 120.1 | 5 | - | - | not_applicable, subject_drift |
| vf_test_6000051 | lvdm | 1/1/3 | 9 | 0.647 | 0.02239 | 15.67 | 1.277 | 1153 | 0 | 151.2 | 5 | - | - | not_applicable, subject_drift |
| vf_test_6000269 | lvdm | 1/1/1 | 7 | 0.2904 | 0.07088 | 59.24 | 12.62 | 2108 | 0 | 125.3 | 1 | - | semantic_mismatch, subject_drift, flicker, text_error | flicker, not_applicable, semantic_mismatch, subject_drift |
| vf_test_6000307 | lvdm | 3/1/3 | 11 | 0.6537 | 0.02611 | 26.59 | 3.457 | 686.7 | 0 | 108.2 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_6000388 | lvdm | 2/1/3 | 10 | 0.5825 | 0.04697 | 29.08 | 8.801 | 3491 | 0 | 111.6 | 1 | - | semantic_mismatch | flicker, not_applicable, semantic_mismatch, subject_drift |
| vf_test_6000446 | lvdm | 1/2/3 | 10 | 0.6881 | 0.02991 | 23.85 | 4.609 | 1145 | 0 | 141.9 | 3 | - | - | not_applicable, subject_drift |
| vf_test_6000545 | lvdm | 1/2/3 | 10 | 0.9098 | 0.02235 | 10.83 | 5.383 | 3790 | 0 | 126.5 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch |
| vf_test_6000693 | lvdm | 2/1/1 | 8 | 0.5283 | 0.0352 | 33.29 | 3.075 | 2010 | 0 | 123.3 | 2 | - | semantic_mismatch, subject_drift, text_error | not_applicable, semantic_mismatch, subject_drift |
| vf_test_6000707 | lvdm | 1/1/3 | 9 | 0.4284 | 0.05287 | 36.7 | 9.787 | 3272 | 0 | 130.4 | 5 | - | - | flicker, not_applicable, subject_drift |
| vf_test_6000890 | lvdm | 1/1/3 | 8 | 0.745 | 0.02675 | 27.41 | 9.157 | 1063 | 0 | 118.9 | 5 | - | - | flicker, not_applicable, subject_drift |
| vf_test_6001069 | lvdm | 2/2/3 | 11 | 0.7153 | 0.0309 | 12.45 | 4.57 | 782.1 | 0 | 128.4 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_6001115 | lvdm | 2/3/3 | 12 | 0.3469 | 0.05118 | 40.76 | 3.426 | 4288 | 0 | 112.4 | 3 | - | text_error | not_applicable, subject_drift |
| vf_test_6001310 | lvdm | 1/2/3 | 10 | 0.3629 | 0.03336 | 32.68 | 1.929 | 1356 | 0 | 129.1 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_6001416 | lvdm | 1/3/2 | 9 | 0.8452 | 0.012 | 12.43 | 1.653 | 1003 | 0 | 144 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_6001468 | lvdm | 1/3/3 | 11 | 0.6568 | 0.01938 | 24.7 | 2.644 | 1636 | 0 | 122.7 | 5 | - | - | not_applicable, subject_drift |
| vf_test_6001510 | lvdm | 3/2/3 | 12 | 0.3626 | 0.09394 | 66.31 | 38.82 | 2064 | 0 | 131 | 1 | - | semantic_mismatch | flicker, not_applicable, semantic_mismatch, subject_drift |
| vf_test_6001604 | lvdm | 1/2/3 | 9 | 0.8328 | 0.02664 | 14.54 | 1.968 | 4538 | 0 | 109.8 | 5 | - | - | not_applicable |
| vf_test_6001625 | lvdm | 1/2/3 | 10 | 0.4161 | 0.04025 | 30.03 | 7.805 | 1378 | 0 | 113.3 | 4 | - | - | flicker, not_applicable, subject_drift |
| vf_test_6001774 | lvdm | 1/2/2 | 9 | 0.7508 | 0.0302 | 20.12 | 2.873 | 4531 | 0 | 144.4 | 1 | - | semantic_mismatch, text_error | not_applicable, semantic_mismatch, subject_drift |
| vf_test_6001911 | lvdm | 1/1/3 | 9 | 0.7026 | 0.0262 | 19.53 | 1.97 | 1462 | 0 | 140.6 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_6002337 | lvdm | 1/2/3 | 10 | 0.3963 | 0.04487 | 24.17 | 1.059 | 3081 | 0 | 96.27 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_6002885 | lvdm | 2/2/3 | 11 | 0.4573 | 0.03584 | 32.74 | 5.013 | 963.4 | 0 | 123 | 1 | - | semantic_mismatch, subject_drift | not_applicable, semantic_mismatch, subject_drift |
| vf_test_6003225 | lvdm | 1/1/1 | 7 | 0.4804 | 0.0386 | 26.33 | 4.589 | 1047 | 0 | 129.8 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_6003277 | lvdm | 1/3/1 | 9 | 0.6723 | 0.03567 | 21.9 | 0.872 | 6033 | 0 | 107.5 | 2 | - | semantic_mismatch, subject_drift | not_applicable, semantic_mismatch |
| vf_test_6003329 | lvdm | 1/1/2 | 8 | 0.6542 | 0.0361 | 24.01 | 2.704 | 1317 | 0 | 117.3 | 3 | - | - | not_applicable, subject_drift |
| vf_test_6004540 | lvdm | 1/2/1 | 8 | 0.4188 | 0.04407 | 31.13 | 1.525 | 3903 | 0 | 108 | 3 | - | text_error | not_applicable, subject_drift |
| vf_test_6004601 | lvdm | 1/2/2 | 9 | 0.7483 | 0.02775 | 17.27 | 3.708 | 1253 | 0 | 134.1 | 3 | - | - | not_applicable |
| vf_test_6004924 | lvdm | 1/1/1 | 7 | 0.24 | 0.1093 | 83.71 | 44.5 | 781.8 | 0 | 125.5 | 1 | - | semantic_mismatch, subject_drift, text_error | flicker, not_applicable, semantic_mismatch, subject_drift |
| vf_test_7000018 | hotshot | 2/3/3 | 14 | 0.6027 | 0.01389 | 9.005 | 0.255 | 1038 | 0 | 63.98 | 5 | - | - | not_applicable |
| vf_test_7000117 | hotshot | 2/3/3 | 14 | 0.8522 | 0.00813 | 3.907 | 0.215 | 136.1 | 0 | 65.04 | 3 | - | - | not_applicable |
| vf_test_7000214 | hotshot | 3/3/2 | 13 | 0.9742 | 0.00232 | 1.579 | 0.117 | 23.26 | 0 | 171.9 | 5 | - | - | not_applicable |
| vf_test_7000308 | hotshot | 3/3/3 | 15 | 0.8655 | 0.00894 | 5.153 | 0.135 | 363.9 | 0 | 86.95 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch |
| vf_test_7000492 | hotshot | 2/3/3 | 13 | 0.5692 | 0.01426 | 9.412 | 0.3 | 641 | 0 | 148.9 | 5 | - | - | not_applicable |
| vf_test_7000651 | hotshot | 2/2/3 | 13 | 0.434 | 0.03531 | 27.2 | 1.253 | 940.5 | 0 | 141.9 | 5 | - | - | not_applicable, subject_drift |
| vf_test_7000792 | hotshot | 3/2/2 | 13 | 0.8818 | 0.00564 | 4.414 | 0.208 | 32.63 | 0 | 175.9 | 5 | - | - | not_applicable |
| vf_test_7000837 | hotshot | 2/2/1 | 10 | 0.2609 | 0.02964 | 19.48 | 1.318 | 2544 | 0 | 66.12 | 3 | - | - | not_applicable, subject_drift |
| vf_test_7001056 | hotshot | 3/3/2 | 14 | 0.7135 | 0.01028 | 7.968 | 0.818 | 229.9 | 0 | 31.78 | 5 | - | - | not_applicable |
| vf_test_7001211 | hotshot | 2/2/1 | 11 | 0.8306 | 0.01824 | 9.133 | 4.116 | 129.3 | 0 | 66.47 | 5 | - | - | not_applicable |
| vf_test_7001407 | hotshot | 2/3/3 | 14 | 0.5169 | 0.02636 | 15.91 | 1.223 | 414.5 | 0 | 129.2 | 3 | - | - | not_applicable, subject_drift |
| vf_test_7001486 | hotshot | 2/3/2 | 13 | 0.656 | 0.01327 | 10.22 | 0.274 | 569.6 | 0 | 93.17 | 5 | - | - | not_applicable |
| vf_test_7001704 | hotshot | 2/2/1 | 10 | 0.5789 | 0.01754 | 9.823 | 1.759 | 558.1 | 0 | 47.87 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_7001885 | hotshot | 2/2/3 | 12 | 0.5454 | 0.02551 | 15.7 | 2.944 | 191.9 | 0 | 114.4 | 5 | - | - | not_applicable, subject_drift |
| vf_test_7001927 | hotshot | 2/2/2 | 12 | 0.8175 | 0.018 | 9.861 | 2.005 | 150 | 0 | 109.8 | 2 | - | semantic_mismatch, flicker | not_applicable, semantic_mismatch, subject_drift |
| vf_test_7001977 | hotshot | 2/2/3 | 13 | 0.5532 | 0.01715 | 12.37 | 0.702 | 194 | 0 | 85.26 | 5 | - | - | not_applicable |
| vf_test_7002235 | hotshot | 2/2/3 | 11 | 0.5146 | 0.01898 | 12.42 | 0.318 | 1020 | 0 | 76.47 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_7002366 | hotshot | 3/2/1 | 11 | 0.8635 | 0.00672 | 4.004 | 0.12 | 1024 | 0 | 191.6 | 5 | - | - | not_applicable |
| vf_test_7002485 | hotshot | 1/1/3 | 9 | 0.6996 | 0.03378 | 18.98 | 2.644 | 70.58 | 0 | 106 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_7002872 | hotshot | 3/3/3 | 15 | 0.9268 | 0.00643 | 4.723 | 4.314 | 27.52 | 0 | 14.94 | 1 | - | semantic_mismatch, subject_drift | not_applicable, semantic_mismatch |
| vf_test_7003310 | hotshot | 2/3/3 | 12 | 0.3957 | 0.03705 | 23.8 | 2.034 | 1278 | 0 | 55.87 | 5 | - | - | not_applicable, subject_drift |
| vf_test_7003706 | hotshot | 2/3/3 | 13 | 0.9264 | 0.01319 | 5.19 | 3.557 | 204.3 | 0 | 59.72 | 5 | - | flicker | not_applicable |
| vf_test_7003885 | hotshot | 2/2/3 | 13 | 0.8333 | 0.0075 | 5.163 | 0.374 | 153.9 | 0 | 97.34 | 5 | - | - | not_applicable |
| vf_test_7003976 | hotshot | 1/3/1 | 9 | 0.5914 | 0.01366 | 10.3 | 0.504 | 506.1 | 0 | 103.4 | 5 | - | - | not_applicable |
| vf_test_7004328 | hotshot | 3/1/3 | 12 | 0.7511 | 0.01215 | 8.577 | 0.714 | 89.88 | 0 | 87.95 | 1 | - | semantic_mismatch, subject_drift | not_applicable, semantic_mismatch |
| vf_test_7004531 | hotshot | 2/2/3 | 13 | 0.6661 | 0.01651 | 9.648 | 0.363 | 2170 | 0 | 33.83 | 3 | - | - | not_applicable |
| vf_test_8000101 | zs_576w | 1/2/2 | 8 | 0.7186 | 0.01718 | 19.52 | 0.973 | 621.4 | 0.4 | 132.1 | 3 | - | text_error | not_applicable, subject_drift |
| vf_test_8000234 | zs_576w | 1/1/2 | 8 | 0.5892 | 0.02241 | 23.71 | 1.516 | 582.6 | 0.2667 | 106.5 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_8000452 | zs_576w | 1/1/2 | 8 | 0.7859 | 0.02462 | 14.72 | 0.743 | 1314 | 0.3333 | 123.9 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_8000454 | zs_576w | 1/1/2 | 8 | 0.6738 | 0.01875 | 18.36 | 0.344 | 1031 | 0.3333 | 120.2 | 3 | - | - | not_applicable |
| vf_test_8000719 | zs_576w | 1/1/1 | 7 | 0.4867 | 0.03518 | 30.1 | 1.174 | 890.1 | 0.2667 | 119.9 | 1 | - | semantic_mismatch, subject_drift | not_applicable, semantic_mismatch, subject_drift |
| vf_test_8000761 | zs_576w | 1/2/2 | 9 | 0.5046 | 0.03435 | 32.24 | 1.26 | 348.2 | 0.3333 | 106.5 | 5 | - | - | not_applicable, subject_drift |
| vf_test_8000783 | zs_576w | 1/2/2 | 9 | 0.5799 | 0.02246 | 28.62 | 1.563 | 619.1 | 0.4 | 114.2 | 1 | - | semantic_mismatch, text_error | not_applicable, semantic_mismatch, subject_drift |
| vf_test_8001551 | zs_576w | 1/2/1 | 8 | 0.5988 | 0.03866 | 30.61 | 2.198 | 1299 | 0.2667 | 104.2 | 5 | - | - | not_applicable |
| vf_test_8001625 | zs_576w | 1/2/2 | 8 | 0.6461 | 0.03329 | 31.65 | 0.746 | 1696 | 0.2667 | 105.8 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch |
| vf_test_8001688 | zs_576w | 3/1/1 | 9 | 0.6801 | 0.01216 | 20.09 | 0.843 | 1305 | 0.2667 | 129.2 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch |
| vf_test_8003316 | zs_576w | 1/2/3 | 11 | 0.6787 | 0.02076 | 14.76 | 0.454 | 1033 | 0.3333 | 127.1 | 5 | - | - | not_applicable |
| vf_test_8003500 | zs_576w | 1/1/2 | 6 | 0.7345 | 0.01923 | 16.25 | 1.165 | 851.3 | 0.3333 | 119.3 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_8003897 | zs_576w | 1/2/2 | 10 | 0.4731 | 0.02554 | 30.31 | 1.418 | 817.5 | 0.2667 | 120.7 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch, subject_drift |
| vf_test_9000025 | fastsvd | 4/4/4 | 20 | 0.7687 | 0.00845 | 8.711 | 0.947 | 220.8 | 0.1333 | 53.29 | 5 | - | - | not_applicable |
| vf_test_9000032 | fastsvd | 2/1/3 | 10 | 0.736 | 0.01072 | 8.665 | 0.603 | 173.6 | 0.1333 | 68.78 | 5 | - | - | not_applicable |
| vf_test_9000142 | fastsvd | 1/1/3 | 9 | 0.7639 | 0.00897 | 10.29 | 0.333 | 690.8 | 0.1333 | 75.52 | 5 | - | - | not_applicable |
| vf_test_9000228 | fastsvd | 4/4/4 | 20 | 0.7937 | 0.0107 | 9.863 | 0.805 | 1582 | 0.1333 | 116.7 | 5 | - | - | not_applicable |
| vf_test_9000281 | fastsvd | 1/1/3 | 9 | 0.7829 | 0.01158 | 8.223 | 0.515 | 810.3 | 0.1333 | 82.44 | 3 | - | - | not_applicable |
| vf_test_9000432 | fastsvd | 3/3/3 | 14 | 0.8606 | 0.01223 | 7.702 | 0.576 | 241.2 | 0.1333 | 72.68 | 5 | - | - | not_applicable |
| vf_test_9000758 | fastsvd | 3/3/3 | 15 | 0.6928 | 0.00773 | 9.132 | 0.35 | 295 | 0.1333 | 130.5 | 5 | - | - | not_applicable |
| vf_test_9000913 | fastsvd | 4/4/4 | 20 | 0.8327 | 0.00738 | 5.289 | 0.314 | 555.9 | 0.1333 | 73.87 | 5 | - | - | not_applicable |
| vf_test_s000030 | sora | 4/2/1 | 15 | 0.3022 | 0.0806 | 49.05 | 13.44 | 34.04 | 0 | 80.21 | 5 | - | - | flicker, not_applicable, subject_drift |
| vf_test_s000089 | sora | 4/4/1 | 17 | 0.5469 | 0.02875 | 37.55 | 28.65 | 194.9 | 0.1333 | 55.18 | 1 | - | semantic_mismatch, subject_drift | flicker, not_applicable, semantic_mismatch, subject_drift |
| vf_test_s000104 | sora | 4/4/1 | 17 | 0.7441 | 0.00857 | 14.05 | 3.244 | 1326 | 0.1333 | 66.33 | 1 | - | semantic_mismatch | not_applicable, semantic_mismatch |
| vf_test_s000228 | sora | 4/4/4 | 20 | 0.9472 | 0.00654 | 3.157 | 0.127 | 894.1 | 0.2667 | 63.35 | 5 | - | - | not_applicable |
| vf_test_s000281 | sora | 4/4/4 | 20 | 0.5081 | 0.01898 | 20.28 | 4.358 | 159.7 | 0.1333 | 89.61 | 5 | - | - | not_applicable, subject_drift |
| vf_test_s000758 | sora | 4/4/1 | 17 | 0.5741 | 0.01846 | 12.19 | 0.516 | 926 | 0.1333 | 67.36 | 5 | - | - | not_applicable |
| vf_test_s000913 | sora | 4/4/4 | 20 | 0.4222 | 0.01592 | 21.54 | 0.509 | 1493 | 0.1333 | 96.63 | 5 | - | - | not_applicable |

## 2. 指标分布

| 指标 | n | mean | min | max |
|---|---|---|---|---|
| T1.1_frame_ssim | 246 | 0.7124 | 0.1532 | 0.9992 |
| T1.2_flow_warp_error | 246 | 0.0198 | 0.0003 | 0.1093 |
| T1.3_temporal_jitter | 246 | 14.8936 | 0.103 | 83.706 |
| T1.4_flicker | 246 | 2.582 | 0.007 | 44.496 |
| T4.1_sharpness | 246 | 1049.3169 | 14.126 | 7341.386 |
| T4.2_frozen_ratio | 246 | 0.1087 | 0.0 | 1.0 |
| T4.3_exposure | 246 | 102.8622 | 7.78 | 200.6 |
| T3.2_vlm_rubric | 246 | 3.061 | 1.0 | 5.0 |
| T5.1_ocr_cer | 2 | 0.9798 | 0.9597 | 1.0 |

**flag 计数**：`flicker`=27，`frozen`=9，`low_quality`=2，`not_applicable`=492，`semantic_mismatch`=100，`subject_drift`=108，`text_error`=2

## 3. 探索性相关性（样本量小，仅作 sanity check）

| 对比 | Spearman ρ | p |
|---|---|---|
| human_temporal_consistency_vs_T1.1_frame_ssim | 0.481 | 0.0 |
| human_temporal_consistency_vs_T1.2_flow_warp_error | -0.551 | 0.0 |
| human_temporal_consistency_vs_T1.3_temporal_jitter | -0.528 | 0.0 |
| human_temporal_consistency_vs_T1.4_flicker | -0.49 | 0.0 |
| human_visual_quality_vs_T4.1_sharpness | -0.381 | 0.0 |
| human_visual_quality_vs_T4.2_frozen_ratio | 0.08 | 0.211 |
| human_dynamic_degree_vs_T1.3_temporal_jitter | 0.412 | 0.0 |
| human_dynamic_degree_vs_T4.2_frozen_ratio | -0.05 | 0.432 |
| human_t2v_alignment_vs_T3.2_vlm_prompt_alignment | 0.243 | 0.0 |
| human_t2v_alignment_vs_T2.1_frame_frame_similarity | 0.157 | 0.014 |
| human_temporal_consistency_vs_T2.1_frame_frame_similarity | 0.544 | 0.0 |
| human_visual_quality_vs_T2.1_frame_frame_similarity | 0.463 | 0.0 |
| human_score_sum_vs_T2.1_frame_frame_similarity | 0.441 | 0.0 |
| human_score_sum_vs_T3.2_vlm_prompt_alignment | 0.243 | 0.0 |

> 注意：n=246 的相关系数只用于检查方向是否合理（如 flow_err 应与人工 temporal_consistency 负相关），不能直接作为最终结论。

## 4. 全量 T3.2 语义检测与 T2.1 主体漂移 flag 分析

- **T3.2 覆盖**：246/246 条完成打分（缺 0 条：[] ）；`prompt_alignment` 分布 {'1.0': 82, '2.0': 18, '3.0': 45, '4.0': 5, '5.0': 96}。
- **T3.2 无 prompt 样本**：2 条（['vf_test_7002366', 'vf_test_7003885']）源数据无 prompt，改为只评 `subject_consistency` / `temporal_quality` / `artifact_level` 三维并取均值，不评 `prompt_alignment`、不标 `semantic_mismatch`；口径缺陷：静止视频（帧间完全无变化）在无 prompt 时会被判 `temporal_quality=5`，属已知偏差。
- **T3.2 semantic_mismatch flag**：**100/246**（40.7%）；VLM 全部标签计数 {'semantic_mismatch': 100, 'flicker': 9, 'subject_drift': 27, 'text_error': 12}。
- **按人工 text_to_video_alignment 分桶的均值 pa**：≤1 分 n=53 mean=2.36；≤2 分 n=122 mean=2.72；>2 分 n=124 mean=3.4；Spearman ρ=0.243。
- **按人工总分分桶的 flag 阳性率**：总分≤10 n=104 52% / > 10 n=142 32%；总分≤14 n=220 42% / > 14 n=26 27%。
- **分歧**：VLM 判 semantic_mismatch 但人工 align≥3 的有 **39** 条；VLM 未判 semantic_mismatch 但人工 align≤2 的有 **61** 条。说明全量分布下 T3.2 语义检测与人工对齐分只有弱相关，**不能直接当硬门禁**；dev10 的 P/R/F1=1.0 是小样本过拟合。
- **T2.1 subject_drift flag**：**108/246**（43.9%）；按人工总分≤10 / >10 阳性率 67% / 27%；与人工 temporal_consistency ρ=0.544、与人工 alignment ρ=0.157；阈值 0.976 来自 dev10（n=10），全量 60 条阳性率偏高，需扩标后重新校准（不建议未校准前当硬门禁）。
- **结论**：n=60 且全量无人工单条标签（只有 1–4 维度分），flag 阳性率只说明触发频率，不等于准确率；T3.2 在 dev10 的 P/R/F1=1.0 属 n=10 过拟合，全量下与人工对齐分仅弱相关。

## 4.5 T5.1 文字渲染 OCR CER

- 适用样本 **2** 条（prompt 能抽出期望文字）；其中 `text_missing`（画面未检出任何文字）**1** 条、`text_error`（CER>0.05）**2** 条；平均 CER **0.9798**。

| clip_id | 期望文字（截断） | CER | WER | 检出帧 | text_missing | flag |
|---|---|---:|---:|---:|---|---|
| `vf_test_0006570` | covers shrift: comic sans | 1.0000 | 1.0000 | 0 | 是 | text_error |
| `vf_test_2000380` | In this temple, as in the hearts of the people f | 0.9597 | 1.0000 | 3 | 否 | text_error |

- 说明：T5.1 只在 prompt 能抽出期望文字时适用（引号文案 / letters: xxx）；本数据集仅少数样本，cer=1.0 且 text_missing=true 表示画面中未检出任何文字（模型未渲染出要求的文字）。

## VideoScore fallback gate

- 覆盖 246/246 条；mean=2.2206（1.4438–3.8）；与人工总分 ρ=0.785。
- gate 后 decision：{'accept': 122, 'reject': 27, 'retry': 97}。
- 触发改写：
  - `vf_test_0003746` VS=2.6187 → retry（VideoScore fallback: VS=2.62 ≥ 2.474 → reject→retry）
  - `vf_test_1000109` VS=1.7016 → retry（VideoScore fallback: VS=1.70 ≤ 1.967 → accept→retry）
  - `vf_test_1000471` VS=1.6547 → retry（VideoScore fallback: VS=1.65 ≤ 1.967 → accept→retry）
  - `vf_test_1000744` VS=1.6672 → retry（VideoScore fallback: VS=1.67 ≤ 1.967 → accept→retry）
  - `vf_test_1001272` VS=1.6617 → retry（VideoScore fallback: VS=1.66 ≤ 1.967 → accept→retry）
  - `vf_test_1002565` VS=1.6484 → retry（VideoScore fallback: VS=1.65 ≤ 1.967 → accept→retry）
  - `vf_test_1006820` VS=1.8172 → retry（VideoScore fallback: VS=1.82 ≤ 1.967 → accept→retry）
  - `vf_test_3000397` VS=1.9578 → retry（VideoScore fallback: VS=1.96 ≤ 1.967 → accept→retry）
  - `vf_test_3001521` VS=1.8422 → retry（VideoScore fallback: VS=1.84 ≤ 1.967 → accept→retry）
  - `vf_test_3002539` VS=1.8859 → retry（VideoScore fallback: VS=1.89 ≤ 1.967 → accept→retry）
  - `vf_test_3003218` VS=1.9531 → retry（VideoScore fallback: VS=1.95 ≤ 1.967 → accept→retry）
  - `vf_test_4000393` VS=2.5781 → retry（VideoScore fallback: VS=2.58 ≥ 2.474 → reject→retry）
  - `vf_test_6000545` VS=1.9266 → retry（VideoScore fallback: VS=1.93 ≤ 1.967 → accept→retry）
  - `vf_test_6001416` VS=1.9578 → retry（VideoScore fallback: VS=1.96 ≤ 1.967 → accept→retry）
  - `vf_test_6001468` VS=1.8672 → retry（VideoScore fallback: VS=1.87 ≤ 1.967 → accept→retry）
  - `vf_test_8000101` VS=1.6 → retry（VideoScore fallback: VS=1.60 ≤ 1.967 → accept→retry）
  - `vf_test_8000454` VS=1.6141 → retry（VideoScore fallback: VS=1.61 ≤ 1.967 → accept→retry）
  - `vf_test_8001688` VS=1.5703 → retry（VideoScore fallback: VS=1.57 ≤ 1.967 → accept→retry）
  - `vf_test_8003316` VS=1.775 → retry（VideoScore fallback: VS=1.77 ≤ 1.967 → accept→retry）
  - `vf_test_s000030` VS=3.2094 → retry（VideoScore fallback: VS=3.21 ≥ 2.474 → reject→retry）
  - `vf_test_s000089` VS=3.275 → retry（VideoScore fallback: VS=3.27 ≥ 2.474 → reject→retry）
  - `vf_test_s000104` VS=3.3828 → retry（VideoScore fallback: VS=3.38 ≥ 2.474 → reject→retry）

## 5. 原始产物

- 逐条 JSON：`results/reports/p1_scores_all246.json`
- 视频：`data/raw/videofeedback/videos/`（已 gitignore，不入库）
