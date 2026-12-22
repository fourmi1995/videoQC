# P1 decision v0.6 重算报告

- **输入**: `results/reports/p1_scores.json` (3080Ti 实跑)
- **配置**: metrics.yaml v0.6, weights={'T1.2_flow_warp_error': 10.0, 'T2.1_frame_frame_similarity': 0.5, 'T1.3_temporal_jitter': 0.3, 'T1.1_frame_ssim': 0.2, 'T1.4_flicker': 0.1, 'T3.2_vlm_rubric': 0.1, 'T3.1_clip_i': 0.05}
- **阈值**: accept≥0.7, retry 0.4–0.7, reject<0.4
- **重算方式**: `videoqc.schema.weighted_total(dims, weights)` 本地 CPU

## Decision 分布变化

| decision | 旧 (unknown) | 新 (v0.6) |
|---|---:|---:|
| accept | 37 | 32 |
| retry | 19 | 23 |
| reject | 4 | 5 |
| unknown | 0 | 0 |

## Spearman

| target | ρ | n |
|---|---:|---:|
| VideoScore mean | **+0.585** | 60 |

> 注：纯 T1.2 normalized baseline ρ=+0.604；v0.6 加权 ρ=+0.593（几乎持平）。
> 决策逻辑已落地 pipeline.score_video，下一次远程 run_p1_report.py 会自动用新 decision。