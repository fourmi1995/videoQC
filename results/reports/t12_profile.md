# T1.2_flow_warp_error 深度画像

- **数据来源**: `results/reports/p1_scores.json` (60 clips, RTX 3080Ti 实跑)
- **T1.2 direction**: `lower_is_better` (flow_warp_error 越低 = 前后帧越对齐 = 时序越好)
- **有效 clip**: 60

## 1. 分布统计

| metric | n | mean | std | min | p25 | p50 | p75 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| flow_warp_error | 60 | 0.0206 | 0.0190 | 0.0024 | 0.0078 | 0.0146 | 0.0267 | 0.1093 |
| mag_mean | 60 | 2.5269 | 3.3061 | 0.0603 | 0.6322 | 1.4956 | 3.3971 | 18.1594 |
| mag_std | 60 | 1.5862 | 1.9688 | 0.0363 | 0.3246 | 1.0131 | 1.9094 | 11.9051 |
| static_ratio | 60 | 0.3479 | 0.3631 | 0.0000 | 0.0938 | 0.2500 | 0.6250 | 1.0000 |
| vs_mean | 60 | 2.2181 | 0.3481 | 1.5797 | 1.9328 | 2.2922 | 2.4871 | 2.7625 |
| human_sum | 60 | 11.4167 | 2.8419 | 7.0000 | 9.0000 | 11.5000 | 13.0000 | 20.0000 |

## 2. T1.2 独立标量 vs VideoScore / human_sum Spearman

> **方向提示**: T1.2 四标量中 `flow_warp_error` 和 `mag_std` 是 `lower_is_better`，所以与 VideoScore mean 的 Spearman **应该为负**（ρ < 0 才算对齐）。`mag_mean`（运动幅度）和 `static_ratio`（动态程度）则方向不定。

### 方向对齐后的 Spearman（higher_is_better）

| scalar | vs_mean | VQ | TC | DD | TVA | FC | human_sum |
|---|---:|---:|---:|---:|---:|---:|---:|
| flow_warp_error | +0.605 | +0.708 | +0.721 | -0.461 | +0.269 | +0.604 | +0.440 |
| mag_mean | -0.397 | -0.499 | -0.621 | +0.637 | -0.022 | -0.463 | -0.226 |
| mag_std | +0.395 | +0.493 | +0.578 | -0.557 | +0.021 | +0.467 | +0.260 |
| static_ratio | +0.082 | +0.169 | +0.210 | -0.373 | -0.048 | +0.078 | -0.067 |
| normalized | +0.604 | +0.707 | +0.721 | -0.461 | +0.268 | +0.603 | +0.439 |

**主 target (VideoScore mean) 最强标量**: `flow_warp_error` → ρ = **+0.605**

### 逐维最强 T1.2 子指标

| VideoScore 维度 | 最强 T1.2 子标量 | aligned ρ | 次强 |
|---|---|---:|---|
| vs_mean | `flow_warp_error` | **+0.605** | `normalized` +0.604 |
| VQ | `flow_warp_error` | **+0.708** | `normalized` +0.707 |
| TC | `flow_warp_error` | **+0.721** | `normalized` +0.721 |
| DD | `mag_mean` | **+0.637** | `mag_std` -0.557 |
| TVA | `flow_warp_error` | **+0.269** | `normalized` +0.268 |
| FC | `flow_warp_error` | **+0.604** | `normalized` +0.603 |

## 3. Verdict 分桶下 T1.2 指标均值

| bucket | n | vs_mean | flow_warp_error ↓ | mag_mean | static_ratio | normalized ↑ |
|---|---:|---:|---:|---:|---:|---:|
| bad (1.97/2.47) | 18 | 1.773 | 0.0313 | 3.9130 | 0.3194 | 0.6288 |
| usable (1.97/2.47) | 24 | 2.267 | 0.0195 | 1.9798 | 0.3385 | 0.7579 |
| good (1.97/2.47) | 18 | 2.599 | 0.0114 | 1.8702 | 0.3889 | 0.8576 |

> **Gap**: VideoScore good-bad = +0.826；T1.2 flow_warp_error bad-good = +0.0199 (方向对则应为正)

## 4. 漏判 / 误报 Case

thresholds: fwe_lo=0.0078, fwe_hi=0.0267, vs_lo=1.967, vs_hi=2.474

### 4a. 漏判 — T1.2 认为时序好 (flow_warp_error ≤ 0.0078) 但 VideoScore 判差 (vs_mean ≤ 1.967)
n = **0**

| clip_id | flow_warp_error | vs_mean | human_sum | T1.2 norm | prompt |
|---|---:|---:|---:|---:|---|
| （无） | — | — | — | — | — |

### 4b. 误报 — T1.2 认为时序差 (flow_warp_error ≥ 0.0267) 但 VideoScore 判好 (vs_mean ≥ 2.474)
n = **1**

| clip_id | flow_warp_error | vs_mean | human_sum | T1.2 norm | prompt |
|---|---:|---:|---:|---:|---|
| `vf_test_4000393` | 0.0511 | 2.584 | 14 | 0.361 | fabric in pink, fashion, india, realistic |

## 5. 运动幅度分组：static_ratio 低 vs 高

| 分组 | n | flow_warp_error | vs_mean | Spearman (fwe vs vs_mean, aligned) |
|---|---:|---:|---:|---:|
| static_ratio < 0.5 | 43 | 0.0248 | 2.176 | +0.588 |
| static_ratio >= 0.5 | 17 | 0.0101 | 2.325 | +0.402 |

> 如果低 static_ratio 组 Spearman 显著更高，说明 T1.2 在**有运动**的视频上更可靠；如果高组更高，说明在**准静态**视频上 flow_warp_error 反而能捕捉到微抖动。

## 6. Top-5 flow_warp_error (最好 / 最差)

| rank | clip_id | flow_warp_error | vs_mean | human_sum | T1.2 norm | prompt |
|---|---|---:|---:|---:|---:|---|
| best 1 | `vf_test_4003452` | 0.0024 | 2.534 | 15 | 0.971 | about the mystique of the cosmos, highlighting its |
| best 2 | `vf_test_0000037` | 0.0025 | 2.472 | 12 | 0.969 | George W. Bush speaking to Walter White, Christmas |
| ... | | | | | | |
| worst 2 | `vf_test_4000066` | 0.0842 | 2.447 | 13 | 0.000 | 1800s freemasons military  zoom in film |
| worst 1 | `vf_test_6004924` | 0.1093 | 1.695 | 7 | 0.000 | a man fleeing a circus film Lovecraft 1900s |