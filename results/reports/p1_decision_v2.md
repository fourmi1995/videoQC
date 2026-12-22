# P1 decision v2（按 T1.2 画像加权）— 本地 CPU 重算

- **数据源**: `results/reports/p1_scores.json` (3080Ti 已跑, 60 clips); 本地纯 CPU 重算
- **权重**: T1.2=4.0 / T2.1=2.5 / T1.3=1.5 / T1.1=1.2 / T1.4=1.0 / T3.2=0.5 / T3.1=0.3
- **排除**: T4.1/T4.2（之前发现 Spearman 方向存疑）
- **对比**: v2 加权 vs 等权 vs 单一 T1.2

## 权重依据（t12_profile + gbdt_p1 校准）

| 维度 | 权重 | 依据 (vs_mean Spearman aligned) |
|---|---:|---|
| T1.2_flow_warp_error | **4.0** | t12_profile ρ=+0.605 (最强单一, TC 上 +0.721) |
| T2.1_frame_frame_similarity | 2.5 | gbdt_p1 ρ=+0.538 (次强) |
| T1.3_temporal_jitter | 1.5 | gbdt_p1 ρ=+0.512 (时序辅助) |
| T1.1_frame_ssim | 1.2 | gbdt_p1 ρ=+0.432 (时序辅助) |
| T1.4_flicker | 1.0 | gbdt_p1 ρ=+0.367 (时序辅助) |
| T3.2_vlm_rubric | 0.5 | gbdt_p1 ρ=+0.219 (语义弱) |
| T3.1_clip_i | 0.3 | gbdt_p1 ρ=+0.147 (语义最弱) |

## Spearman 对比（vs VideoScore mean / human_sum）

| decision | n | ρ vs VideoScore mean | ρ vs human_sum |
|---|---:|---:|---:|
| **单一 T1.2 normalized** | 60 | **+0.604** | — |
| 等权 7 维 | 60 | +0.592 | — |
| **v2 加权 (hand-tuned)** | **60** | **+0.567** | **+0.369** |

> **增益**: v2 vs 单一 T1.2 = **-0.037**
> **增益**: v2 vs 等权 = **-0.026**

## Verdict 分桶 gap (VideoScore mean bad vs good)

| decision | bad mean | good mean | gap (good-bad) |
|---|---:|---:|---:|
| v2 加权 | 0.5289 | 0.7586 | **+0.2296** |
| 等权 | 0.4659 | 0.6847 | +0.2188 |

## Top-5 v2 加权贡献分解

| clip_id | v2 score | vs_mean | top-3 contrib | prompt |
|---|---:|---:|---|---|
| `vf_test_4003452` | 0.909 | 2.534 | error=3.882, similarity=2.442, jitter=1.316 | about the mystique of the cosmos, highlightin |
| `vf_test_0000145` | 0.908 | 2.450 | error=3.769, similarity=2.460, jitter=1.134 | wide angle from the balcony:  looking the lan |
| `vf_test_2001594` | 0.905 | 2.675 | error=3.710, similarity=2.426, jitter=1.060 | animated video of harry Potter doing magics |
| `vf_test_0001386` | 0.904 | 2.377 | error=3.837, similarity=2.488, jitter=1.394 | Celebrate Achievements: Acknowledge every sma |
| `vf_test_0000037` | 0.898 | 2.472 | error=3.876, similarity=2.435, jitter=1.337 | George W. Bush speaking to Walter White, Chri |

| `vf_test_6004924` | 0.069 | 1.695 | similarity=0.535, rubric=0.125, i=0.093 | a man fleeing a circus film Lovecraft 1900s |
| `vf_test_4000066` | 0.076 | 2.447 | similarity=0.464, rubric=0.250, i=0.118 | 1800s freemasons military  zoom in film |
| `vf_test_4000393` | 0.337 | 2.584 | similarity=1.560, error=1.443, rubric=0.500 | fabric in pink, fashion, india, realistic |
| `vf_test_6000388` | 0.354 | 1.978 | similarity=2.125, error=1.652, i=0.118 | a scattering of sparkling precious stones of  |
| `vf_test_6001115` | 0.392 | 1.828 | similarity=1.979, error=1.441, flicker=0.429 | A superhero woman lands in the jungle with a  |

## 冲突 clip（v2 与 VideoScore 严重背离）

| clip_id | v2 score | vs_mean | human_sum | prompt |
|---|---:|---:|---:|---|
| `vf_test_4000066` | 0.076 | 2.447 | 13 | 1800s freemasons military  zoom in film |
| `vf_test_8000454` | 0.615 | 1.614 | 8 | Every day must be Sunday Amusement park insid |
| `vf_test_3000397` | 0.879 | 1.958 | 8 | a renaissance dressed women is walkin down a  |
| `vf_test_4000393` | 0.337 | 2.584 | 14 | fabric in pink, fashion, india, realistic |
| `vf_test_8000234` | 0.530 | 1.600 | 8 | Slow, melancholic piano tune emphasizing the  |