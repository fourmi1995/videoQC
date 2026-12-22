# P1 T1–T7 组合预测 VideoScore mean (GradientBoostingRegressor)

- **特征**: 9 个 P1 normalized 子指标 (方向对齐 higher_is_better)
- **样本**: 59 clip, 70/30 train/test 随机 split (3 seeds 平均)
- **模型**: sklearn `GradientBoostingRegressor(n_estimators=200, max_depth=3, lr=0.05, subsample=0.9)`

## 总览：单一指标 vs RidgeCV vs GBDT (test split ρ)

| target | best single P1 ρ | RidgeCV test ρ | RidgeCV test R² | GBDT test ρ | GBDT test R² |
|---|---:|---:|---:|---:|---:|
| target_mean | +0.612 | **+0.420** | +0.141 | +0.581 | +0.298 |
| target_human_sum | +0.432 | **+0.168** | +0.093 | +0.172 | +0.250 |
| target_VQ | +0.702 | **+0.529** | +0.312 | +0.693 | +0.226 |
| target_TC | +0.715 | **+0.633** | +0.418 | +0.577 | +0.279 |
| target_DD | -0.443 | **+0.745** | +0.629 | +0.481 | +0.398 |
| target_TVA | +0.309 | **+0.592** | -0.474 | +0.550 | +0.067 |
| target_FC | +0.602 | **+0.387** | +0.225 | +0.488 | +0.253 |

> 说明：单一 P1 用全样本 Spearman (59 条)，RidgeCV/GBDT 用 70/30 split 后的 test 集 Spearman (18 条)。
> **单一最强 P1 指标** = 该 target 下哪一个 P1 子指标单独 Spearman |ρ| 最高。
> 逐维 RidgeCV 往往比 GBDT 稳（模型简单方差小），mean target 上 GBDT 没超过单一指标。


## Feature Importance (GBDT 全样本)

| target | #1 | #2 | #3 | #4 | #5 |
|---|---|---|---|---|---|
| target_mean | T1.2_flow (0.62) | T1.4_flicker (0.09) | T2.1_frame (0.09) | T3.2_vlm (0.07) | T4.2_frozen (0.05) |
| target_human_sum | T1.2_flow (0.40) | T1.1_frame (0.21) | T3.1_clip (0.14) | T2.1_frame (0.09) | T1.4_flicker (0.05) |
| target_VQ | T1.2_flow (0.64) | T2.1_frame (0.11) | T1.4_flicker (0.10) | T3.2_vlm (0.06) | T4.2_frozen (0.04) |
| target_TC | T1.2_flow (0.49) | T2.1_frame (0.23) | T3.1_clip (0.07) | T4.2_frozen (0.06) | T1.4_flicker (0.06) |
| target_DD | T1.1_frame (0.66) | T3.1_clip (0.07) | T2.1_frame (0.06) | T4.1_sharpness (0.05) | T1.4_flicker (0.05) |
| target_TVA | T3.1_clip (0.55) | T1.2_flow (0.13) | T3.2_vlm (0.07) | T2.1_frame (0.07) | T4.2_frozen (0.04) |
| target_FC | T1.2_flow (0.56) | T2.1_frame (0.12) | T3.1_clip (0.09) | T1.4_flicker (0.08) | T3.2_vlm (0.05) |

## 详细：predict VideoScore mean (主 target)

- **GBDT test Spearman**: **+0.581** (18-clips test split)
- **RidgeCV test Spearman**: +0.420
- **单一最强 P1 指标** (T1.2_flow_warp_error): +0.612 ← baseline
- Top-5 特征 importance: T1.2_flow_warp_error=0.62, T1.4_flicker=0.09, T2.1_frame_frame_similarity=0.09, T3.2_vlm_rubric=0.07, T4.2_frozen_ratio=0.05, T3.1_clip_i=0.04

> **解读**: GBDT 比单一最强 P1 **基本持平** (-0.030)，堆更多指标没明显增益。
>
> **整体结论**: P1 最强单一指标 T1.2_flow_warp_error 单独就能到 +0.612，GBDT/RidgeCV 组合在 target_mean 上都没超过它。说明 **时序光流信息是 VideoScore mean 的主信号**，其余 P1 子指标贡献很小。但逐维看 RidgeCV 在 DD 上能扭掉单一负相关（T1.1 SSIM 是 -0.443 → RidgeCV +0.745），说明多特征能修复单指标方向问题。

## 对 P3 reward 训练的启示

- **单一最强 P1 指标** (T1.2) Spearman = **+0.612**，可以直接做弱监督标签或 reward 初版。
- **GBDT test Spearman** = +0.581，**RidgeCV test Spearman** = +0.420。组合没明显增益。
- **逐维 RidgeCV 有亮点**：DD target 单一指标 -0.443 但 RidgeCV 拉到 +0.745，说明多特征能修复方向问题。
- **human_sum target 三者全低**（最高才 +0.432），说明 P1 指标测的是技术质量，不是人类主观审美。

✅ **单一 P1 指标就能用**：T1.2_flow_warp_error 的 signal-to-noise 很高，直接拿它做 reward 弱监督比堆 GBDT 更简洁。