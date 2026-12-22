# VideoScore v1.1 自动 verdict 校准包 v1

- **来源**: `results/videoscore_all60.json` (RTX 3080Ti 实跑, 4-bit NF4, 48 帧)
- **校准方法**: VideoScore mean 在 60 条上的 30/70 分位点 → `bad` / `usable` / `good` 三档
- **阈值**: bad ≤ 1.967 < usable < 2.474 ≤ good

## Spearman 排名相关性

| 数据集 | n | aggregate ρ vs human_sum | p | VQ | TC | DD | TVA | FC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dev10 | 10 | **+0.881** | 0.0008 | +0.85 +0.71 +0.39 +0.51 +0.84 |
| all60 | 60 | **+0.815** | 0.0000 | +0.77 +0.72 +0.49 +0.29 +0.79 |

## Verdict 分桶统计

| 桶 | n | VideoScore mean | human_sum mean | human_sum median | human_sum range |
|---|---:|---:|---:|---:|---|
| bad | 18 | 1.773 | 8.89 | 8.5 | 7–12 |
| usable | 24 | 2.267 | 11.25 | 11.5 | 7–14 |
| good | 18 | 2.599 | 14.17 | 14.0 | 11–20 |

## Verdict 二分类 (human_sum >10 vs ≤10) 自动校准

- VideoScore mean 最佳阈值 = **2.350**，balanced accuracy = **0.875**，F1 = **0.857**

> 这个阈值可以直接拿去 P2 标注做预标注，或 P3 reward 训练做弱监督标签。

## Top-5 Good / Bad (VideoScore mean 排名)

| verdict | clip_id | vs_mean | human_sum | prompt |
|---|---|---:|---:|---|
| bad | `vf_test_1001356` | 1.580 | 8 | a woman driving a car on a mountain |
| bad | `vf_test_8000234` | 1.600 | 8 | Slow, melancholic piano tune emphasizing the struggle and di |
| bad | `vf_test_8000454` | 1.614 | 8 | Every day must be Sunday Amusement park inside the school |
| bad | `vf_test_1002899` | 1.663 | 8 | image for concentration when studying,futuristic image |
| bad | `vf_test_1003660` | 1.670 | 9 | pretty woman running in the park high quality |
| good | `vf_test_9000913` | 2.763 | 20 | windmill |
| good | `vf_test_0001608` | 2.737 | 14 | Imperial Star Destroyer in space over a stormy planet, cinem |
| good | `vf_test_9000758` | 2.709 | 15 | A boat sailing leisurely along the Seine River with the Eiff |
| good | `vf_test_9000025` | 2.697 | 20 | a bowl and a remote |
| good | `vf_test_2001594` | 2.675 | 12 | animated video of harry Potter doing magics |

## 冲突 clip（VideoScore verdict 与 human_sum 严重背离）

| clip_id | vs_mean | verdict | human_sum | prompt | 说明 |
|---|---:|---|---:|---|---|
| `vf_test_7003310` | 2.272 | usable | 12 | golden skeletons rapping into a fisheye camera |  |
| `vf_test_4001412` | 2.250 | usable | 12 | dream painting small boy look at the christmas foo |  |
| `vf_test_3000295` | 2.236 | usable | 12 | About the rain in urban Indonesia, and there was a |  |
| `vf_test_0000037` | 2.472 | usable | 12 | George W. Bush speaking to Walter White, Christmas |  |
| `vf_test_0002196` | 2.547 | good | 12 | Add ambient sounds of ancient creatures and rustli |  |
| `vf_test_2001594` | 2.675 | good | 12 | animated video of harry Potter doing magics |  |