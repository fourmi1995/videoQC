# VideoQC P1 T2.1 / T3.1 dev10 验证报告

> 生成时间：2026-12-19 23:06:11　|　样本：`data/processed/p0_human_init.jsonl`（n=10，仅已人工初判的 10 条）　|　耗时 64.01s
> 模型：CLIP `openai/clip-vit-base-patch32`　|　抽帧：K=16，max_side=480　|　配置 `configs/metrics.yaml` v0.3
> 指标：T2.1 `frame_frame_similarity` 主值 = 相邻帧 CLIP 余弦均值 `adj_mean`（越低越可能 subject_drift）；T3.1 `clip_i` = 抽帧与 prompt 的 CLIP 余弦均值（越低越可能 semantic_mismatch）。

## 1. 逐条结果

| # | clip_id | verdict | 人工 failure_labels | T2.1 adj_mean | adj_min | adj_std | all_min | T3.1 mean | min | first | flags | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `vf_test_6004924` | fixable | flicker | 0.8427 | 0.7160 | 0.0632 | 0.6949 | 0.2556 | 0.2329 | 0.2659 | flicker, subject_drift | 整幅画面闪烁严重，人物脸部每帧都在变 |
| 2 | `vf_test_1002899` | bad | subject_drift | 0.9374 | 0.8763 | 0.0354 | 0.8434 | 0.2804 | 0.2598 | 0.2813 | flicker, subject_drift | 主体变形同时闪烁 |
| 3 | `vf_test_8000234` | bad | subject_drift | 0.9559 | 0.8734 | 0.0399 | 0.7730 | 0.2750 | 0.2453 | 0.2814 | subject_drift | 主体变形 |
| 4 | `vf_test_5000831` | bad | semantic_mismatch | 0.9965 | 0.9943 | 0.0013 | 0.9829 | 0.2799 | 0.2748 | 0.2806 | - | 没出现要求的动作 |
| 5 | `vf_test_4000159` | fixable | subject_drift | 0.9721 | 0.9497 | 0.0124 | 0.8796 | 0.3248 | 0.3193 | 0.3253 | - | 主体变形 |
| 6 | `vf_test_0000037` | usable | - | 0.9948 | 0.9859 | 0.0028 | 0.9694 | 0.2664 | 0.2503 | 0.2664 | - |  |
| 7 | `vf_test_2000623` | bad | subject_drift | 0.9883 | 0.9713 | 0.0091 | 0.9379 | 0.3253 | 0.3136 | 0.3169 | - | 主体变形 |
| 8 | `vf_test_4003452` | usable | - | 0.9954 | 0.9871 | 0.0030 | 0.9727 | 0.2626 | 0.2602 | 0.2633 | - |  |
| 9 | `vf_test_4000524` | usable | - | 0.9793 | 0.9526 | 0.0107 | 0.8412 | 0.3673 | 0.3427 | 0.3657 | - |  |
| 10 | `vf_test_9000025` | usable | - | 0.9858 | 0.9703 | 0.0089 | 0.9037 | 0.2535 | 0.2352 | 0.2829 | - |  |

## 2. 分组统计

| 分组 | n | clips | T2.1 adj_mean（mean / median / min / max） | T3.1 mean（mean / median / min / max） |
|---|---|---|---|---|
| flicker | 1 | vf_test_6004924 | 0.8427 / 0.8427 / 0.8427 / 0.8427 | 0.2556 / 0.2556 / 0.2556 / 0.2556 |
| semantic_mismatch | 1 | vf_test_5000831 | 0.9965 / 0.9965 / 0.9965 / 0.9965 | 0.2799 / 0.2799 / 0.2799 / 0.2799 |
| subject_drift | 4 | vf_test_1002899, vf_test_8000234, vf_test_4000159, vf_test_2000623 | 0.9634 / 0.964 / 0.9374 / 0.9883 | 0.3014 / 0.3026 / 0.275 / 0.3253 |
| usable | 4 | vf_test_0000037, vf_test_4003452, vf_test_4000524, vf_test_9000025 | 0.9888 / 0.9903 / 0.9793 / 0.9954 | 0.2874 / 0.2645 / 0.2535 / 0.3673 |

## 3. 区分度检查

### 3.1 T2.1：subject_drift vs usable

- subject_drift（n=4）adj_mean：`[0.93737, 0.95595, 0.97209, 0.98835]`，均值 0.9634
- usable（n=4）adj_mean：`[0.97927, 0.98581, 0.99478, 0.99542]`，均值 0.9888
- AUC（越低越判为 drift，P(drift < usable)）= **0.875**；全分离（max drift < min usable）= **False**

### 3.2 T3.1：semantic_mismatch 单条 vs 全体

- semantic_mismatch：`['vf_test_5000831']`，CLIP-I = `[0.27987]`，升序排名 [6] / 10；usable 均值 0.2874
- T3.1 升序（低→高）：`['vf_test_9000025', 'vf_test_6004924', 'vf_test_4003452', 'vf_test_0000037', 'vf_test_8000234', 'vf_test_5000831', 'vf_test_1002899', 'vf_test_4000159', 'vf_test_2000623', 'vf_test_4000524']`
- T2.1 升序（低→高）：`['vf_test_6004924', 'vf_test_1002899', 'vf_test_8000234', 'vf_test_4000159', 'vf_test_4000524', 'vf_test_9000025', 'vf_test_2000623', 'vf_test_0000037', 'vf_test_4003452', 'vf_test_5000831']`

## 4. 口径与局限

- n=10 只用于验证指标方向、排序与工程链路，不能据此定最终阈值；T2.1/T3.1 的归一化区间与 `flag_below` 仍是 provisional，需扩标 25–30 条后再校准。
- 低运动/纯风景视频 T2.1 天然偏高（需结合 T6.1 `flow_magnitude` 解读）；CLIP-I 对词袋/主体名不敏感，语义细粒度需 T3.2 VLM rubric 补足。
- 切换 CLIP 权重（如 `clip-vit-large-patch14`）即换口径，数值不可直接跨权重比较。

## 5. 原始产物

- 逐条 JSON：`results/reports/p1_t2t3_dev10.json`
- 代码：`videoqc/metrics/encoders.py`、`videoqc/metrics/identity.py`、`videoqc/metrics/semantic.py`、`videoqc/pipeline.py`
