# 何时重试 / 何时升级：Best-of-N 闸门规则表（P4-5）

> 由 P3 校准后的 p_usable（Platt 输出）与 P4 的 N–质量曲线共同给出；阈值初值来自 `results/models/calibrator_p3_vlm.json` 与 `results/reports/reward_p3_vlm.md`，实际使用按预算调整。

| 场景 | 判据 | 动作 | 预算/依据 |
|---|---|---|---|
| 直接放行 | p_usable ≥ accept_threshold 且无硬否决 flag | `accept`，进入交付 | P3 校准：test 上 balanced accuracy 最高点 |
| 重试（同模型再生成） | accept_threshold > p_usable ≥ retry_threshold | `retry`，同模型再生成 1 次（N=2）；仍不过则再 1 次（N=4） | P4：N=1→2→4 的 usable 提升最大，之后边际收益递减 |
| 升级（换更强模型 / 重写 prompt） | p_usable ≤ retry_threshold，或连续 2 次 retry 后仍 < accept_threshold | 升级模型/重写 prompt，而不是继续加 N | P4：N>4 后 reward 增益接近上限，继续重试成本线性增长 |
| 硬否决 | 命中 `frozen_ratio > 0.5` 或 `T3.1_clip_i normalized ≤ 0.10`（语义短路） | `reject`，不重试，直接改 prompt/换模型 | docs/metric_definitions.md §4.2 / calibration_pack_v1 |
| Reward 过优化告警 | 候选池均值 reward 显著升高但校准 p_usable 未同步升高，或选择后人工抽检可用率下降 | 停止加大 N，回退到保守 accept 阈值并人工抽检 | P4 过优化实验：见 `results/reports/bon_vlm.md` §3 |

## 重试预算建议

- 单条 clip 最多重试 2 次（总计 3 个候选）；超过后改升级模型/重写 prompt；
- 若生成成本为 C/clip，则 N=4 的总成本 4C，对应质量提升见 `results/reports/bon_vlm.md` 的 N–质量表；按「单位算力质量增益」最大的 N 选预算。

