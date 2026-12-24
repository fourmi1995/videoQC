# P2 人工抽检报告（96 条，10% 分层抽样）

> 抽检对象：`results/reports/p2_human_spotcheck_sheet.md` 中 96 条候选（16 种变体 × 6 条）
> 判定方式：本 agent 逐张审阅 8 张 contact sheet（`data/processed/spotcheck_sheets/`，每张 12 条 × 4 帧），
> 逐条给 `verdict(usable/fixable/bad)` + 证据 → `data/processed/p2_human_spotcheck.jsonl`
> 脚本：`scripts/make_spotcheck_sheets.py`、`scripts/write_spotcheck.py`

## 1. 总体一致性

| 项 | 值 |
|---|---|
| n | 96 |
| 一致率（自动 usable vs 人工 usable） | **0.656** |
| Cohen's κ | **−0.039** |
| 混淆矩阵 | TP **2** / FP **7** / FN **26** / TN **61** |
| 自动标签 usable 率 | 0.094（9/96） |
| 人工判定 usable 率 | **0.292**（28/96） |
| 人工 verdict 分布 | usable 28 / fixable 38 / bad 30 |

## 2. 关键发现：自动阶梯标签系统性偏严且无排序力

| 自动 quality | n | 人工判 usable | usable 率 |
|---|---:|---:|---:|
| 1 | 68 | 19 | 0.28 |
| 2 | 19 | 7 | 0.37 |
| 3 | 4 | 1 | 0.25 |
| 4 | 5 | 1 | 0.20 |

- 自动标签把 96 条中的 87 条压到 quality≤2（`usable=0`），但人工看这 87 条里有 27 条画面其实可用；
- 更严重的是**单调性缺失**：quality=1 的 usable 率（0.28）反而高于 quality=4（0.20），说明「人工总分阶梯 × 降质 penalty」这套合成标签既过严、又不反映画面真实可用性；
- 分变体看（一致率）：`truncate_050` / `shuffle_adj` 1.00（都判不可用，容易），`noise_10` **0.00**（6 条里 4 条人工判可用，但自动全判 2/0），`low_res_025` 0.33，`original` 0.50（6 条原片只有 2 条人工判 usable，说明这批抽样原片本身质量偏弱）。

## 3. 解读

- 该结果**支持** P3 主报告改用 agent 逐条 VLM 标注（`--label-source vlm`）而非阶梯标签的决策：阶梯标签在变体侧几乎没有区分度，用它训练 reward 会引入系统性偏差；
- 同时暴露当前 agent 标注的一个风险：本次抽检里 agent 判 usable 的比例（0.292）显著高于阶梯标签（0.094），与主标注整体 usable 率（190/246=0.772）方向一致，说明 agent 口径本身偏宽；两类口径的差异已在 `p2_vlm_annotation_report.md` 与 `p2_teacher_crosscheck.md` 中量化；
- 抽检本身是**同一标注者（agent）复核**，不是独立第二人，κ 偏低不能直接解释为「标错」，而是两种标签体系（阶梯规则 vs 画面实际）系统不兼容的证据。

## 4. 局限

- 抽检由本 agent 完成，非独立人工；无法排除自我一致性偏置；
- 每条只 4 帧，会漏帧间抖动/闪烁（`flicker` 类）；
- `text_error` 只在少数带文字样本（如 #45–#47）暴露。
