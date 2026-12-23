# P2 VLM 标注报告（agent 作为标注员）

> 数据：`data/processed/vlm_annotations.jsonl`（n=246），对照 `data/processed/clips_all.jsonl` 的人工 5 维总分。
> 标注方式：`scripts/make_contact_sheets.py` 把每条视频均匀抽 4 帧拼成 contact sheet，逐张审阅后按 `docs/annotation_guide.md` v2.0 打 verdict + 多标签 + 1–5 rubric + 证据。

## 1. 分布

- verdict：usable **190** / fixable **20** / bad **36**
- 质量档（rubric 综合分四舍五入 1–5）：{"4": 156, "3": 24, "5": 27, "2": 36, "1": 3}
- 主失败标签：{"low_quality": 30, "subject_drift": 20, "semantic_mismatch": 15, "text_error": 3, "flicker": 1}
- 次要失败标签：{"low_quality": 37, "text_error": 18, "subject_drift": 18, "semantic_mismatch": 16, "frozen": 6}
- rubric 均值：{"prompt_alignment": 3.79, "subject_consistency": 4.041, "temporal_quality": 3.833, "artifact_level": 2.837}；`text_rendering` 记 N/A 共 216 条（低分辨率抽帧不可读）

## 2. 与人工总分的一致性

- VLM 综合分 vs `human_score_sum`：Spearman **ρ=0.254**（p=5.5e-05, n=246）
- usable 二分类（VLM verdict vs hs>10）：一致率 **0.650**、Cohen's **κ=0.237**（tp=123 fp=67 fn=19 tn=37）

| 人工总分区间 | n | VLM usable | fixable | bad |
|---|---:|---:|---:|---:|
| hs≤8 | 45 | 20 | 9 | 16 |
| 9–10 | 59 | 47 | 4 | 8 |
| 11–13 | 87 | 80 | 2 | 5 |
| 14–20 | 55 | 43 | 5 | 7 |

## 3. 差异解读（不是标注错误）

1. **`hs≤10` 但 VLM 判 usable**：VideoFeedback 的 `dynamic_degree`（动态程度）是 5 维之一，静态或慢镜头视频会被显著压分；但这些画面往往干净、主体稳定，作为「可用素材」是成立的。VLM 按画面可用性判定，人工总分按 5 维加和，两者目标不同。
2. **`hs>10` 但 VLM 判 fixable/bad**：集中在主体漂移（subject_drift）与语义错配（semantic_mismatch）。人工总分更看整体观感与美学，对「动作是否真的发生」「主体是否变形」相对宽松；VLM 按 prompt 对齐严格判定。
3. 因此本项目在 P3/P4 中**同时报告两套标签**的结果：`teacher_source=vlm_agent`（严格可用性）与 `human_sum_ladder`（贴近数据集原标注），用于说明「换标签口径对 reward 与 Best-of-N 结论的影响」。

## 4. 局限

- **单标注者**（本 agent），无第二标注者交叉验证，无独立第三方金标；κ=0.237 说明它与数据集人工分不是同一口径，不能互相替代。
- 每视频仅 4 帧（均匀抽样），会漏掉帧间抖动/闪烁类问题；`flicker` 只标出 1 条即为证据（像素域 T1.4 能更敏感地捕捉）。
- `text_rendering` 在 200px 宽的拼图上基本不可读，多数记 null；文字类问题应交给 P1 的 T5 OCR 或原分辨率抽帧复核。
- 改进方向：GPU 恢复后用 Qwen3-VL-8B 跑 `run_teacher_p2.py --backend vlm` 做第三方 teacher，与本标注对比一致率；或对 96 条抽检清单做人工复核。

