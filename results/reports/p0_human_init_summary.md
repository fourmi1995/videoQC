# P0 人工初判结果（10 条）

> 数据文件：`data/processed/p0_human_init.jsonl`（10 条已填，录入自用户更新的 `p0_human_init_sheet.md`；规范化：`useable`→`usable`、`subject_drit`→`subject_drift`，行 1 备注从额外列移入）。
> 下表「自动 flags」是**校准前 v0.1 阈值**的结果（frozen_ratio>0.10、旧 exposure 规则、flicker>6.0），用于评估旧规则；校准后的新阈值见 `configs/metrics.yaml` v0.2。

## 1. 分布

- **verdict**：usable 4 / fixable 2 / bad 4
- **人工 failure_labels**：subject_drift 4、flicker 1（另 `vf_test_1002899` 的 note 提到“同时闪烁”）、semantic_mismatch 1；frozen 0、low_quality 0
- **自动 flags（校准前）**：7/10 条被标；flicker 2、frozen 5、low_quality 1
- **verdict 与数据集人工总分 sanity**：15–20 分 3 条全 usable；7–8 分 2 bad + 1 fixable；10–12 分混合（bad/fixable/usable）；Spearman(verdict 序数, 人工总分) = 0.77（p=0.010，n=10 仅作方向参考）。

## 2. 逐条对照

| # | clip_id | prompt 摘要 | verdict | 人工 failure_labels | 自动 flags（校准前） | 对照结论 |
|---|---|---|---|---|---|---|
| 1 | `vf_test_6004924` | a man fleeing a circus film Lovecraft 1900s | fixable | flicker | flicker | flicker 命中（note：闪烁） |
| 2 | `vf_test_1002899` | image for concentration when studying,fut... | bad | subject_drift | flicker, frozen | flicker 仅 note 提及；frozen 误报；未抓 subject_drift |
| 3 | `vf_test_8000234` | Slow, melancholic piano tune emphasizing ... | bad | subject_drift | frozen | frozen 误报；未抓 subject_drift |
| 4 | `vf_test_5000831` | Picture a pit in the jungle, with a frigh... | bad | semantic_mismatch | - | 无 flag；漏 semantic_mismatch |
| 5 | `vf_test_4000159` | a couple doing coition on a beach | fixable | subject_drift | - | 无 flag；漏 subject_drift |
| 6 | `vf_test_0000037` | George W. Bush speaking to Walter White, ... | usable | - | frozen | frozen 误报（usable 被标） |
| 7 | `vf_test_2000623` | Sniper in 1944, adjusting his scope and p... | bad | subject_drift | frozen | frozen 误报；未抓 subject_drift |
| 8 | `vf_test_4003452` | about the mystique of the cosmos, highlig... | usable | - | low_quality | low_quality 误报（usable 被标） |
| 9 | `vf_test_4000524` | a beautiful woman wearing a futuristic pu... | usable | - | - | 无 flag / 无人工标签（真阴性） |
| 10 | `vf_test_9000025` | a bowl and a remote | usable | - | frozen | frozen 误报（usable 被标） |

## 3. 自动 vs 人工（旧阈值 v0.1）

| 标签 | 自动阳性 | 人工阳性 | TP | FP | FN | 备注 |
|---|---|---|---|---|---|---|
| flicker | 2 | 1（严格）/ 2（含 note） | 1 / 2 | 1 / 0 | 0 | `6004924` 命中；`1002899` 自动 flicker 与 note“同时闪烁”对应但 failure_labels 只标了 subject_drift |
| frozen | 5 | 0 | 0 | 5 | 0 | 0.10 阈值 5/5 全误报，含 2 条 usable、3 条真实问题为 subject_drift |
| low_quality | 1 | 0 | 0 | 1 | 0 | `4003452`（宇宙暗场，mean_luma 9.88 / dark_ratio 0.87）人工判 usable |
| subject_drift | 0（无规则） | 4 | — | — | 4 | T2 未实现（需 CLIP/DINO，待 GPU） |
| semantic_mismatch | 0（无规则） | 1 | — | — | 1 | T3 未实现（需 CLIP/VLM，待 GPU） |

- 视频级（任意 flag vs 任意人工标签）：自动标 7 条、人工标 6 条、重叠 4 条；自动-only 3 条（`0000037`/`4003452`/`9000025`，全部为 usable）；人工-only 2 条（`5000831`/`4000159`）；都无 1 条（`4000524` usable）。
- 4 条 usable 中 **3 条被自动误报**（75%，frozen×2 + low_quality×1）；4 条 bad 中**没有一条被自动以正确原因命中**（`1002899` 的 flicker 只在 note 提及；`8000234`/`2000623` 的 frozen 为误报，真实问题 subject_drift；`5000831` 无 flag）。
- 说明：当前 T1/T4 像素域 flag 对这批样本区分度差，只能作为**参考特征**，不能直接做 accept/reject 门禁；主导失败项是 subject_drift（4/10）与 semantic_mismatch（1/10），都属于尚未实现的 T2/T3。

## 4. 据此做的阈值/规则调整（provisional，n=10）

1. `T4.2_frozen_ratio`：阈值 `0.10 → 0.50`，归一化区间 `[0.0, 0.10] → [0.0, 0.50]`（`configs/metrics.yaml`）；原因：旧阈值 5/5 误报，连 `frozen_ratio=0.333` 的视频人工都判 usable。后续结合 `T6.1_flow_magnitude` 判断“是否该动而未动”。
2. `T4.3_exposure`：`metrics/quality.py::exposure_flag` 放宽为 `mean_luma < 5`（原 20）或 `dark_ratio > 0.95`（原 0.50），`mean_luma > 235`、`bright_ratio > 0.25` 暂不变；原因：`4003452` 暗场宇宙视频人工判 usable。
3. `T1.4_flicker`：阈值 `6.0` 保留（2 条自动 flag 均与人工/备注对得上）。
4. `T2/T3` 补齐优先级提升为 GPU 环境就绪后的第一件事：subject_drift 与 semantic_mismatch 是当前最大漏检来源。

## 5. 下一步

- 样本仍只有 10 条：证明旧 `frozen`/`exposure` 阈值误报明显，但不足以定最终阈值 → 下一批优先再标 **15–20 条**（覆盖 frozen_ratio 高、mean_luma 低、以及部分 usable 对照），合计 25–30 条后再收敛阈值；
- T2.1（帧间 CLIP 相似度）与 T3.1（CLIP-I）已用 CLIP ViT-B/32 在 CPU 实现并在同一批 10 条上验证：T2.1 subject_drift vs usable AUC=0.875；T3.1 CLIP-I 未检出 `5000831` 的动作级 semantic_mismatch（升序 6/10），见 `results/reports/p1_t2t3_dev10.md`；
- T3.2（Qwen2.5-VL-3B 4-bit）已在 3080Ti 上实现并跑 dev10：subject_consistency AUC=0.500、`5000831` 仍未检出（pa=5）、usable `0000037` 被误判全 1；工程链路可用但暂不作门禁，见 `results/reports/p1_vlm_dev10.md`；
- 重跑 60 条 P1 报告，确认新阈值下 flag 分布变化：**flicker 9（不变）、frozen 21→1、low_quality 2→0**（见 `results/reports/p1_report.md` / `p1_scores.json`）。
