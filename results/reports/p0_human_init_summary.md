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

## 6. 标注 schema v2.0 调整（2026-12-20，单标签口径问题）

dev10 上 Qwen2.5-VL-3B / Qwen3-VL-4B / Qwen3-VL-8B 的复测暴露了 v1 标注的两个口径问题：

1. **单标签低估次要问题**：Qwen3-VL-4B 在 `1002899/8000234/4000159/6004924` 上报 `semantic_mismatch`，按 v1 单标签算 4 个 FP；但这 4 条在 VideoFeedback 原始人工分里 `text_to_video_alignment` 本来就是 1–2（真实次要问题），且 `1002899` 备注已写“同时闪烁”却因单标签只填 subject_drift。
2. **缺维度分与证据**：v1 只有 verdict + 单标签 + 一句备注，无法和 VLM 的 5 维 1–5 分逐维对照，也无法检查“类别没变但局部变形”这类判定分歧（如 8B 给 `1002899` subject_consistency=5 但 evidence 只核对“戴眼镜男性/衬衫领带一致”）。

**已做的调整**（详见 `docs/annotation_guide.md` v2.0）：
- `data/processed/p0_human_init.jsonl` 迁移到 schema v2.0：`primary_labels` = 原 `failure_labels`（人工原始输入，不改）；新增 `secondary_labels`（规则推导，`label_provenance=derived_from_v1_note_and_dataset_alignment_le2`：`text_to_video_alignment≤2` 补 semantic_mismatch；备注含“闪”补 flicker）、`candidate_labels`（`6004924` 的 subject_drift 待复核）、`rubric_scores=null`（待人工按 v2 rubric 复评）、每条的 `review_questions`；
- 保留旧字段 `verdict/failure_labels/note/human_scores`，既有脚本（`failure_labels`=primary）与报告口径不变；迁移后 verdict 分布 usable 4 / fixable 2 / bad 4 不变；
- 同步更新 `docs/annotation_guide.md`（多标签操作定义、证据字段、1–5 rubric、双标/IAA/仲裁流程、JSONL v2 格式）、`docs/dataset_card.md`、`docs/metric_definitions.md` v0.9。

**仍需人工完成**：按 v2 填 10 条的 `rubric_scores/evidence` 并确认 `review_questions`（优先 `0000037/1002899/6004924/8000234/4003452`）；至少 5 条第二标注者盲标并记录一致率/κ；后续评估 VLM 时同时报 primary-only 与 union(`primary∪secondary`) 两套标签口径，并对照原始 `text_to_video_alignment`。

## 7. v2 复评结果（2026-12-20，结合真实 mp4 抽帧）

按 `docs/annotation_guide.md` v2.0 对 10 条真实 mp4（每条 12 帧 + 疑点局部放大）复评，写入 `data/processed/p0_human_init.jsonl`，明细见 `results/reports/p0_human_init_v2_sheet.md`。`annotator=assistant_frame_review`、`review_status=pending_human_confirmation`、`golden=false`；旧字段保留在 `verdict_v1/failure_labels_v1/note_v1`，`failure_labels` 更新为新的 `primary_labels`。

| clip | verdict v1→v2 | primary（新） | secondary | candidate | rubric pa/sc/tq/art |
|---|---|---|---|---|---|
| 6004924 | fixable→**bad** | subject_drift, flicker | semantic_mismatch, low_quality | - | 2/1/1/5 |
| 1002899 | bad→bad | subject_drift | flicker, semantic_mismatch, low_quality | - | 2/1/2/4 |
| 8000234 | bad→bad | subject_drift | semantic_mismatch, low_quality | - | 2/2/2/4 |
| 5000831 | bad→bad | semantic_mismatch | - | - | 1/5/4/2 |
| 4000159 | fixable→**bad** | semantic_mismatch | subject_drift | - | 1/3/4/3 |
| 0000037 | usable→usable | - | semantic_mismatch | - | 3/5/5/2 |
| 2000623 | bad→**usable**（暂定） | - | - | subject_drift | 3/5/4/2 |
| 4003452 | usable→usable | - | - | semantic_mismatch | 3/5/4/2 |
| 4000524 | usable→usable | - | - | - | 4/5/4/2 |
| 9000025 | usable→usable | - | - | - | 5/5/5/2 |

**分布**：verdict usable 4→**5**、fixable 2→**0**、bad 4→**5**；primary：subject_drift 3、flicker 1、semantic_mismatch 2；secondary：semantic_mismatch 4、low_quality 3、flicker 1、subject_drift 1。

**关键复评依据（真实抽帧）**
- `6004924`：f0–f1 黑白默片男子奔跑/踢腿，f2–f9 男子面部/眼睛/胡须/帽形逐帧熔变，f10–f11 切换为另一白衣戴帽男子；全片高对比闪烁（flicker=44.5、jitter=83.7、ssim=0.24）→ subject_drift+flicker 双主导，bad。图库水印按规则不计 text_error。
- `1002899`：f0–f6 为中年戴眼镜男子，f8–f11 脸型/眼镜/发际线/胡须变成另一年轻人（身份漂移）；f2–f4 手/纸重影；无 futuristic 元素；确认 subject_drift + flicker + semantic_mismatch + low_quality。
- `8000234`：出现钢琴键盘与脚（牛仔裤），但 f2–f5 黑皮鞋→f6–f11 灰系带帆布鞋、琴键透视逐帧变形，且无“struggle/discomfort”表现与旋律语义 → subject_drift + semantic_mismatch + low_quality，bad。
- `5000831`：幼象趴在树干/树旁而非坑中，无挣扎爬出动作、表情呆萌；12 帧主体一致、近乎静止但有轻微象鼻/头部动作（不标 frozen）→ primary semantic_mismatch，bad。
- `4000159`：海滩男女仅牵手/行走/搂肩，无 prompt 要求的性行为（pa=1）；f0–f9 主体基本一致，f10–f11 男子右臂/女子肩颈处局部变形 → primary semantic_mismatch、secondary subject_drift，verdict 由 fixable 改 bad（核心语义缺失）。
- `0000037`：雪夜/雪花/讲台演讲者+红衣听者剪影构图在，但无面孔、无法辨认 Bush/Walter White、无 Breaking Bad 元素（pa=3）；主体/运动稳定 → 保留 usable，新增 secondary semantic_mismatch。
- `2000623`：**受限说明**：彩色全帧受图像合规限制未能直接目视，改用灰度局部裁剪逐帧复核（f0–f2 帽檐遮脸，f4–f14 同一男兵侧脸、帽/军装/步枪瞄准镜结构连贯）+ 自动指标（flicker 0.75、jitter 21.1 主要镜头运动）+ 两 VLM 证据（sc=5）；未复现 v1 的“主体变形”，暂改 usable（pa=3：士兵瞄准存在，但“调节瞄准镜/开枪”不明确、512×320 非 16:9）；保留 candidate=subject_drift，**请人工完整播放确认**。
- `4003452`：左右星云/星系双联对比、画面平稳干净 → usable；抽象 prompt 中 “beings like ourselves” 未直译出现，记 candidate semantic_mismatch。
- `4000524`：紫色未来感走秀服+T台+观众清晰，无漂移/伪影 → usable（pa=4，头部全程未入镜无法核验 beautiful/NYFW）。
- `9000025`：雕花碗+遥控器清晰可辨，慢推镜头平滑 → usable（pa=5）。

**注意**：历史 `results/reports/p1_vlm_dev10*.json/md` 的标签级对照仍按 v1 单标签计算；v2 复评后需要重算。待人工确认（尤其 `2000623`、`6004924/4000159` 的 verdict 变更与 `0000037` 严格身份口径）和第二标注者盲标后，再将 `golden=true`。

## 8. 人工确认与多标签口径指标重算（2026-12-20）

用户已确认 4 条关键判定的 v2 结论，已写入 `p0_human_init.jsonl`（`human_confirmed=true`，其余 6 条仍待确认/二标）：
- `vf_test_2000623`：verdict=**usable**（保留 `candidate=subject_drift`）；
- `vf_test_6004924`：verdict=**bad**（subject_drift+flicker 双主导）；
- `vf_test_4000159`：verdict=**bad**（primary semantic_mismatch，secondary subject_drift）；
- `vf_test_0000037`：verdict=**usable**（保留 secondary semantic_mismatch）。

按多标签口径（真值 = `primary ∪ secondary`，`candidate` 不计入）重算 dev10，结果见 `results/reports/p1_multilabel_v2_eval.md` / `.json`（脚本 `scripts/eval_multilabel_v2.py`）：

- **union 正样本**：semantic_mismatch 6、subject_drift 4、low_quality 3、flicker 2、text_error 0；usable 5 / bad 5。
- **T2.1 CLIP 帧间相似度**对 subject_drift（4 正 vs 6 负）**AUC=1.0**（正样本 raw 0.8427–0.9721 < 负样本最小 0.9793；vs usable 5 条也 1.0）；现阈值 0.97 为 TP3/FP0/FN1（漏 `4000159`），候选阈值 0.976 为 TP4/FP0（n=10 仅建议）。
- **T3.1 CLIP-I**：union AUC=0.542（primary-only 0.312）→ 仍不能检测语义/身份动作缺失。
- **VLM semantic_mismatch（union，6 正）**：Qwen3-VL-8B **TP6/FP0/FN0（P/R/F1=1.0/1.0/1.0）**；Qwen3-VL-4B TP5/FP0/FN1（1.0/0.833/0.909，漏 `0000037`）；Qwen2.5-VL-3B TP3/FP0/FN3（1.0/0.5/0.667）。旧 primary-only 口径下多出的“FP”实为真实次要问题（4B FP3、8B FP4），推翻旧结论中“语义对齐只可当特征/误报多”的判断。
- **VLM subject_drift（union，4 正）**：仍弱——标签 F1：2.5B 0.572（TP2/FP1/FN2）、4B 0.4（TP1/FN3）、8B 0.0（0/4）；分数 AUC：4B 0.75、2.5B 0.646、8B 0.625 → 主体漂移继续用 T2.1。
- **VLM flicker / low_quality**：temporal_quality→flicker 分数 AUC 4B/8B=1.0、2.5B=0.563；8B 标签 TP1/FN1（漏 `1002899`）。low_quality：4B 全标（TP3/FP7/F1 0.462），8B TP1/FP0/FN2。text_error 真值 0，4B/8B 均在 `6004924` 水印误报 1 条。
