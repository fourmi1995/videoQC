# VideoQC 标注规范（Annotation Guide）

> 版本：v2.0（多标签 + 证据 + 评分对齐）· 更新：2026-12-20
> 状态：P0 10 条已做 schema 迁移（secondary/candidate 为规则推导，rubric_scores 待人工复评）；P2 扩标按本规范执行。
> 与 `videoqc/judge/rubric.py` 的 rubric / 失败标签集合保持同步；数据卡片见 `docs/dataset_card.md`。

## 1. 标注单元与标签结构

- 单元 = 一条 clip（`prompt + 视频`）；盲评（不看生成模型、不看自动指标、不看 VLM 结果）。
- **为什么改多标签**：dev10 复盘发现坏片常同时存在多个问题（例如 `1002899` 主体变形 + 闪烁 + 对齐分低），v1 只允许填一个主导标签，会把 VLM 检出的真实次要问题误算成 FP，也会让 `semantic_mismatch` 等标签的召回/精度被低估。
- 一条 clip 同时记录：
  - `verdict`：总体可用性，`usable`（可直接用）/ `fixable`（修后可救）/ `bad`（废片）；
  - `primary_labels`：**主导问题**（0–2 个，按阻塞程度排序；usable 为空）；
  - `secondary_labels`：确实观察到、但不是主导的问题（0–N 个，可为空）；
  - `candidate_labels`：可疑但证据不足/需复评的标签（不进入正式评估，只进复评队列）；
  - `failure_labels`：旧字段，保留 = `primary_labels`（兼容既有脚本/报告）；多标签评估用 `primary_labels ∪ secondary_labels`。
- 失败标签集合：`flicker / subject_drift / text_error / semantic_mismatch / low_quality / frozen / other`。

### 标签操作定义（减少歧义）

| 标签 | 判定标准（必须能指出证据） | 常见混淆 |
|---|---|---|
| `flicker` | 全局亮度/颜色/纹理逐帧高频跳动、帧闪烁或跳帧 | 与 `subject_drift` 区分：局部结构变化≠flicker |
| `subject_drift` | 同一主体跨帧身份/外观/结构变化：换脸、脸部突变、肢体变形、服装/物体结构改变；**即使类别（还是“一个人/一只鞋”）不变也要算** | 不能因为“还是同一只脚/同一个人类别”就给 5 分 |
| `semantic_mismatch` | prompt 中的主体/动作/场景/属性**缺失、做错或替换**（即使画面本身好看） | 只要求动作没出现也算；与低画质无关 |
| `low_quality` | 模糊、过曝/欠曝、穿模、多肢、压缩伪影等严重影响可用性 | 轻微柔化不标；旧数据集低分辨率本身不算 |
| `frozen` | 画面异常冻结/几乎无运动（需结合 prompt 是否要求运动） | 静态构图但自然微动不算 |
| `text_error` | 画面文字错字/乱码/变形不可读 | 无文字记 N/A；水印模糊按程度判断 |
| `other` | 以上未覆盖的问题（必须在 note 说明） | — |

- 主/次划分：**阻断交付/需重做的放 primary，能容忍或可局部修的是 secondary**；verdict 与标签相互独立，允许 `fixable + subject_drift`（如 `4000159`），但必须在 `note` 说明为什么可修。
- 每个 primary/secondary 标签必须有 `evidence`（见 §4）；指不出证据就不标，放 `candidate_labels`。

## 2. Rubric（1–5 分，与 VLM judge / `rubric.py` 完全同尺）

| 维度 | 问题 | 1 | 3 | 5 |
|---|---|---|---|---|
| `prompt_alignment` | 是否准确呈现 prompt 的主体/动作/场景/镜头 | 基本无关 | 部分符合，有明显遗漏/错误 | 全部符合 |
| `subject_consistency` | 主体/角色是否全程一致（外观、数量、身份） | 明显漂移/变形/换脸 | 大体一致但局部跳变 | 全程稳定一致 |
| `temporal_quality` | 运动是否自然连贯（无闪烁/抖动/跳帧） | 严重闪烁或跳帧 | 可见轻微闪烁/抖动 | 运动自然连贯 |
| `text_rendering` | 文字是否正确可读（无文字记 N/A/null） | 错误/乱码严重 | 部分可读有错字 | 完全正确清晰 |
| `artifact_level`（反向） | 穿模/多肢/糊/过曝/欠曝等伪影 | 1=干净无明显伪影 | 3=可见伪影 | 5=伪影严重影响可用 |

- 必须逐维给出 1–5 整数（可给 2/4，不要只给 1 或 5）；`artifact_level` 反向，1 好 5 差。
- 与数据集原始 5 维 1–4 分（`human_scores`: visual_quality / temporal_consistency / dynamic_degree / text_to_video_alignment / factual_consistency）**分开保存**：
  - 原始分是 VideoFeedback 自带的参考信号，尤其 `text_to_video_alignment≤2` 与 `semantic_mismatch` 强相关；
  - 我们的 `rubric_scores` 是 1–5 分，需人工独立填写，不能直接抄原始分，也不能用 VLM 输出冒充人工分。

### verdict 参考规则（辅助判断，不替代整体判断）

- `usable`：无阻断性 primary；核心三维（prompt_alignment / subject_consistency / temporal_quality）≥3，artifact_level ≤3。
- `fixable`：有 1 个非致命/可局部修的问题（典型：仅 flicker 或仅 low_quality，且主体与语义基本成立）；或明确标注“重绘/重生成可救”的理由。
- `bad`：任一项严重阻断（如 subject_consistency=1–2 的主体崩坏、prompt_alignment=1–2 的核心语义缺失、frozen、artifact_level=5 不可用）。
- `usable` 但原始 `text_to_video_alignment=3`（部分符合）时，在 `review_questions` 记下“是否按严格口径降级”，不要直接改口径。

## 3. 标注流程与一致性

1. **盲评**：不看 `source_model`、自动指标、VLM 输出；
2. **两遍法**：第一遍独立打 rubric 分+主/次标签+证据，隔时间/换人第二遍复核 verdict 与 primary；
3. **双标与一致率**：至少 10% 样本双标（dev10 可全量做一次第二标注者/或自隔日复评）；报告：
   - verdict 一致率；
   - primary 标签集的 exact match / Jaccard；
   - 各标签二值 Cohen's κ（样本少时同时报原始计数）；
4. **仲裁**：不一致样本由第三人/讨论定稿，记录 `adjudicated=true`；仍不确定进 `candidate_labels`；
5. **金标冻结**：定稿后写 `golden=true`、`schema_version`、`annotator`、`created_at`，之后改标签必须留 `change_log`（禁止静默覆盖）；
6. **teacher/VLM 只做预标注/候选**：`annotator="vlm"` 的记录不能进入金标评估集；P2 训练集与 dev/test 按 prompt 划分避免泄漏。

## 4. 输出格式（JSONL v2）

```json
{"schema_version": "2.0",
 "clip_id": "vf_test_1002899", "video": "data/raw/.../1002899.mp4", "prompt": "...",
 "verdict": "bad",
 "primary_labels": ["subject_drift"],
 "secondary_labels": ["flicker", "semantic_mismatch"],
 "candidate_labels": [],
 "failure_labels": ["subject_drift"],
 "label_provenance": {"primary_labels": "human_v2", "secondary_labels": "human_v2"},
 "rubric_scores": {"prompt_alignment": 2, "subject_consistency": 1, "temporal_quality": 1,
                   "text_rendering": null, "artifact_level": 2},
 "evidence": {"prompt": "无 futuristic 元素", "subject": "第 3–8 帧面部/眼镜形状突变",
              "temporal": "全画面闪烁，帧间亮度跳变", "artifact": "轻微糊"},
 "time_ranges": {"subject": "0.6-1.5s", "flicker": "0.0-2.0s"},
 "dataset_scores": {"visual_quality": 1, "temporal_consistency": 1, "dynamic_degree": 3,
                    "text_to_video_alignment": 2, "factual_consistency": 1},
 "human_scores": {"visual_quality": 1, "temporal_consistency": 1, "dynamic_degree": 3,
                  "text_to_video_alignment": 2, "factual_consistency": 1},
 "note": "...", "review_questions": ["..."],
 "annotator": "human", "confidence": 0.8, "golden": false}
```

- 必填：`schema_version, clip_id, verdict, primary_labels, rubric_scores, evidence, annotator`；
- `rubric_scores` 未填时用 `null` + `rubric_scores_status="pending_human_review_v2"`，**不得用推导值伪装人工分**；
- 兼容旧字段：`failure_labels` 仅作 legacy（=primary）；`human_scores` 保留原始 1–4 分。

## 5. 对现有 P0 10 条的迁移（v1 → v2.0，2026-12-20）

- `primary_labels` = v1 `failure_labels`（人工原始输入，不改）；
- `secondary_labels` 为**规则推导**并写入 `label_provenance=derived_from_v1_note_and_dataset_alignment_le2`：
  - 若原始 `text_to_video_alignment ≤ 2` 且 primary 无 `semantic_mismatch` → 加 secondary `semantic_mismatch`（`1002899`、`8000234`、`4000159`、`6004924`）；
  - 若 v1 备注含“闪烁/闪”且 primary 无 `flicker` → 加 secondary `flicker`（`1002899`）；
  - 若 v1 备注含“变形/脸部/漂移”但 primary 非 `subject_drift` → 记 `candidate_labels`（`6004924`）；
- `rubric_scores=null`（待按 §2 复评）；每条的 `review_questions` 列出 VLM/备注暴露的疑点；
- 迁移后 `verdict` 分布不变（usable 4 / fixable 2 / bad 4）；旧脚本继续读 `failure_labels`（=primary），不受影响。

## 6. 待办（数据侧）

- [ ] 用本规范复评 dev10：填 `rubric_scores`、`evidence`、确认 secondary/candidate 与 5 条 `review_questions`；
- [ ] 第二标注者盲标（至少 5 条，优先 `1002899/6004924/0000037/5000831/8000234`），记录一致率/κ；
- [ ] 后续扩标按“primary + secondary + 证据”执行，评估同时报 primary-only 与 multi-label（union）两套口径；
- [ ] 评估 VLM 时同时对照原始 `text_to_video_alignment`（1–4）与人工 `rubric_scores`，避免单标签误判 FP。
