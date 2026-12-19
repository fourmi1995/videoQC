# VideoQC 标注规范（Annotation Guide）

> 状态：P2-1 待细化（骨架）· 与 `videoqc/judge/rubric.py` 同步
> 标注产出的数据卡片见 `docs/dataset_card.md`。

## 1. 标注单元
- 单元 = 一条 clip（`prompt + 视频 + 生成参数`）。
- 三档总体标签：`usable`（可用）/ `fixable`（需修）/ `bad`（废片）。
- 失败标签（可多选）：`flicker / subject_drift / text_error / semantic_mismatch / low_quality / frozen / other`。

## 2. Rubric（1–5 分）
| 维度 | 问题 | 1 | 3 | 5 |
|---|---|---|---|---|
| prompt_alignment | 是否准确呈现 prompt 的主体/动作/场景/镜头 | 基本无关 | 部分符合，有明显遗漏/错误 | 全部符合 |
| subject_consistency | 主体/角色是否全程一致 | 明显漂移/变形/换脸 | 大体一致但局部跳变 | 全程稳定 |
| temporal_quality | 运动是否自然连贯（无闪烁/抖动/跳帧） | 严重闪烁或跳帧 | 轻微闪烁/抖动 | 运动自然连贯 |
| text_rendering | 文字是否正确可读（无文字记 N/A） | 错误/乱码严重 | 部分可读有错字 | 完全正确清晰 |
| artifact_level（反向） | 穿模/多肢/糊/过曝 | 1=干净 | 3=可见伪影 | 5=严重影响可用 |

## 3. 标注流程
1. 盲评：不看生成参数、不看出自哪个模型/降质方式；
2. pairwise：随机左右顺序，必须给出 A/B 偏好或「相当」；
3. 抽检：10% 双标（自己/同行），记录一致率；
4. teacher 弱标注：本地 Qwen-VL 2B/3B 4-bit，多 prompt/多次采样取中位数；
5. 划分：按 prompt 分 train/val/test；留出「未见生成器」测试集。

## 4. 输出格式（JSONL 草案）
```json
{"clip_id": "...", "prompt_id": "...", "prompt": "...", "video": "data/raw/...",
 "usable": 1, "failure_labels": ["flicker"], "scores": {"prompt_alignment": 4, "temporal_quality": 2},
 "annotator": "human|teacher", "created_at": "..."}
```
