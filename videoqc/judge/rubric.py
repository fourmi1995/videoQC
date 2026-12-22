"""VLM judge 的 rubric / 失败标签定义（与 docs/annotation_guide.md 同步）。

P2 使用：pointwise 1–5 分 + pairwise 偏好 + 失败标签。
"""

from __future__ import annotations

RUBRIC: dict[str, dict] = {
    "prompt_alignment": {
        "question": "画面是否准确呈现了 prompt 描述的主体、动作、场景与镜头？",
        "scale": "1-5",
        "anchors": {
            1: "与 prompt 基本无关",
            3: "部分符合，有明显遗漏或错误",
            5: "主体、动作、场景、镜头全部符合",
        },
    },
    "subject_consistency": {
        "question": "主体/角色在整段视频中是否保持一致（外观、数量、身份）？",
        "scale": "1-5",
        "anchors": {
            1: "主体明显漂移/变形/身份改变",
            3: "大体一致但有局部跳变",
            5: "全程稳定一致",
        },
    },
    "temporal_quality": {
        "question": "运动是否自然连贯，有无闪烁、抖动、帧跳跃？",
        "scale": "1-5",
        "anchors": {
            1: "严重闪烁或帧跳跃",
            3: "有可见轻微闪烁/抖动",
            5: "运动自然连贯",
        },
    },
    "text_rendering": {
        "question": "若画面含文字，文字是否正确可读（无错字/乱码/变形）？无文字则记 N/A。",
        "scale": "1-5",
        "anchors": {
            1: "文字错误/乱码严重",
            3: "部分可读但有错字",
            5: "文字完全正确清晰",
        },
    },
    "artifact_level": {
        "question": "是否存在画质伪影（穿模、多肢、糊、过曝/欠曝）？1=无伪影，5=严重。请逐项检查以下伪影类型后给分：穿模/多肢、面部崩坏、运动模糊、过曝/欠曝、文字乱码。",
        "scale": "1-5 (反向)",
        "anchors": {
            1: "完全无伪影，画面干净锐利",
            2: "轻微模糊，仔细看才发现，不影响观看",
            3: "可见伪影（如轻微运动模糊），但不影响理解内容",
            4: "明显伪影（如穿模、面部崩坏），影响观看体验",
            5: "伪影严重（多肢、面部崩坏、严重过曝），视频不可用",
        },
    },
}

FAILURE_LABELS: tuple[str, ...] = (
    "flicker",          # 闪烁 / 抖动 / 帧跳跃
    "subject_drift",    # 主体漂移 / 身份变化 / 变形
    "text_error",       # 文字错字 / 乱码
    "semantic_mismatch",# 与 prompt 不符
    "low_quality",      # 模糊 / 过曝 / 欠曝 / 伪影
    "frozen",           # 冻结 / 静止异常
    "other",
)

if __name__ == "__main__":
    for k, v in RUBRIC.items():
        print(f"{k}: {v['question']} ({v['scale']})")
    print("FAILURE_LABELS:", ", ".join(FAILURE_LABELS))
