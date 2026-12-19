"""T2 主体 / 身份一致性指标。

定义见 docs/metric_definitions.md §3.2。
"""

from __future__ import annotations


def frame_frame_similarity(frames, *, feature: str = "clip") -> dict:
    """T2.1 帧间主体相似度（均值 / 最小 / 标准差）。TODO(P1-2)。

    feature: "clip" 或 "dino"（DINOv2-small）。
    参考实现：EdgeDiff eval/metrics.py::frame_consistency（CLIP 相邻帧余弦）。
    """
    raise NotImplementedError("TODO(P1-2): 帧间 CLIP/DINO 相似度，见 metric_definitions T2.1")


def reference_similarity(frames, ref_image, *, feature: str = "clip") -> float | None:
    """T2.2 与参考图（主体/角色）的相似度；无参考图返回 None。TODO(P1-2)。"""
    raise NotImplementedError("TODO(P1-2): 参考图相似度，见 metric_definitions T2.2")
