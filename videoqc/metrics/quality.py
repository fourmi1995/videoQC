"""T4 画质 / 伪影指标。

定义见 docs/metric_definitions.md §3.4。
"""

from __future__ import annotations


def sharpness(frames) -> float:
    """T4.1 清晰度：灰度 Laplacian 方差的帧均值（越高越清晰）。TODO(P1-3)。"""
    raise NotImplementedError("TODO(P1-3): sharpness，见 metric_definitions T4.1")


def frozen_frame_ratio(frames, *, pixel_diff_threshold: float = 1.0) -> float:
    """T4.2 冻结帧比例：相邻帧像素差 < 阈值的帧对占比。TODO(P1-3)。"""
    raise NotImplementedError("TODO(P1-3): frozen_frame_ratio，见 metric_definitions T4.2")


def exposure_stats(frames) -> dict:
    """T4.3 亮度统计：mean_luma / dark_ratio / bright_ratio。TODO(P1-3)。"""
    raise NotImplementedError("TODO(P1-3): exposure_stats，见 metric_definitions T4.3")
