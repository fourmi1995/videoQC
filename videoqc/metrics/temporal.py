"""T1 时序一致性指标。

定义见 docs/metric_definitions.md §3.1。
"""

from __future__ import annotations

import numpy as np


def _as_float_frames(frames) -> list[np.ndarray]:
    arr = [np.asarray(f, dtype=np.float32) for f in frames]
    if not arr:
        raise ValueError("frames 为空")
    return arr


def temporal_jitter(frames) -> float:
    """T1.3 相邻帧平均绝对像素差（0–255 尺度，越小越稳）。

    与 EdgeDiff eval/metrics.py::temporal_jitter 口径一致，可直接迁移。
    """
    xs = _as_float_frames(frames)
    if len(xs) < 2:
        return 0.0
    diffs = [float(np.abs(xs[i + 1] - xs[i]).mean()) for i in range(len(xs) - 1)]
    return round(float(np.mean(diffs)), 3)


def frame_ssim(frames) -> float:
    """T1.1 相邻帧 SSIM 均值（0–1，越高越稳）。TODO(P1-1)。"""
    raise NotImplementedError("TODO(P1-1): 相邻帧 SSIM 均值，见 metric_definitions T1.1")


def flow_warp_error(frames) -> float:
    """T1.2 光流 warp 误差（越小越稳）。TODO(P1-1)。"""
    raise NotImplementedError("TODO(P1-1): 光流 warp error，见 metric_definitions T1.2")


def flicker(frames) -> float:
    """T1.4 亮度闪烁（帧均亮度绝对差均值，越小越稳）。TODO(P1-1)。"""
    raise NotImplementedError("TODO(P1-1): 亮度闪烁，见 metric_definitions T1.4")
