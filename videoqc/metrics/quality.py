"""T4 画质 / 伪影指标（P1 已实现，依赖 numpy / scipy）。"""

from __future__ import annotations

import numpy as np

from ._common import as_float_frames, gray_frames


def sharpness(frames) -> float:
    """T4.1 清晰度：灰度 Laplacian 方差的帧均值（越高越清晰）。"""
    from scipy.ndimage import laplace

    gs = gray_frames(frames)
    vals = [float(laplace(g).var()) for g in gs]
    return round(float(np.mean(vals)), 3)


def frozen_frame_ratio(frames, *, pixel_diff_threshold: float = 1.0) -> float:
    """T4.2 冻结帧比例：相邻帧平均绝对像素差 < 阈值的帧对占比。"""
    xs = as_float_frames(frames)
    if len(xs) < 2:
        return 0.0
    diffs = [float(np.abs(xs[i + 1] - xs[i]).mean()) for i in range(len(xs) - 1)]
    frozen = sum(1 for d in diffs if d < pixel_diff_threshold)
    return round(frozen / len(diffs), 4)


def exposure_stats(frames) -> dict:
    """T4.3 亮度统计：mean_luma / dark_ratio / bright_ratio（对抽帧取均值）。"""
    gs = gray_frames(frames)
    mean_luma = float(np.mean([g.mean() for g in gs]))
    dark = float(np.mean([(g < 16).mean() for g in gs]))
    bright = float(np.mean([(g > 240).mean() for g in gs]))
    return {
        "mean_luma": round(mean_luma, 2),
        "dark_ratio": round(dark, 4),
        "bright_ratio": round(bright, 4),
    }


def exposure_flag(stats: dict) -> str | None:
    """按 metric_definitions T4.3 的规则返回 low_quality 或 None。

    P0 人工初判（n=10）临时校准：4003452（mean_luma=9.88, dark_ratio=0.87）人工判 usable，
    深色风格化画面（宇宙/夜景）不应被当作低质量；放宽为接近全黑才判失败
    （mean_luma<5 或 dark_ratio>0.95）。待标注扩到 30+ 条后再定。
    """
    if (
        stats.get("mean_luma", 128) < 5
        or stats.get("mean_luma", 128) > 235
        or stats.get("bright_ratio", 0) > 0.25
        or stats.get("dark_ratio", 0) > 0.95
    ):
        return "low_quality"
    return None
