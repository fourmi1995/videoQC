"""T1 时序一致性指标（P1 已实现，依赖 numpy / scikit-image / scipy）。

定义见 docs/metric_definitions.md §3.1。
"""

from __future__ import annotations

import numpy as np

from ._common import as_float_frames, gray_frames, subsample_pair_indices


def temporal_jitter(frames) -> float:
    """T1.3 相邻帧平均绝对像素差（0–255 尺度，越小越稳）。

    与 EdgeDiff eval/metrics.py::temporal_jitter 口径一致。
    """
    xs = as_float_frames(frames)
    if len(xs) < 2:
        return 0.0
    diffs = [float(np.abs(xs[i + 1] - xs[i]).mean()) for i in range(len(xs) - 1)]
    return round(float(np.mean(diffs)), 3)


def frame_ssim(frames) -> float:
    """T1.1 相邻帧 SSIM 均值（0–1，越高越稳，RGB，data_range=255）。"""
    from skimage.metrics import structural_similarity as ssim

    xs = as_float_frames(frames)
    if len(xs) < 2:
        return 1.0
    vals = []
    for i in range(len(xs) - 1):
        a, b = xs[i], xs[i + 1]
        if a.ndim == 2:
            vals.append(float(ssim(a, b, data_range=255.0)))
        else:
            vals.append(float(ssim(a, b, channel_axis=-1, data_range=255.0)))
    return round(float(np.mean(vals)), 5)


def flicker(frames) -> float:
    """T1.4 亮度闪烁：帧均 luma 绝对差均值（0–255 尺度，越小越稳）。"""
    gs = gray_frames(frames)
    if len(gs) < 2:
        return 0.0
    luma = [float(g.mean()) for g in gs]
    diffs = [abs(luma[i + 1] - luma[i]) for i in range(len(luma) - 1)]
    return round(float(np.mean(diffs)), 3)


def _resize_gray_01(gray: np.ndarray, max_side: int) -> np.ndarray:
    """把 luma 帧（0–255）缩放到最长边 ≤ max_side 并归一到 0–1。"""
    h, w = gray.shape[:2]
    scale = min(1.0, float(max_side) / max(h, w))
    if scale < 1.0:
        from skimage.transform import resize

        th = max(8, int(round(h * scale)))
        tw = max(8, int(round(w * scale)))
        gray = resize(gray, (th, tw), order=1, anti_aliasing=True, preserve_range=True)
    return (gray.astype(np.float32) / 255.0).clip(0.0, 1.0)


def flow_analysis(
    frames,
    *,
    max_side: int = 240,
    max_pairs: int = 8,
    static_mag: float = 0.5,
) -> dict:
    """光流分析（T1.2 与 T6.1 共用）：TV-L1 光流 + warp 误差 + 运动统计。

    约定（已实测）：`flow = optical_flow_tvl1(next, prev)` 返回 (v, u)，使得
    `prev(y + v, x + u) ≈ next(y, x)`；warp 误差 = mean(|warp(prev) - next|)。
    返回的误差是 0–1 尺度（像素值归一化后）。
    """
    from scipy.ndimage import map_coordinates
    from skimage.registration import optical_flow_tvl1

    gs = [_resize_gray_01(g, max_side) for g in gray_frames(frames)]
    n_pairs = len(gs) - 1
    if n_pairs <= 0:
        return {
            "pairs": 0, "flow_warp_error": 0.0, "mag_mean": 0.0,
            "mag_std": 0.0, "static_ratio": 0.0, "max_side": max_side,
        }
    pair_ids = subsample_pair_indices(n_pairs, max_pairs)
    errs: list[float] = []
    mags_mean: list[float] = []
    mags_std: list[float] = []
    for i in pair_ids:
        prev, nxt = gs[i], gs[i + 1]
        flow = optical_flow_tvl1(nxt, prev)
        v, u = flow[0], flow[1]
        h, w = prev.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        warped = map_coordinates(prev, [yy + v, xx + u], order=1, mode="nearest")
        errs.append(float(np.abs(warped - nxt).mean()))
        mag = np.sqrt(v * v + u * u)
        mags_mean.append(float(mag.mean()))
        mags_std.append(float(mag.std()))
    static_ratio = float(sum(1 for m in mags_mean if m < static_mag) / len(mags_mean))
    return {
        "pairs": len(pair_ids),
        "flow_warp_error": round(float(np.mean(errs)), 5),
        "mag_mean": round(float(np.mean(mags_mean)), 4),
        "mag_std": round(float(np.mean(mags_std)), 4),
        "static_ratio": round(static_ratio, 4),
        "max_side": max_side,
    }


def flow_warp_error(frames, *, max_side: int = 240, max_pairs: int = 8) -> float:
    """T1.2 光流 warp 误差（0–1，越小越稳）。"""
    return float(flow_analysis(frames, max_side=max_side, max_pairs=max_pairs)["flow_warp_error"])
