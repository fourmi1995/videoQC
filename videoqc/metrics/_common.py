"""指标层公共工具（帧格式转换、抽帧等）。"""

from __future__ import annotations

import numpy as np


def as_float_frames(frames) -> list[np.ndarray]:
    """把帧序列转成 float32 数组列表；空输入报错。"""
    arr = [np.asarray(f, dtype=np.float32) for f in frames]
    if not arr:
        raise ValueError("frames 为空")
    return arr


def gray_frames(frames) -> list[np.ndarray]:
    """按 BT.601 luma 转灰度（0–255 尺度 float32）。"""
    out = []
    for f in as_float_frames(frames):
        if f.ndim == 2:
            out.append(f)
        else:
            out.append(0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2])
    return out


def subsample_pair_indices(n_pairs: int, max_pairs: int) -> list[int]:
    """从 0..n_pairs-1 里均匀挑最多 max_pairs 个下标（含首尾）。"""
    if n_pairs <= 0:
        return []
    if max_pairs <= 0 or n_pairs <= max_pairs:
        return list(range(n_pairs))
    if max_pairs == 1:
        return [0]
    idx = [round(j * (n_pairs - 1) / (max_pairs - 1)) for j in range(max_pairs)]
    return sorted(set(idx))
