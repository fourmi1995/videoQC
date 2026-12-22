"""降质候选生成器（P2-2）：不重新生成，直接对已有 clip 做可控降质。

输入/输出统一为 uint8 RGB 帧数组 `(K, H, W, 3)`（与 `videoqc.io.load_frames` 一致）。

用法：
  clipped = apply_degradation(frames, "low_res", scale=0.25)
  clipped = apply_degradation(frames, "frame_shuffle", seed=42)
  out_mp4 = write_mp4(clipped, "/tmp/deg.mp4", fps=8)

降质类型（`wrong_prompt` 是元数据层替换 prompt，视频帧不变，由调用方改 prompt）：
  - low_res: 先缩到 `scale` 倍再用双线性插值放大回原尺寸（模糊/细节丢失）
  - noise: 高斯噪声（sigma）
  - truncate: 保留前 ratio 比例帧
  - frame_shuffle: 帧序随机打乱（默认相邻两帧互换，seed 可复现）
  - frozen: 后半段替换为某一帧（重复/冻结）
  - fewer_steps: 需要重新生成（少采样步数），帧级不可变换 → 抛 ValueError
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

DEGRADATIONS: tuple[str, ...] = (
    "fewer_steps",      # 若保留生成配置：减少采样步数重生成（可选）
    "low_res",          # 降低分辨率后还原尺寸
    "noise",            # 高斯噪声 / 视频压缩噪声
    "truncate",         # 截断帧序列
    "frame_shuffle",    # 相邻帧乱序 / 交换
    "frozen",           # 冻结部分帧（重复帧）
    "wrong_prompt",     # 元数据层替换 prompt（不改视频）
)
FRAME_LEVEL: tuple[str, ...] = ("low_res", "noise", "truncate", "frame_shuffle", "frozen", "wrong_prompt")


def _as_frames(frames) -> np.ndarray:
    arr = np.asarray(frames)
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError(f"frames 需为 (K, H, W, 3) uint8 数组，得到 {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError("frames 不能为空")
    return arr.astype(np.uint8, copy=False)


def low_res(frames, scale: float = 0.25) -> np.ndarray:
    """缩小到 scale 倍再放大回原尺寸。"""
    arr = _as_frames(frames)
    if not 0.0 < float(scale) <= 1.0:
        raise ValueError("scale 需在 (0, 1] 内")
    k, h, w, _ = arr.shape
    th, tw = max(2, int(round(h * scale))), max(2, int(round(w * scale)))
    out = np.empty_like(arr)
    for i in range(k):
        im = Image.fromarray(arr[i]).resize((tw, th), Image.BILINEAR).resize((w, h), Image.BILINEAR)
        out[i] = np.asarray(im, dtype=np.uint8)
    return out


def add_noise(frames, sigma: float = 20.0, seed: int = 0) -> np.ndarray:
    """加高斯噪声（sigma 为 0–255 像素尺度）。"""
    arr = _as_frames(frames)
    if sigma < 0:
        raise ValueError("sigma 不能为负")
    if sigma == 0:
        return arr.copy()
    rng = np.random.default_rng(seed)
    noisy = arr.astype(np.float32) + rng.normal(0.0, sigma, arr.shape).astype(np.float32)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def truncate(frames, ratio: float = 0.5) -> np.ndarray:
    """只保留前 ratio 比例帧（至少 2 帧，除非原片只有 1 帧）。"""
    arr = _as_frames(frames)
    if not 0.0 < float(ratio) <= 1.0:
        raise ValueError("ratio 需在 (0, 1] 内")
    k = arr.shape[0]
    n = k if k <= 1 else max(2, int(round(k * ratio)))
    return arr[:n].copy()


def frame_shuffle(frames, seed: int = 0, adjacent: bool = True) -> np.ndarray:
    """帧乱序：默认相邻两帧互换；adjacent=False 时用 seed 随机排列。"""
    arr = _as_frames(frames)
    k = arr.shape[0]
    if k <= 1:
        return arr.copy()
    if adjacent:
        idx = list(range(k))
        for i in range(0, k - 1, 2):
            idx[i], idx[i + 1] = idx[i + 1], idx[i]
        return arr[idx].copy()
    rng = np.random.default_rng(seed)
    return arr[rng.permutation(k)].copy()


def freeze(frames, ratio: float = 0.5, hold_index: int | None = None) -> np.ndarray:
    """把后半段 ratio 比例帧替换为同一帧（重复/冻结）。"""
    arr = _as_frames(frames).copy()
    if not 0.0 < float(ratio) <= 1.0:
        raise ValueError("ratio 需在 (0, 1] 内")
    k = arr.shape[0]
    if k <= 1:
        return arr
    hold = (k // 2) if hold_index is None else max(0, min(k - 1, int(hold_index)))
    start = max(1, int(round(k * (1.0 - ratio))))
    arr[start:] = arr[hold]
    return arr


def wrong_prompt(frames, **_: object) -> np.ndarray:
    """元数据层降质：视频帧不变，仅由调用方替换 prompt。"""
    return _as_frames(frames).copy()


def apply_degradation(frames, name: str, **kwargs) -> np.ndarray:
    """按 name 对帧序列做降质变换，返回新的 uint8 帧数组。"""
    if name == "low_res":
        return low_res(frames, **kwargs)
    if name == "noise":
        return add_noise(frames, **kwargs)
    if name == "truncate":
        return truncate(frames, **kwargs)
    if name == "frame_shuffle":
        return frame_shuffle(frames, **kwargs)
    if name == "frozen":
        return freeze(frames, **kwargs)
    if name == "wrong_prompt":
        return wrong_prompt(frames, **kwargs)
    if name == "fewer_steps":
        raise ValueError("fewer_steps 需重新生成（减少采样步数），不能在帧级降质")
    raise ValueError(f"未知降质: {name!r}；可用帧级类型: {', '.join(FRAME_LEVEL)}")


def write_mp4(frames, out_path: str | Path, fps: int = 8) -> Path:
    """把帧数组写成 mp4（ffmpeg rawvideo 管道，供 teacher 标注/人工抽检复用）。"""
    arr = _as_frames(frames)
    k, h, w, _ = arr.shape
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(int(fps)), "-i", "-",
        "-c:v", "mpeg4", "-q:v", "3", str(out),
    ]
    proc = subprocess.run(cmd, input=arr.tobytes(), capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 写视频失败: {proc.stderr.decode('utf-8', 'ignore')[:300]}")
    return out
