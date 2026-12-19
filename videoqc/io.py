"""视频探测与解码（基于系统 ffmpeg/ffprobe，方便 Mac/CPU 无 torch 环境跑通 P1）。"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np


def _require(binary: str) -> str:
    p = shutil.which(binary)
    if not p:
        raise RuntimeError(f"需要系统 {binary}（macOS 可 `brew install ffmpeg`）")
    return p


def _float(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def _parse_fps(s: str | None) -> float:
    if not s or s == "0/0":
        return 0.0
    if "/" in s:
        a, b = s.split("/", 1)
        return float(a) / float(b) if float(b) else 0.0
    return float(s)


def probe_video(path: str | Path) -> dict:
    """用 ffprobe 读取宽高、fps、时长、帧数等元信息。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(str(path))
    cmd = [
        _require("ffprobe"),
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration,codec_name",
        "-show_entries", "format=duration,size",
        "-of", "json",
        str(path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    data = json.loads(out or "{}")
    st = (data.get("streams") or [{}])[0]
    fmt = data.get("format") or {}
    fps = _parse_fps(st.get("avg_frame_rate")) or _parse_fps(st.get("r_frame_rate"))
    duration = _float(st.get("duration")) or _float(fmt.get("duration"))
    nb_raw = st.get("nb_frames")
    nb_frames = int(_float(nb_raw)) if nb_raw not in (None, "N/A") else 0
    return {
        "path": str(path),
        "width": int(_float(st.get("width"))),
        "height": int(_float(st.get("height"))),
        "fps": round(fps, 3),
        "duration_s": round(duration, 3),
        "nb_frames": nb_frames,
        "codec": st.get("codec_name"),
        "size_bytes": int(_float(fmt.get("size"))),
    }


def subsample_indices(total: int, k: int) -> list[int]:
    """从 total 帧里均匀取 k 帧（含首尾）；total <= k 时全取。"""
    if total <= 0:
        return []
    if k <= 0:
        raise ValueError("k 必须 > 0")
    if total <= k:
        return list(range(total))
    if k == 1:
        return [0]
    idx = [round(j * (total - 1) / (k - 1)) for j in range(k)]
    return sorted(set(idx))


def load_frames(path: str | Path, num_frames: int = 16, max_side: int = 480) -> np.ndarray:
    """解码视频为 RGB uint8 帧序列，等比缩放使最长边 ≤ max_side，并均匀抽 num_frames 帧。

    返回形状 `(K, H, W, 3)` 的 uint8 数组。
    说明：本地 CPU 档一次性解码（最多 1024 帧），适合短视频；长视频后续可改流式抽帧。
    """
    info = probe_video(path)
    w, h = info["width"], info["height"]
    if w <= 0 or h <= 0:
        raise RuntimeError(f"无法读取视频分辨率: {path}")
    scale = min(1.0, float(max_side) / float(max(w, h)))
    tw = max(2, int(round(w * scale)) // 2 * 2)
    th = max(2, int(round(h * scale)) // 2 * 2)
    cmd = [
        _require("ffmpeg"),
        "-v", "error",
        "-i", str(path),
        "-vf", f"scale={tw}:{th}",
        "-frames:v", "1024",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 解码失败: {proc.stderr.decode('utf-8', 'ignore')[:400]}")
    frame_bytes = tw * th * 3
    n = len(proc.stdout) // frame_bytes
    if n == 0:
        raise RuntimeError(f"ffmpeg 解码得到 0 帧: {path}")
    arr = np.frombuffer(proc.stdout[: n * frame_bytes], dtype=np.uint8).reshape(n, th, tw, 3)
    idx = subsample_indices(n, num_frames)
    return arr[idx].copy()
