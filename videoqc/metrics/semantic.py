"""T3 语义对齐指标（CLIP-I / VLM rubric 分）。

定义见 docs/metric_definitions.md §3.3。
"""

from __future__ import annotations

import numpy as np

from . import encoders


def clip_i_details(frames, text: str, *, embeddings=None, feature: str = "clip") -> dict:
    """T3.1 抽帧与 prompt 的 CLIP 余弦逐帧统计（mean / min / max / std / first）。

    `embeddings` 可由调用方预先算好（与 T2.1 共用一次 CLIP 图像前向）。
    prompt 为空或帧为空时统计量为 None。
    """
    emb = (
        encoders.embed_images(frames, feature=feature)
        if embeddings is None
        else np.asarray(embeddings, dtype=np.float32)
    )
    k = int(emb.shape[0]) if emb.ndim == 2 else 0
    base = {
        "feature": feature,
        "model": encoders.model_name(feature),
        "frames": k,
    }
    if k == 0 or not text or not str(text).strip():
        return {**base, "mean": None, "min": None, "max": None, "std": None, "first": None}

    t = encoders.embed_text(str(text), feature=feature)
    sims = emb @ t

    def _r(x: float) -> float:
        return round(float(x), 6)

    return {
        **base,
        "mean": _r(sims.mean()),
        "min": _r(sims.min()),
        "max": _r(sims.max()),
        "std": _r(sims.std()),
        "first": _r(sims[0]),
    }


def clip_i_frames(frames, text: str, *, embeddings=None) -> float:
    """T3.1 抽帧与 prompt 的 CLIP 余弦均值（-1..1，越高越对齐）。"""
    d = clip_i_details(frames, text, embeddings=embeddings)
    if d["mean"] is None:
        raise ValueError("T3.1 clip_i 需要非空 prompt 且视频帧数 > 0")
    return d["mean"]
