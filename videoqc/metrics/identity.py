"""T2 主体 / 身份一致性指标。

定义见 docs/metric_definitions.md §3.2。
"""

from __future__ import annotations

import numpy as np

from . import encoders

MAX_ALL_PAIRS = 32


def frame_frame_similarity(frames, *, feature: str = "clip", embeddings=None) -> dict:
    """T2.1 帧间主体相似度（均值 / 最小 / 标准差）。

    feature: "clip"（默认，openai/clip-vit-base-patch32）或 "dino"（DINOv2-small）。
    对抽帧 embedding 计算相邻帧余弦 `adj` 与全对余弦（均匀抽样最多 32 对）；
    主指标取 `adj_mean`（与 EdgeDiff `frame_consistency` 对齐），另返回 min / std。
    帧数 < 2 时各统计量为 None。`embeddings` 可由调用方预先算好以复用（T3.1 共用）。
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
    if k < 2:
        return {
            **base,
            "adj_mean": None,
            "adj_min": None,
            "adj_std": None,
            "all_mean": None,
            "all_min": None,
            "all_std": None,
            "pairs": 0,
        }

    sim = emb @ emb.T
    adj = np.diag(sim, k=1)
    iu = np.triu_indices(k, k=1)
    all_vals = sim[iu]
    if all_vals.size > MAX_ALL_PAIRS:
        pick = np.linspace(0, all_vals.size - 1, MAX_ALL_PAIRS).round().astype(int)
        sampled = all_vals[pick]
    else:
        sampled = all_vals

    def _r(x: float) -> float:
        return round(float(x), 6)

    return {
        **base,
        "adj_mean": _r(adj.mean()),
        "adj_min": _r(adj.min()),
        "adj_std": _r(adj.std()),
        "all_mean": _r(sampled.mean()),
        "all_min": _r(sampled.min()),
        "all_std": _r(sampled.std()),
        "pairs": int(sampled.size),
        "all_pairs_total": int(all_vals.size),
    }


def reference_similarity(frames, ref_image, *, feature: str = "clip", embeddings=None) -> float | None:
    """T2.2 与参考图（主体/角色/商品）的相似度；无参考图返回 None。"""
    if ref_image is None:
        return None
    emb = (
        encoders.embed_images(frames, feature=feature)
        if embeddings is None
        else np.asarray(embeddings, dtype=np.float32)
    )
    if emb.ndim != 2 or emb.shape[0] == 0:
        return None
    ref = encoders.embed_images([ref_image], feature=feature)
    return round(float((emb @ ref[0]).mean()), 6)
