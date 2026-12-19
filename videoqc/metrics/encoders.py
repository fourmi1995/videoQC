"""CLIP / DINO 图像与文本 embedding 封装（T2 / T3 共用，懒加载）。

模型选择优先级：环境变量 `VIDEOQC_CLIP_MODEL` / `LOCAL_CLIP_DIR`（CLIP）或
`VIDEOQC_DINO_MODEL`（DINO）> 默认值。默认 `openai/clip-vit-base-patch32`（CPU 友好）。
换权重即视为换口径，必须重新校准归一化区间并在报告中记录 `meta.models.clip`。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"
DEFAULT_DINO_MODEL = "facebook/dinov2-small"

_CACHE: dict[str, dict[str, Any]] = {}


def model_name(feature: str = "clip") -> str:
    """返回实际使用的模型名/本地路径（优先环境变量）。"""
    if feature == "clip":
        return (
            os.environ.get("VIDEOQC_CLIP_MODEL")
            or os.environ.get("LOCAL_CLIP_DIR")
            or DEFAULT_CLIP_MODEL
        )
    if feature == "dino":
        return os.environ.get("VIDEOQC_DINO_MODEL") or DEFAULT_DINO_MODEL
    raise ValueError(f"不支持的 feature: {feature!r}（可选 'clip' / 'dino'）")


def _as_pil(img):
    from PIL import Image

    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, (str, Path)):
        return Image.open(img).convert("RGB")
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def _load(feature: str) -> dict[str, Any]:
    if feature in _CACHE:
        return _CACHE[feature]
    if feature not in ("clip", "dino"):
        raise ValueError(f"不支持的 feature: {feature!r}（可选 'clip' / 'dino'）")

    import torch
    from transformers import AutoImageProcessor, AutoModel, AutoProcessor, CLIPModel

    name = model_name(feature)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if feature == "clip":
        model = CLIPModel.from_pretrained(name)
        processor = AutoProcessor.from_pretrained(name)
    else:
        model = AutoModel.from_pretrained(name)
        processor = AutoImageProcessor.from_pretrained(name)
    model.to(device).eval()
    tok = {
        "feature": feature,
        "model": model,
        "processor": processor,
        "device": device,
        "name": name,
    }
    _CACHE[feature] = tok
    return tok


def _pool(feature: str, out):
    import torch

    if isinstance(out, torch.Tensor):
        return out
    # 兼容部分 transformers 版本返回 BaseModelOutput / CLIPOutput
    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        val = getattr(out, attr, None)
        if val is not None:
            return val
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state[:, 0]
    if isinstance(out, (tuple, list)) and out:
        return out[0]
    raise TypeError(f"无法从模型输出提取 embedding: {type(out)!r}")


def embed_images(images, *, feature: str = "clip", batch_size: int = 16) -> np.ndarray:
    """批量提取图像 embedding，L2 归一化，返回 (N, D) float32。"""
    import torch

    tok = _load(feature)
    model, processor, device = tok["model"], tok["processor"], tok["device"]
    imgs = [_as_pil(x) for x in images]
    if not imgs:
        return np.zeros((0, 0), dtype=np.float32)

    feats: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(imgs), batch_size):
            batch = processor(images=imgs[i : i + batch_size], return_tensors="pt")
            pixel_values = batch["pixel_values"].to(device)
            if feature == "clip":
                out = model.get_image_features(pixel_values=pixel_values)
            else:
                out = model(pixel_values=pixel_values)
            out = _pool(feature, out)
            out = torch.nn.functional.normalize(out.float(), dim=-1)
            feats.append(out.cpu().numpy())
    return np.concatenate(feats, axis=0).astype(np.float32)


def embed_text(text: str, *, feature: str = "clip") -> np.ndarray:
    """提取文本 embedding（仅 CLIP），L2 归一化，返回 (D,) float32。"""
    if feature != "clip":
        raise ValueError(f"feature={feature!r} 不支持文本 embedding（仅 'clip'）")
    import torch

    tok = _load("clip")
    model, processor, device = tok["model"], tok["processor"], tok["device"]
    enc = processor(text=[str(text)], return_tensors="pt", padding=True, truncation=True, max_length=77)
    inputs = {k: v.to(device) for k, v in enc.items() if hasattr(v, "to")}
    with torch.no_grad():
        out = model.get_text_features(**inputs)
    out = _pool("clip", out)
    out = torch.nn.functional.normalize(out.float(), dim=-1)
    return out[0].cpu().numpy().astype(np.float32)
