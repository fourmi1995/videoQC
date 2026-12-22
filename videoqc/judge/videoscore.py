"""VideoScore-v1.1（Mantis-Idefics2 回归头）打分封装，供 pipeline decision fallback gate 使用。

口径与离线基线 `results/videoscore_all60.json` 一致：48 帧均匀抽帧（av 解码、原分辨率）
+ 4-bit nf4 量化 + 同一 QUERY_TEMPLATE；分数对人工总分 ρ=+0.815，是目前最强单信号。
模型目录优先级：参数 `model_dir` > 环境变量 `VIDEOQC_VIDEOSCORE_MODEL` > 默认路径。
缺 CUDA/依赖/权重时抛异常，由 pipeline 降级为「不启用 gate」。
"""

from __future__ import annotations

import os
import time
from typing import Any

DEFAULT_VIDEOSCORE_DIR = "/root/.cache/huggingface/models/TIGER-Lab/VideoScore-v1.1"
VS_DIMS = ("VQ", "TC", "DD", "TVA", "FC")
HUMAN_DIMS = (
    "visual_quality",
    "temporal_consistency",
    "dynamic_degree",
    "text_to_video_alignment",
    "factual_consistency",
)
DIM_MAP = dict(zip(VS_DIMS, HUMAN_DIMS))

QUERY_TEMPLATE = """Suppose you are an expert in judging and evaluating the quality of AI-generated videos,
please watch the following frames of a given video and see the text prompt for generating the video,
then give scores from 5 different dimensions:
(1) visual quality: the quality of the video in terms of clearness, resolution, brightness, and color
(2) temporal consistency, both the consistency of objects or humans and the smoothness of motion or movements
(3) dynamic degree, the degree of dynamic changes
(4) text-to-video alignment, the alignment between the text prompt and the video content
(5) factual consistency, the consistency of the video content with the common-sense and factual knowledge
for each dimension, output a float number from 1.0 to 4.0,
the higher the number is, the better the video performs in that sub-score, 
the lowest 1.0 means Bad, the highest 4.0 means Perfect/Real
Here is an output example:
visual quality: 3.2
temporal consistency: 2.7
dynamic degree: 4.0
text-to-video alignment: 2.3
factual consistency: 1.8
For this video, the text prompt is "{text_prompt}",
all the frames of video are as follows:
"""

_CACHE: dict[str, dict[str, Any]] = {}


def resolve_model_dir(model_dir: str | None = None) -> str:
    return model_dir or os.environ.get("VIDEOQC_VIDEOSCORE_MODEL") or DEFAULT_VIDEOSCORE_DIR


def _load(mdir: str) -> dict[str, Any]:
    if mdir in _CACHE:
        return _CACHE[mdir]

    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig
    from mantis.models.idefics2 import Idefics2ForSequenceClassification

    if not torch.cuda.is_available():
        raise RuntimeError("VideoScore-v1.1 需要 CUDA GPU（4-bit nf4 量化）")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    processor = AutoProcessor.from_pretrained(mdir)
    model = Idefics2ForSequenceClassification.from_pretrained(
        mdir, quantization_config=bnb_config, device_map="auto",
    )
    model.eval()
    tok = {"model": model, "processor": processor, "device": model.device, "name": mdir}
    _CACHE[mdir] = tok
    return tok


def sample_frames(video_path: str, max_frames: int = 48):
    """与离线脚本 run_videoscore.py 完全一致的均匀抽帧（av 解码，不缩放）。"""
    import av
    import numpy as np
    from PIL import Image

    container = av.open(str(video_path))
    total = container.streams.video[0].frames
    if total <= 0:
        total = sum(1 for _ in container.decode(video=0))
        container.seek(0)

    if total > max_frames:
        indices = np.arange(0, total, total / max_frames).astype(int)
    else:
        indices = np.arange(total)

    frames = []
    for i, frame in enumerate(container.decode(video=0)):
        if i in indices:
            frames.append(Image.fromarray(frame.to_ndarray(format="rgb24")))
        if len(frames) >= len(indices):
            break
    container.close()
    return frames


def score_videoscore(
    video_path: str,
    prompt: str,
    *,
    model_dir: str | None = None,
    max_frames: int = 48,
) -> dict[str, Any]:
    """对单条视频跑 VideoScore-v1.1，返回 5 维分 + mean。"""
    import numpy as np
    import torch

    t0 = time.time()
    mdir = resolve_model_dir(model_dir)
    tok = _load(mdir)
    model, processor = tok["model"], tok["processor"]

    frames = sample_frames(video_path, max_frames)
    if not frames:
        raise ValueError("VideoScore 抽帧为空")

    eval_prompt = QUERY_TEMPLATE.format(text_prompt=prompt or "") + "<image> " * len(frames)
    inputs = processor(text=eval_prompt, images=frames, return_tensors="pt")
    inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits[0].cpu().tolist()
    scores = {dim: round(float(val), 4) for dim, val in zip(VS_DIMS, logits)}
    for dim, val in zip(VS_DIMS, logits):
        scores[DIM_MAP[dim]] = round(float(val), 4)
    return {
        "model": mdir,
        "scores": scores,
        "mean": round(float(np.mean(logits)), 4),
        "num_frames": len(frames),
        "elapsed_s": round(time.time() - t0, 2),
    }
