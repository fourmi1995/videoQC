"""T3 语义对齐指标（CLIP-I / VLM rubric 分）。

定义见 docs/metric_definitions.md §3.3。
"""

from __future__ import annotations


def clip_i_frames(frames, text: str) -> float:
    """T3.1 抽帧与 prompt 的 CLIP 余弦均值（-1..1，越高越对齐）。TODO(P1-3)。

    参考实现：EdgeDiff eval/metrics.py::clip_text_image（逐帧/抽帧后取均值）。
    """
    raise NotImplementedError("TODO(P1-3): CLIP-I over sampled frames，见 metric_definitions T3.1")
