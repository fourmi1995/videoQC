"""T6 运动统计（辅助特征，不单独作为门禁）。

定义见 docs/metric_definitions.md §3.6。
"""

from __future__ import annotations

from .temporal import flow_analysis


def flow_magnitude_stats(frames, *, max_side: int = 240, max_pairs: int = 8) -> dict:
    """T6.1 光流模长统计与静态帧比例（复用 TV-L1 光流分析）。"""
    return flow_analysis(frames, max_side=max_side, max_pairs=max_pairs)
