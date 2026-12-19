"""Reward 概率校准（Platt scaling / isotonic）与阈值选择（P3-3）。"""

from __future__ import annotations

from typing import Any


def fit_calibrator(scores: list[float], labels: list[int], method: str = "platt") -> dict[str, Any]:
    """拟合校准器，返回可序列化参数；同时计算 ECE。TODO(P3-3)。"""
    raise NotImplementedError("TODO(P3-3): 校准，见 docs/metric_definitions.md §4 / P3-3")


def apply_calibrator(calibrator: dict[str, Any], score: float) -> float:
    """把原始 reward 分映射为校准后的可用概率。TODO(P3-3)。"""
    raise NotImplementedError("TODO(P3-3): 应用校准器")
