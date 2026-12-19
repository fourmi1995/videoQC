"""Track A：特征融合 GBDT / 逻辑回归基线（P3-1）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def train_gbdt(features_path: str | Path, label_key: str = "usable", out_path: str | Path | None = None) -> Any:
    """在标注数据上训练 GBDT/逻辑回归，保存模型与指标。TODO(P3-1)。"""
    raise NotImplementedError("TODO(P3-1): train_gbdt，需先完成 P2 偏好数据")


def predict_gbdt(model: Any, features: dict[str, float]) -> float:
    """输出 0–1 的可用概率 / 偏好分。TODO(P3-1)。"""
    raise NotImplementedError("TODO(P3-1): predict_gbdt")
