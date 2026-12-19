"""从 ClipReport 提取 reward 模型输入特征（P3-1）。"""

from __future__ import annotations

from typing import Any


def extract_features(report: dict[str, Any]) -> dict[str, float]:
    """把 ClipReport（或等价 dict）摊平为 float 特征字典。TODO(P3-1)。

    规则：
      - 只取 normalized（0–1）与少量 details 数值；缺失维度不填（由下游填充/掩码）；
      - 可选加入 prompt 特征（长度、是否含文字、是否含人物等）。
    """
    raise NotImplementedError("TODO(P3-1): reward 特征提取，见 docs/metric_definitions.md §4")
