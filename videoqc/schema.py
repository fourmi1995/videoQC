"""VideoQC 统一的数据结构与归一化工具（P0 定义；P1 指标层按此输出）。

约定见 docs/metric_definitions.md：
  - 每个维度输出 raw + normalized(0–1, 越大越好) + flag + details；
  - 聚合/三档决策在 P3 用标注数据学习，本模块只提供数据结构与纯函数工具。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Direction = Literal["higher_is_better", "lower_is_better"]
Decision = Literal["accept", "retry", "reject", "unknown"]

SCHEMA_VERSION = "0.1"


def clamp01(x: float) -> float:
    """把数值夹到 [0, 1]。"""
    return max(0.0, min(1.0, float(x)))


def normalize(
    value: float | None,
    low: float,
    high: float,
    direction: Direction,
) -> float | None:
    """把 raw 值线性映射到 0–1（统一「越大越好」）。

    - higher_is_better：low→0，high→1；
    - lower_is_better：low→1，high→0（即反转）；
    - value 为 None 原样返回；结果夹到 [0, 1]。
    """
    if value is None:
        return None
    if high <= low:
        raise ValueError(f"normalize 需要 high > low，收到 low={low} high={high}")
    t = clamp01((float(value) - low) / (high - low))
    if direction == "lower_is_better":
        t = 1.0 - t
    return round(t, 4)


@dataclass
class DimensionScore:
    """单个指标的评分记录。"""

    name: str
    raw: float | None = None
    normalized: float | None = None
    flag: str | None = None
    direction: Direction = "higher_is_better"
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ClipReport:
    """单个视频片段的评分报告。"""

    video_path: str
    prompt: str | None = None
    dimensions: dict[str, DimensionScore] = field(default_factory=dict)
    decision: Decision = "unknown"
    score: float | None = None
    suggested_actions: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def weighted_total(
    dims: dict[str, DimensionScore | dict],
    weights: dict[str, float],
    *,
    require_all: bool = False,
) -> float | None:
    """对可用维度（normalized 非空）做加权平均，返回 0–1；权重不要求归一化。

    require_all=True 时，只要 weights 中任一维度缺失（或 normalized 为 None）就返回 None。
    dims value 可以是 DimensionScore dataclass 或 dict (兼容 json 反序列化后的结构)。
    """
    num = 0.0
    den = 0.0
    for name, w in weights.items():
        if w <= 0:
            continue
        d = dims.get(name)
        if d is None:
            if require_all:
                return None
            continue
        # 兼容 DimensionScore dataclass 和 dict
        if isinstance(d, dict):
            nv = d.get("normalized")
        else:
            nv = getattr(d, "normalized", None)
        if nv is None:
            if require_all:
                return None
            continue
        num += float(w) * float(nv)
        den += float(w)
    if den == 0:
        return None
    return round(num / den, 4)


__all__ = [
    "SCHEMA_VERSION",
    "Direction",
    "Decision",
    "clamp01",
    "normalize",
    "DimensionScore",
    "ClipReport",
    "weighted_total",
]
