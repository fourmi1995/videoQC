"""指标层（P1 实现）。

约定：所有指标函数接收 RGB uint8 帧序列（list[np.ndarray]，形状 (H, W, 3)），
输出原始值（float / dict）；归一化与 flag 规则见 docs/metric_definitions.md。
"""

from __future__ import annotations

METRIC_MODULES = ("temporal", "identity", "semantic", "quality", "text", "motion")

__all__ = list(METRIC_MODULES)
