"""Best-of-N 候选选择（P4-1/P4-2）。"""

from __future__ import annotations

from typing import Mapping


def select_top_k(scores: Mapping[str, float], k: int = 1) -> list[str]:
    """按 score 从高到低返回前 k 个候选 id（稳定排序：同分按 id 升序）。"""
    if k < 1:
        return []
    items = sorted(scores.items(), key=lambda kv: (-float(kv[1]), str(kv[0])))
    return [cid for cid, _ in items[:k]]


def select_by_strategy(
    candidates: Mapping[str, Mapping[str, float]],
    strategy: str = "reward",
) -> str:
    """从候选中选一个；候选结构 {cand_id: {"reward": x, "clip_i": y, ...}}。

    strategy ∈ {"random", "clip_i", "reward", "oracle"}；TODO(P4-2) 实现随机/多策略对比。
    """
    raise NotImplementedError("TODO(P4-2): 多策略选择（random / clip_i / reward / oracle）")
