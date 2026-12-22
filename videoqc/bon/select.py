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
    *,
    seed: int = 0,
    key: str | None = None,
) -> str:
    """从候选中选一个；候选结构 {cand_id: {"reward": x, "clip_i": y, ...}}。

    strategy ∈ {"random", "clip_i", "reward", "oracle"}：
      - random：按 (seed, cand_id) 确定性伪随机选（同分/同 seed 可复现，默认 key="random"）；
      - clip_i：按候选的 "clip_i" 分最高选（可被 key 覆盖）；
      - reward：按候选的 "reward" 分最高选（可被 key 覆盖）；
      - oracle：按候选的 "oracle" 分最高选（真实质量，用于上界对照，不参与实际选择）。
    空候选 → ValueError；未知策略 → ValueError。
    """
    if not candidates:
        raise ValueError("candidates 不能为空")
    strat = str(strategy).lower()
    if strat == "random":
        import hashlib

        def _h(cid: str) -> str:
            return hashlib.sha256(f"{seed}:{cid}".encode("utf-8")).hexdigest()

        return min(candidates.keys(), key=lambda cid: (_h(str(cid)), str(cid)))
    field_name = {"clip_i": "clip_i", "reward": "reward", "oracle": "oracle"}.get(strat)
    if field_name is None:
        raise ValueError(f"未知 strategy: {strategy!r}（可选 random / clip_i / reward / oracle）")
    k = key or field_name
    scored: dict[str, float] = {}
    for cid, vals in candidates.items():
        v = vals.get(k) if isinstance(vals, Mapping) else None
        if v is None:
            v = vals.get(field_name) if isinstance(vals, Mapping) else None
        if v is None:
            raise KeyError(f"候选 {cid!r} 缺少策略字段 {k!r}")
        scored[str(cid)] = float(v)
    return select_top_k(scored, 1)[0]


__all__ = ["select_top_k", "select_by_strategy"]
