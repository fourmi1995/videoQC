"""P2 偏好数据构建：变体目录、弱标签阶梯、按 prompt 划分、偏好对生成（纯函数，无 GPU）。

术语：
  - 候选（point）= 原片（`variant="original"`）或原片的降质变体；
  - 同一 clip_id 下 1 条原片 + 15 条变体构成一个候选组（16 条，供 P4 Best-of-N 复用）；
  - `penalty` 是降质严重度阶梯（0=原片，越大越严重），用于离线弱标签；
  - 真正的 VLM teacher 需 GPU（见 scripts/run_teacher_p2.py，本机不可用时标 pending）。
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# 未见生成器：样本量较小、只在 test_unseen 中评估的 source_model
UNSEEN_GENERATOR_MODELS: tuple[str, ...] = ("fastsvd", "hotshot", "zs_576w", "anidiff")

# 人工可用性阈值：human_score_sum > 10（calibration_pack_v1 最优二分类阈值）
HUMAN_USABLE_THRESHOLD = 10


@dataclass(frozen=True)
class VariantSpec:
    variant: str
    kind: str
    kwargs: dict[str, Any]
    penalty: int


# 15 条变体（= 原片之外 15 条，使候选组大小 = 16；wrong_prompt 只换 prompt 不改帧）
VARIANT_CATALOG: tuple[VariantSpec, ...] = (
    VariantSpec("low_res_050", "low_res", {"scale": 0.50}, 1),
    VariantSpec("low_res_025", "low_res", {"scale": 0.25}, 2),
    VariantSpec("low_res_015", "low_res", {"scale": 0.15}, 3),
    VariantSpec("noise_10", "noise", {"sigma": 10.0, "seed": 1}, 1),
    VariantSpec("noise_20", "noise", {"sigma": 20.0, "seed": 2}, 4),
    VariantSpec("noise_30", "noise", {"sigma": 30.0, "seed": 3}, 4),
    VariantSpec("noise_40", "noise", {"sigma": 40.0, "seed": 4}, 5),
    VariantSpec("truncate_075", "truncate", {"ratio": 0.75}, 1),
    VariantSpec("truncate_050", "truncate", {"ratio": 0.50}, 2),
    VariantSpec("shuffle_adj", "frame_shuffle", {"adjacent": True}, 3),
    VariantSpec("shuffle_rnd1", "frame_shuffle", {"adjacent": False, "seed": 11}, 3),
    VariantSpec("frozen_030", "frozen", {"ratio": 0.30}, 1),
    VariantSpec("frozen_050", "frozen", {"ratio": 0.50}, 2),
    VariantSpec("frozen_070", "frozen", {"ratio": 0.70}, 3),
    VariantSpec("wrong_prompt", "wrong_prompt", {}, 5),
)

POOL_SIZE = 1 + len(VARIANT_CATALOG)  # 16


def catalog_map() -> dict[str, VariantSpec]:
    return {s.variant: s for s in VARIANT_CATALOG}


def variant_specs() -> list[VariantSpec]:
    return list(VARIANT_CATALOG)


def parent_quality_5(human_score_sum: int | float | None) -> int:
    """把 7–20 的人工总分粗映射为 1–5 质量档（仅作弱标签，不作金标）。"""
    if human_score_sum is None:
        return 1
    s = float(human_score_sum)
    if s >= 17:
        return 5
    if s >= 14:
        return 4
    if s >= 11:
        return 3
    if s >= 9:
        return 2
    return 1


def human_usable(human_score_sum: int | float | None, threshold: int = HUMAN_USABLE_THRESHOLD) -> int:
    """human_score_sum > threshold → 1（可用），否则 0。与 parent_quality_5>=3 对齐。"""
    if human_score_sum is None:
        return 0
    return int(float(human_score_sum) > float(threshold))


def ladder_labels(human_score_sum: int | float | None, penalty: int) -> dict[str, Any]:
    """弱标签阶梯：原片质量由人工总分粗映射，变体按降质严重度扣分（clamp ≥ 1）。

    - teacher_quality = max(1, base - penalty)，teacher_usable = int(teacher_quality >= 3)；
    - 原片 penalty=0 时 teacher_usable 与 human_usable(hs>10) 完全一致；
    - 仅作弱监督（teacher_source=human_sum_ladder），非人工金标。
    """
    base = parent_quality_5(human_score_sum)
    quality = max(1, base - int(penalty)) if penalty > 0 else base
    return {
        "parent_quality": base,
        "teacher_quality": quality,
        "teacher_usable": int(quality >= 3),
        "teacher_penalty": int(penalty),
        "teacher_source": "human_sum_ladder",
    }


def rubric_composite(rubric: dict[str, Any] | None) -> float | None:
    """把 1–5 rubric 分数合成为 1–5 综合分（artifact_level 反向，权重 0.25）。

    - 正向维（prompt_alignment / subject_consistency / temporal_quality）取均值；
    - artifact_level 是「越大越差」，转成 (6 - x) 后以 0.25 权重混入；
    - 全部缺失返回 None。
    """
    if not rubric:
        return None
    pos = [rubric.get(k) for k in ("prompt_alignment", "subject_consistency", "temporal_quality")]
    pos = [float(v) for v in pos if v is not None]
    if not pos:
        return None
    base = sum(pos) / len(pos)
    art = rubric.get("artifact_level")
    if art is None:
        return round(base, 4)
    return round(base * 0.75 + (6.0 - float(art)) * 0.25, 4)


def vlm_quality_5(annotation: dict[str, Any] | None) -> int | None:
    """VLM 标注 → 1–5 质量档（四舍五入 rubric 综合分）；无标注返回 None。"""
    if not annotation:
        return None
    comp = rubric_composite(annotation.get("rubric_scores"))
    if comp is None:
        return None
    return int(max(1, min(5, round(comp))))


def vlm_labels(
    annotation: dict[str, Any] | None,
    penalty: int,
    *,
    human_score_sum: int | float | None = None,
) -> dict[str, Any]:
    """以 VLM 标注为 teacher 的弱标签（优先），无标注时回退人工总分阶梯。

    - 原片（penalty=0）：teacher_quality = vlm_quality_5，teacher_usable = (verdict == usable)；
    - 变体（penalty>0）：在原片 VLM 质量上按降质严重度扣分（clamp ≥ 1），usable 需 quality ≥ 3；
    - 无 VLM 标注 → 走 `ladder_labels`（teacher_source=human_sum_ladder）。
    """
    q0 = vlm_quality_5(annotation)
    if q0 is None:
        return ladder_labels(human_score_sum, penalty)
    quality = max(1, q0 - int(penalty)) if penalty > 0 else q0
    if penalty == 0:
        verdict = (annotation or {}).get("verdict")
        usable = int(verdict == "usable") if verdict else int(quality >= 3)
    else:
        usable = int(quality >= 3)
    return {
        "parent_quality": q0,
        "teacher_quality": quality,
        "teacher_usable": usable,
        "teacher_penalty": int(penalty),
        "teacher_source": "vlm_agent" if penalty == 0 else "vlm_agent_ladder",
        "vlm_verdict": (annotation or {}).get("verdict"),
        "vlm_rubric_composite": rubric_composite((annotation or {}).get("rubric_scores")),
        "vlm_primary_labels": list((annotation or {}).get("primary_labels") or []),
    }


def load_vlm_annotations(path: str | Path) -> dict[str, dict[str, Any]]:
    """读取 `data/processed/vlm_annotations.jsonl` → {clip_id: annotation}。"""
    out: dict[str, dict[str, Any]] = {}
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        cid = obj.get("clip_id")
        if cid:
            out[str(cid)] = obj
    return out


def assign_splits(
    clips: list[dict[str, Any]],
    *,
    seed: int = 42,
    unseen_models: tuple[str, ...] = UNSEEN_GENERATOR_MODELS,
    fracs: tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> dict[str, str]:
    """按 prompt（每 clip 一个 prompt，变体共享）划分 train/val/test，并留出未见生成器。

    - source_model ∈ unseen_models 的 clip → `test_unseen`；
    - 其余按 clip_id 排序后固定种子打乱，按 fracs 切 train/val/test。
    返回 {clip_id: split}。
    """
    splits: dict[str, str] = {}
    rest: list[str] = []
    for c in sorted(clips, key=lambda x: str(x["clip_id"])):
        if c.get("source_model") in unseen_models:
            splits[c["clip_id"]] = "test_unseen"
        else:
            rest.append(str(c["clip_id"]))
    rng = random.Random(seed)
    rng.shuffle(rest)
    n = len(rest)
    n_train = int(round(n * fracs[0]))
    n_val = int(round(n * fracs[1]))
    for i, cid in enumerate(rest):
        if i < n_train:
            splits[cid] = "train"
        elif i < n_train + n_val:
            splits[cid] = "val"
        else:
            splits[cid] = "test"
    return splits


def mismatch_prompt_map(
    clips: list[dict[str, Any]],
    splits: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """为 wrong_prompt 变体挑另一个 clip 的 prompt（按 clip_id 排序后循环错位，优先同 split 内）。

    传 `splits` 时只从**同一 split** 的 clip 里挑（避免跨 split 文本泄漏）；同 split 无可用候选时回退全量。
    """
    ordered = sorted(clips, key=lambda x: str(x["clip_id"]))
    out: dict[str, dict[str, Any]] = {}
    for i, c in enumerate(ordered):
        cid = str(c["clip_id"])
        own_split = (splits or {}).get(cid)
        pools: list[list[dict[str, Any]]] = []
        if own_split is not None:
            pools.append([x for x in ordered if (splits or {}).get(str(x["clip_id"])) == own_split])
        pools.append(ordered)
        chosen: dict[str, Any] | None = None
        for pool in pools:
            if len(pool) < 2:
                continue
            base = pool.index(c) if c in pool else 0
            for step in range(1, len(pool)):
                other = pool[(base + step) % len(pool)]
                if str(other.get("prompt", "")).strip() and other.get("prompt") != c.get("prompt"):
                    chosen = {
                        "prompt": other.get("prompt"),
                        "prompt_source_clip_id": str(other["clip_id"]),
                        "prompt_source_split": (splits or {}).get(str(other["clip_id"])),
                    }
                    break
            if chosen:
                break
        if chosen:
            out[cid] = chosen
    return out


def build_pair_rows(
    points: list[dict[str, Any]],
    *,
    seed: int = 42,
    include_variant_pairs: bool = True,
) -> list[dict[str, Any]]:
    """由 pointwise 候选生成 pairwise 偏好对。

    - 原片 vs 变体：全部成对（pair_kind=original_vs_variant）；
    - 变体 vs 变体：仅当 teacher_quality 不同才成对（pair_kind=variant_variant，无平局）；
    - 每对随机交换 a/b 展示顺序（去位置捷径），winner ∈ {"a","b"} 指向 teacher_quality 更高者。
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for p in points:
        grouped.setdefault(str(p["clip_id"]), []).append(p)

    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    idx = 0
    for clip_id in sorted(grouped):
        group = grouped[clip_id]
        originals = [p for p in group if p.get("variant") == "original"]
        variants = sorted(
            [p for p in group if p.get("variant") != "original"],
            key=lambda p: str(p["cand_id"]),
        )
        pairs: list[tuple[dict[str, Any], dict[str, Any], str]] = []
        for o in originals:
            for v in variants:
                pairs.append((o, v, "original_vs_variant"))
        if include_variant_pairs:
            for i in range(len(variants)):
                for j in range(i + 1, len(variants)):
                    va, vb = variants[i], variants[j]
                    if va["labels"]["teacher_quality"] == vb["labels"]["teacher_quality"]:
                        continue
                    pairs.append((va, vb, "variant_variant"))
        for a, b, kind in pairs:
            qa = int(a["labels"]["teacher_quality"])
            qb = int(b["labels"]["teacher_quality"])
            winner_cand = a["cand_id"] if qa > qb else b["cand_id"]
            left, right = (a, b) if rng.random() < 0.5 else (b, a)
            rows.append(
                {
                    "pair_id": f"{clip_id}__p{idx:04d}",
                    "clip_id": clip_id,
                    "prompt": a.get("prompt"),
                    "source_model": a.get("source_model"),
                    "split": a.get("split", "train"),
                    "cand_a": left["cand_id"],
                    "cand_b": right["cand_id"],
                    "variant_a": left.get("variant"),
                    "variant_b": right.get("variant"),
                    "winner": "a" if left["cand_id"] == winner_cand else "b",
                    "winner_cand": winner_cand,
                    "loser_cand": b["cand_id"] if winner_cand == a["cand_id"] else a["cand_id"],
                    "pair_kind": kind,
                    "margin": abs(qa - qb),
                    "teacher": "human_sum_ladder",
                }
            )
            idx += 1
    return rows


def count_by(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        k = str(r.get(key))
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


__all__ = [
    "UNSEEN_GENERATOR_MODELS",
    "HUMAN_USABLE_THRESHOLD",
    "VariantSpec",
    "VARIANT_CATALOG",
    "POOL_SIZE",
    "catalog_map",
    "variant_specs",
    "parent_quality_5",
    "human_usable",
    "ladder_labels",
    "rubric_composite",
    "vlm_quality_5",
    "vlm_labels",
    "load_vlm_annotations",
    "assign_splits",
    "mismatch_prompt_map",
    "build_pair_rows",
    "count_by",
]
