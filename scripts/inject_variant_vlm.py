#!/usr/bin/env python3
"""把变体侧 Qwen3-VL rubric 分数注入 P2 缓存，使 reward 特征在变体上也有 vlm 组。

背景：`build_p2_dataset.py` 在 CPU 上只跑像素/CLIP 指标，变体的 `T3.2_vlm_rubric` 恒为
`unavailable`；`scripts/score_variants_vlm.py` 在 GPU 上为全部 3936 个候选补了 rubric 分
（`p4_variant_vlm_full.json`）。本脚本把这份分数写回 `data/processed/p2_cache/<cand_id>.json`，
之后重跑 `build_p2_dataset.py` 即可让 `points.jsonl` 带上变体侧 vlm 特征
（消除「有 vlm 特征 = 是原片」的捷径）。

只改缓存、不改 points.jsonl：points 由 build_p2_dataset 统一生成，保持单一数据源。

用法：
  python scripts/inject_variant_vlm.py --dry-run
  python scripts/inject_variant_vlm.py
  python scripts/build_p2_dataset.py --workers 1 --refresh-originals
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "processed" / "p2_cache"

# 与 configs/metrics.yaml 的 T3.2_vlm_rubric 一致
FLAG_BELOW = 2.5


def _dim(raw: float, details: dict) -> dict:
    return {
        "name": "T3.2_vlm_rubric",
        "raw": round(float(raw), 5),
        "normalized": round(max(0.0, min(1.0, (float(raw) - 1.0) / 4.0)), 5),
        "flag": "semantic_mismatch" if float(raw) < FLAG_BELOW else None,
        "direction": "higher_is_better",
        "details": details,
    }


def build_dim(rec: dict) -> dict | None:
    """把一条候选分转成 pipeline 同构的 T3.2 维度；无有效分数返回 None。"""
    scores = {k: v for k, v in (rec.get("scores") or {}).items() if isinstance(v, (int, float))}
    if not scores:
        return None
    has_prompt = "prompt_alignment" in scores
    raw = scores.get("prompt_alignment")
    if raw is None:
        pos = [scores.get(k) for k in ("subject_consistency", "temporal_quality") if scores.get(k) is not None]
        raw = sum(pos) / len(pos) if pos else None
    if raw is None:
        return None
    details = {
        "model": "Qwen3-VL-4B-Instruct",
        "scores": scores,
        "composite": rec.get("composite"),
        "has_prompt": has_prompt,
        "failure_labels": rec.get("failure_labels") or [],
        "source": "variant_vlm_gpu",
    }
    return _dim(raw, details)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="results/reports/p4_variant_vlm_full.json")
    ap.add_argument("--cache-dir", default=str(CACHE_DIR))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    scores_path = ROOT / args.scores
    if not scores_path.exists():
        raise SystemExit(f"缺少 {scores_path}（先跑 score_variants_vlm.py 并合并分片）")
    payload = json.loads(scores_path.read_text(encoding="utf-8"))
    scores: dict[str, dict] = payload.get("scores") or {}
    print(f"[inject] 候选分 {len(scores)} 条（n_error={payload.get('n_error')}）")

    cache_dir = Path(args.cache_dir)
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir
    files = sorted(cache_dir.glob("*.json"))
    print(f"[inject] 缓存 {len(files)} 个 -> {cache_dir}")

    n_hit = n_skip_orig = n_missing = n_bad = 0
    for path in files:
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("variant") == "original":
            n_skip_orig += 1
            continue
        rec = scores.get(row["cand_id"])
        if rec is None:
            n_missing += 1
            continue
        if rec.get("error"):
            n_bad += 1
            continue
        dim = build_dim(rec)
        if dim is None:
            n_bad += 1
            continue
        row.setdefault("report", {}).setdefault("dimensions", {})["T3.2_vlm_rubric"] = dim
        n_hit += 1
        if not args.dry_run:
            path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")

    print(
        f"[inject] 注入 {n_hit} 条（原片跳过 {n_skip_orig}、无分数 {n_missing}、分数异常 {n_bad}）"
        + ("  [dry-run]" if args.dry_run else "")
    )
    if not args.dry_run:
        print("[inject] 下一步：python scripts/build_p2_dataset.py --workers 1 --refresh-originals")
    return 0


if __name__ == "__main__":
    sys.exit(main())
