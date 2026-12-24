#!/usr/bin/env python3
"""为 P4 的「VLM-reward」策略给降质变体补 VLM rubric 分（GPU）。

P4 已有 reward（P3 GBDT）与 reward_pixel（弱 reward）两种选择器，缺「直接用 VLM 打分当 reward」。
本脚本对指定 split 的候选逐个跑 Qwen3-VL rubric（只跑 rubric，不跑 VideoScore，约为 P1 全程的一半耗时），
产出 `results/reports/p4_variant_vlm.json`，供 `scripts/analyze_vlm_reward.py` 对比策略。

用法（GPU）：
  HF_HUB_OFFLINE=1 VIDEOQC_VLM_MODEL=/model/ModelScope/Qwen/Qwen3-VL-4B-Instruct \
    ~/videoscore_env/bin/python scripts/score_variants_vlm.py \
      --splits test,test_unseen --n-samples 1 --max-frames 8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REPORTS = ROOT / "results" / "reports"


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if "_note" in obj and "cand_id" not in obj:
            continue
        rows.append(obj)
    return rows


def composite(scores: dict) -> float | None:
    """与 build_dataset.rubric_composite 同口径，便于和 teacher_quality 对齐。"""
    from videoqc.data.build_dataset import rubric_composite

    return rubric_composite(scores)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default="data/processed/points.jsonl")
    ap.add_argument("--splits", default="test,test_unseen")
    ap.add_argument("--variants", default="", help="逗号分隔变体名；默认全部（含 original）")
    ap.add_argument("--max-clips", type=int, default=0, help="每个 split 最多取多少个 clip（0=全部）")
    ap.add_argument("--shard", type=int, default=0, help="当前分片编号（0-based），配合 --n-shards 并行加速")
    ap.add_argument("--n-shards", type=int, default=1, help="总分片数；按 clip_id 取模分配，保证同 clip 的候选同片")
    ap.add_argument("--n-samples", type=int, default=1, help="采样次数（1 最快，3 最稳）")
    ap.add_argument("--max-frames", type=int, default=8)
    ap.add_argument("--out", default="results/reports/p4_variant_vlm.json")
    args = ap.parse_args()

    from videoqc.io import load_frames
    from videoqc.judge.vlm_judge import score_frames

    points = load_jsonl(ROOT / args.points)
    splits = {s.strip() for s in args.splits.split(",") if s.strip()}
    want_variants = {v.strip() for v in args.variants.split(",") if v.strip()}

    by_split: dict[str, dict[str, list[dict]]] = {}
    for p in points:
        if p.get("split") not in splits:
            continue
        if want_variants and p["variant"] not in want_variants:
            continue
        by_split.setdefault(p["split"], {}).setdefault(p["clip_id"], []).append(p)

    tasks: list[dict] = []
    for split, clips in by_split.items():
        ids = sorted(clips)
        if args.max_clips:
            ids = ids[: args.max_clips]
        for cid in ids:
            tasks.extend(sorted(clips[cid], key=lambda x: x["variant"]))

    # 分片：按 clip_id 排序后取模，保证同一 clip 的全部候选落在同一片
    if args.n_shards > 1:
        clip_ids = sorted({t["clip_id"] for t in tasks})
        keep = {c for i, c in enumerate(clip_ids) if i % args.n_shards == args.shard}
        tasks = [t for t in tasks if t["clip_id"] in keep]
        print(f"[variants-vlm] shard {args.shard}/{args.n_shards} clips={len(keep)}", flush=True)
    print(f"[variants-vlm] clips={sum(len(v) for v in by_split.values())} tasks={len(tasks)}", flush=True)

    out_path = ROOT / args.out
    done: dict[str, dict] = {}
    if out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        done = prev.get("scores") or {}
        print(f"[variants-vlm] 已有 {len(done)} 条，续跑", flush=True)

    t0 = time.time()
    for i, p in enumerate(tasks, 1):
        cid = p["cand_id"]
        if cid in done:
            continue
        try:
            frames = load_frames(ROOT / p["video"], num_frames=16, max_side=360)
            res = score_frames(frames, p["prompt"], n_samples=args.n_samples,
                               max_frames=args.max_frames, evidence_first=True)
            sc = res.get("scores") or {}
            done[cid] = {
                "clip_id": p["clip_id"], "variant": p["variant"], "split": p["split"],
                "scores": sc,
                "composite": composite(sc),
                "failure_labels": res.get("failure_labels") or [],
                "teacher_quality": p["labels"].get("teacher_quality"),
                "teacher_usable": p["labels"].get("teacher_usable"),
                "penalty": p.get("penalty"),
            }
        except Exception as exc:  # noqa: BLE001
            done[cid] = {"clip_id": p["clip_id"], "variant": p["variant"], "split": p["split"],
                         "error": f"{type(exc).__name__}: {exc}"}
        if i % 20 == 0 or i == len(tasks):
            elapsed = time.time() - t0
            print(f"[variants-vlm] {i}/{len(tasks)} {elapsed:.0f}s "
                  f"({elapsed / max(1, i):.1f}s/条)", flush=True)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps({
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "config": {"splits": sorted(splits), "n_samples": args.n_samples,
                           "max_frames": args.max_frames, "max_clips": args.max_clips},
                "n": len(done), "scores": done,
            }, ensure_ascii=False), encoding="utf-8")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {"splits": sorted(splits), "n_samples": args.n_samples,
                   "max_frames": args.max_frames, "max_clips": args.max_clips},
        "n": len(done), "scores": done,
    }, ensure_ascii=False), encoding="utf-8")
    print(f"[variants-vlm] done n={len(done)} -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
