#!/usr/bin/env python3
"""补齐 P1 全量结果中 6 条缺口（VLM / VideoScore）。

背景：`results/reports/p1_scores_all246.json` 里 246 条原片中
  - 2 条（vf_test_7002366 / vf_test_7003885，hotshot）源数据 prompt 为空 → T3.2 被跳过；
  - 4 条（vf_test_s0002xx，sora）VideoScore 阶段 CUDA OOM。

本脚本只对这几条重跑缺失的那一项，结果合并回 `p1_scores_all246.json`（原地更新，保留其余字段），
并同步刷新 `data/processed/p2_cache/*__original.json` 里的 report，使 points 重建能直接用上。

用法（远程 GPU）：
  ~/videoscore_env/bin/python scripts/patch_p1_gaps.py --only vlm
  ~/videoscore_env/bin/python scripts/patch_p1_gaps.py --only videoscore
  ~/videoscore_env/bin/python scripts/patch_p1_gaps.py --only all
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCORES = ROOT / "results" / "reports" / "p1_scores_all246.json"
CACHE = ROOT / "data" / "processed" / "p2_cache"


def _need_vlm(report: dict) -> bool:
    return (report.get("dimensions") or {}).get("T3.2_vlm_rubric", {}).get("raw") is None


def _need_vs(report: dict) -> bool:
    return (report.get("meta") or {}).get("videoscore_mean") is None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("vlm", "videoscore", "all"), default="all")
    ap.add_argument("--scores", default=str(SCORES.relative_to(ROOT)))
    ap.add_argument("--cache-dir", default=str(CACHE.relative_to(ROOT)))
    args = ap.parse_args()

    scores_path = ROOT / args.scores
    data = json.loads(scores_path.read_text(encoding="utf-8"))
    clips = data["clips"]
    print(f"[patch] clips={len(clips)}", flush=True)

    do_vlm = args.only in ("vlm", "all")
    do_vs = args.only in ("videoscore", "all")

    if do_vlm:
        todo = [c for c in clips if _need_vlm(c["report"])]
        print(f"[patch] VLM 待补 {len(todo)} 条: {[c['clip']['clip_id'] for c in todo]}", flush=True)
        if todo:
            from videoqc.io import load_frames
            from videoqc.judge.vlm_judge import score_frames

            for c in todo:
                cid = c["clip"]["clip_id"]
                video = ROOT / c["clip"]["video"]
                t0 = time.time()
                frames = load_frames(video, num_frames=16, max_side=480)
                res = score_frames(frames, c["clip"].get("prompt") or "",
                                   n_samples=3, max_frames=12, evidence_first=True)
                raw = (res.get("scores") or {}).get("prompt_alignment")
                if raw is None:
                    raw = res.get("mean_score")
                spec = {"direction": "higher_is_better", "norm": [1, 5]}
                c["report"]["dimensions"]["T3.2_vlm_rubric"] = {
                    "name": "T3.2_vlm_rubric",
                    "raw": None if raw is None else round(float(raw), 5),
                    "normalized": None if raw is None else round((float(raw) - 1) / 4, 4),
                    "flag": None,
                    "direction": "higher_is_better",
                    "details": res,
                }
                print(f"[patch] {cid} vlm raw={raw} labels={res.get('failure_labels')} "
                      f"{time.time() - t0:.1f}s", flush=True)

    if do_vs:
        todo = [c for c in clips if _need_vs(c["report"])]
        print(f"[patch] VideoScore 待补 {len(todo)} 条: {[c['clip']['clip_id'] for c in todo]}", flush=True)
        if todo:
            from videoqc.judge.videoscore import score_videoscore

            for c in todo:
                cid = c["clip"]["clip_id"]
                video = ROOT / c["clip"]["video"]
                t0 = time.time()
                try:
                    info = score_videoscore(str(video), c["clip"].get("prompt") or "", max_frames=32)
                except Exception as exc:  # noqa: BLE001
                    print(f"[patch] {cid} VS 仍失败: {type(exc).__name__}: {exc}", flush=True)
                    continue
                meta = c["report"].setdefault("meta", {})
                meta["videoscore"] = info
                meta["videoscore_mean"] = info.get("mean")
                print(f"[patch] {cid} vs mean={info.get('mean')} {time.time() - t0:.1f}s", flush=True)

    scores_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"[patch] 写回 {scores_path}", flush=True)

    # 同步刷新 p2_cache 的原片 report
    cache_dir = ROOT / args.cache_dir
    by_id = {c["clip"]["clip_id"]: c["report"] for c in clips}
    n = 0
    if cache_dir.exists():
        for p in cache_dir.glob("*__original.json"):
            cid = p.name.replace("__original.json", "")
            if cid not in by_id:
                continue
            row = json.loads(p.read_text(encoding="utf-8"))
            row["report"] = by_id[cid]
            p.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
            n += 1
    print(f"[patch] 刷新 cache 原片 report {n} 条", flush=True)

    vlm_ok = sum(1 for c in clips if not _need_vlm(c["report"]))
    vs_ok = sum(1 for c in clips if not _need_vs(c["report"]))
    print(f"[patch] 覆盖：VLM {vlm_ok}/{len(clips)}  VideoScore {vs_ok}/{len(clips)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
