#!/usr/bin/env python3
"""只生成 P2 降质变体视频（不跑 P1 打分），供 Track B QLoRA 训练使用。

与 `build_p2_dataset.py` 的区别：本脚本只写 `data/processed/p2_candidates/{clip_id}/{variant}.mp4`，
不做 CLIP/像素域打分，因此纯 CPU + ffmpeg 即可、速度快得多。

用法：
  python scripts/make_p2_variants.py --clips data/processed/clips_all.jsonl --workers 8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from videoqc.data.build_dataset import catalog_map  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
CAND_DIR = PROCESSED / "p2_candidates"


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if "_note" in obj and "clip_id" not in obj:
            continue
        rows.append(obj)
    return rows


def _one(task: dict) -> str:
    from videoqc.data.degrade import apply_degradation, write_mp4
    from videoqc.io import load_frames

    clip, variant = task["clip"], task["variant"]
    if variant == "original":
        return "skip:original"
    out_path = CAND_DIR / clip["clip_id"] / f"{variant}.mp4"
    if out_path.exists() and out_path.stat().st_size > 0:
        return "exists"
    spec = catalog_map()[variant]
    if spec.kind == "wrong_prompt":
        return "skip:wrong_prompt"
    frames = load_frames(ROOT / clip["video"], num_frames=task["num_frames"], max_side=task["max_side"])
    out = apply_degradation(frames, spec.kind, **spec.kwargs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_mp4(out, out_path, fps=int(round(task["fps"])) or 8)
    return "ok"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="data/processed/clips_all.jsonl")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--num-frames", type=int, default=16)
    ap.add_argument("--max-side", type=int, default=480)
    ap.add_argument("--variants", default="", help="逗号分隔变体子集（默认全部）")
    args = ap.parse_args()

    from videoqc.io import probe_video

    clips = load_jsonl(ROOT / args.clips)
    variants = [s.variant for s in catalog_map().values()]
    if args.variants:
        want = {v.strip() for v in args.variants.split(",") if v.strip()}
        variants = [v for v in variants if v in want]
    print(f"[variants] clips={len(clips)} variants={len(variants)}", flush=True)

    tasks = []
    for clip in clips:
        info = probe_video(ROOT / clip["video"])
        for variant in variants:
            tasks.append({
                "clip": clip, "variant": variant,
                "fps": info.get("fps") or 8.0,
                "num_frames": args.num_frames, "max_side": args.max_side,
            })
    print(f"[variants] tasks={len(tasks)} workers={args.workers}", flush=True)

    t0 = time.time()
    counts: dict[str, int] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_one, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                r = fut.result()
            except Exception as exc:  # noqa: BLE001
                r = f"err:{type(exc).__name__}"
            counts[r] = counts.get(r, 0) + 1
            if i % 300 == 0 or i == len(tasks):
                print(f"[variants] {i}/{len(tasks)} {time.time() - t0:.0f}s {counts}", flush=True)
    print(f"[variants] done {counts} elapsed={time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
