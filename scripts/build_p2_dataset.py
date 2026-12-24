#!/usr/bin/env python3
"""P2 偏好数据构建：对 60 条原片生成 15 种降质变体（候选家族大小 16），批量打 P1 分。

产出（均在 data/processed/，gitignore，除白名单外不入库）：
  - data/processed/p2_candidates/{clip_id}/{variant}.mp4   变体视频（wrong_prompt 复用原片）
  - data/processed/p2_cache/{cand_id}.json                 单候选 P1 报告缓存（支持 --resume）
  - data/processed/points.jsonl                            pointwise（960 条：60×16）
  - data/processed/prefs.jsonl                             pairwise（同一 clip 内 原片 vs 变体 + 变体 vs 变体）
  - data/processed/splits.json                             按 prompt 划分 + 未见生成器留出
  - results/reports/p2_build_summary.json                  构建统计

用法（需要 CLIP：torch + transformers + 本地 CLIP 缓存）：
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
    /opt/anaconda3/envs/py311/bin/python scripts/build_p2_dataset.py --workers 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from videoqc.data.build_dataset import (  # noqa: E402
    POOL_SIZE,
    UNSEEN_GENERATOR_MODELS,
    assign_splits,
    build_pair_rows,
    catalog_map,
    count_by,
    ladder_labels,
    load_vlm_annotations,
    mismatch_prompt_map,
    parent_quality_5,
    rubric_composite,
    vlm_labels,
)

PROCESSED = ROOT / "data" / "processed"
CAND_DIR = PROCESSED / "p2_candidates"
CACHE_DIR = PROCESSED / "p2_cache"
SUMMARY_JSON = ROOT / "results" / "reports" / "p2_build_summary.json"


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


def _cand_id(clip_id: str, variant: str) -> str:
    return f"{clip_id}__{variant}"


def _load_original_report(clip_id: str) -> dict | None:
    """从 P1 GPU 全量结果取原片完整报告（含 VLM + VideoScore）。

    优先 `p1_scores_all246.json`（246 条扩样后的全量），回退旧的 `p1_scores_full_all60.json`。
    """
    for name in ("p1_scores_all246.json", "p1_scores_full_all60.json"):
        path = ROOT / "results" / "reports" / name
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data.get("clips", []):
            if item.get("clip", {}).get("clip_id") == clip_id:
                report = item["report"]
                report.setdefault("meta", {})["source"] = f"{name} (GPU)"
                return report
    return None


def _make_variant_video(clip: dict, variant: str, out_path: Path, fps: float, num_frames: int, max_side: int) -> bool:
    """生成变体 mp4；已存在则跳过。返回是否新写入。"""
    from videoqc.data.degrade import apply_degradation, write_mp4
    from videoqc.io import load_frames

    if out_path.exists() and out_path.stat().st_size > 0:
        return False
    spec = catalog_map()[variant]
    orig_path = ROOT / clip["video"]
    frames = load_frames(orig_path, num_frames=num_frames, max_side=max_side)
    if spec.kind == "wrong_prompt":
        return False  # 复用原片，不写文件
    out = apply_degradation(frames, spec.kind, **spec.kwargs)
    write_mp4(out, out_path, fps=int(round(fps)) or 8)
    return True


def _apply_labels(row: dict, clip: dict, ann: dict | None) -> dict:
    """统一刷新标签（缓存命中时也要刷新，保证 VLM 标注更新后生效）。"""
    penalty = int(row.get("penalty") or 0)
    labels = vlm_labels(ann, penalty, human_score_sum=clip.get("human_score_sum"))
    row["labels"] = labels
    row["parent_quality"] = labels.get("parent_quality")
    row["vlm_annotation"] = ann
    row["human_score_sum"] = clip.get("human_score_sum")
    return row


def _score_one(task: dict) -> dict:
    """worker：生成变体视频（如需要）并跑 P1 打分，写缓存。"""
    clip = task["clip"]
    variant = task["variant"]
    prompt = task["prompt"]
    clip_id = clip["clip_id"]
    cand_id = _cand_id(clip_id, variant)
    cache_path = CACHE_DIR / f"{cand_id}.json"
    if cache_path.exists():
        row = json.loads(cache_path.read_text(encoding="utf-8"))
        # 原片：若新 P1 结果已就绪（如扩样后 246 条 T3.2/VideoScore），刷新 report
        if variant == "original" and task.get("refresh_originals"):
            fresh = _load_original_report(clip_id)
            if fresh is not None:
                row["report"] = fresh
        row = _apply_labels(row, clip, task.get("annotation"))
        cache_path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
        return row

    from videoqc.pipeline import score_video

    t0 = time.time()
    if variant == "original":
        video_rel = clip["video"]
        report = _load_original_report(clip_id)
        if report is None:
            report = score_video(ROOT / video_rel, prompt=prompt).to_dict()
    else:
        out_path = CAND_DIR / clip_id / f"{variant}.mp4"
        _make_variant_video(
            clip, variant, out_path,
            fps=task["fps"], num_frames=task["num_frames"], max_side=task["max_side"],
        )
        if variant == "wrong_prompt":
            video_rel = clip["video"]
        else:
            video_rel = str(out_path.relative_to(ROOT))
        report = score_video(ROOT / video_rel, prompt=prompt).to_dict()
        report.setdefault("meta", {})["source"] = "local_p1_cpu_clip"

    spec = catalog_map().get(variant)
    degrade_kind = "original" if spec is None else spec.kind
    penalty = 0 if spec is None else spec.penalty
    ann = task.get("annotation")
    labels = vlm_labels(ann, penalty, human_score_sum=clip.get("human_score_sum"))
    row = {
        "cand_id": cand_id,
        "clip_id": clip_id,
        "variant": variant,
        "degrade_kind": degrade_kind,
        "penalty": penalty,
        "video": video_rel,
        "prompt": prompt,
        "source_model": clip.get("source_model"),
        "human_score_sum": clip.get("human_score_sum"),
        "human_scores": clip.get("human_scores"),
        "parent_quality": labels.get("parent_quality"),
        "labels": labels,
        "vlm_annotation": ann,
        "report": report,
        "elapsed_s": round(time.time() - t0, 2),
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="data/processed/clips_all.jsonl",
                    help="原片 manifest；默认 clips_all.jsonl（246 条），旧 60 条子集用 clips.jsonl")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-clips", type=int, default=0, help="只跑前 N 条原片（调试用）")
    ap.add_argument("--variants", default="", help="逗号分隔变体子集（默认全部 15 种）")
    ap.add_argument("--num-frames", type=int, default=16)
    ap.add_argument("--max-side", type=int, default=480)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--annotations", default="data/processed/vlm_annotations.jsonl",
                    help="VLM 标注文件；存在则作为 teacher 主标签，缺失 clip 回退人工总分阶梯")
    ap.add_argument("--refresh-originals", action="store_true",
                    help="对原片强制用最新 P1 GPU 结果刷新 report（扩样后补 T3.2/VideoScore）")
    args = ap.parse_args()

    from videoqc.io import probe_video

    clips = load_jsonl(ROOT / args.clips)
    if args.limit_clips > 0:
        clips = clips[: args.limit_clips]
    annotations = load_vlm_annotations(ROOT / args.annotations)
    covered = sum(1 for c in clips if c["clip_id"] in annotations)
    print(f"[p2] clips={len(clips)}  vlm_annotated={covered}  (fallback ladder for {len(clips) - covered})")

    splits = assign_splits(clips, seed=args.seed)
    mismatch = mismatch_prompt_map(clips, splits)

    variants = ["original"] + [s.variant for s in catalog_map().values()]
    if args.variants:
        want = {v.strip() for v in args.variants.split(",") if v.strip()}
        variants = [v for v in variants if v in want or v == "original"]

    tasks: list[dict] = []
    for clip in clips:
        info = probe_video(ROOT / clip["video"])
        cid = clip["clip_id"]
        ann = annotations.get(cid)
        for variant in variants:
            prompt = clip.get("prompt")
            if variant == "wrong_prompt":
                prompt = (mismatch.get(cid) or {}).get("prompt", prompt)
            tasks.append(
                {
                    "clip": clip,
                    "variant": variant,
                    "prompt": prompt,
                    "annotation": ann,
                    "fps": info.get("fps") or 8.0,
                    "num_frames": args.num_frames,
                    "max_side": args.max_side,
                    "refresh_originals": args.refresh_originals,
                }
            )
    print(f"[p2] tasks={len(tasks)} variants={len(variants)} workers={args.workers}")

    t0 = time.time()
    rows: list[dict] = []
    if args.workers <= 1:
        for i, task in enumerate(tasks, 1):
            rows.append(_score_one(task))
            if i % 20 == 0 or i == len(tasks):
                print(f"[p2] {i}/{len(tasks)}  elapsed={time.time() - t0:.0f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_score_one, t): t for t in tasks}
            done = 0
            for fut in as_completed(futs):
                rows.append(fut.result())
                done += 1
                if done % 40 == 0 or done == len(tasks):
                    print(f"[p2] {done}/{len(tasks)}  elapsed={time.time() - t0:.0f}s", flush=True)

    rows.sort(key=lambda r: (r["clip_id"], r["variant"] != "original", r["variant"]))

    # ---- 组装 pointwise ----
    points: list[dict] = []
    for r in rows:
        rep = r["report"]
        dims = rep.get("dimensions", {})
        vs = rep.get("meta", {}).get("videoscore_mean")
        point = {
            "cand_id": r["cand_id"],
            "clip_id": r["clip_id"],
            "variant": r["variant"],
            "degrade_kind": r["degrade_kind"],
            "penalty": r["penalty"],
            "video": r["video"],
            "prompt": r["prompt"],
            "source_model": r["source_model"],
            "split": splits.get(r["clip_id"], "train"),
            "human_score_sum": r["human_score_sum"],
            "human_usable": int((r["human_score_sum"] or 0) > 10),
            "parent_quality": r["parent_quality"],
            "labels": r["labels"],
            "vlm_annotation": r.get("vlm_annotation"),
            "p1_decision": rep.get("decision"),
            "p1_heuristic_score": rep.get("score"),
            "p1_dims": {
                k: {
                    "raw": v.get("raw"),
                    "normalized": v.get("normalized"),
                    "flag": v.get("flag"),
                }
                for k, v in dims.items()
            },
            "vlm": (dims.get("T3.2_vlm_rubric") or {}).get("raw"),
            "videoscore_mean": vs,
            "report": rep,
        }
        points.append(point)

    prefs = build_pair_rows(points, seed=args.seed)

    # 写盘（JSONL，第一条为 _note）
    notes = {
        "points": {
            "_note": "VideoQC P2 pointwise 候选（原片+降质变体）；teacher 标签优先来自 VLM 标注（vlm_agent，agent 直接审阅抽帧），缺失时回退 human_sum_ladder 弱标签；report 为 P1 报告；split 按 prompt 划分，source_model∈UNSEEN 进 test_unseen",
            "_meta": {"n": len(points), "pool_size": POOL_SIZE, "seed": args.seed, "unseen_models": list(UNSEEN_GENERATOR_MODELS)},
        },
        "prefs": {
            "_note": "VideoQC P2 pairwise 偏好对（同 clip 内原片 vs 变体、变体 vs 变体；teacher_quality 更高者为 winner；a/b 位置随机）；teacher 优先 VLM 标注（vlm_agent），缺失时回退 human_sum_ladder",
            "_meta": {"n": len(prefs), "seed": args.seed},
        },
    }
    with (PROCESSED / "points.jsonl").open("w", encoding="utf-8") as f:
        f.write(json.dumps(notes["points"], ensure_ascii=False) + "\n")
        for p in points:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with (PROCESSED / "prefs.jsonl").open("w", encoding="utf-8") as f:
        f.write(json.dumps(notes["prefs"], ensure_ascii=False) + "\n")
        for p in prefs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    (PROCESSED / "splits.json").write_text(
        json.dumps(
            {
                "by": "prompt (1 clip = 1 prompt; variants share clip prompt)",
                "seed": args.seed,
                "unseen_generator_models": list(UNSEEN_GENERATOR_MODELS),
                "splits": splits,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_clips": len(clips),
        "pool_size": POOL_SIZE,
        "n_points": len(points),
        "n_prefs": len(prefs),
        "variants": variants,
        "elapsed_s": round(time.time() - t0, 1),
        "points_by_split": count_by(points, "split"),
        "prefs_by_split": count_by(prefs, "split"),
        "prefs_by_kind": count_by(prefs, "pair_kind"),
        "points_by_variant": count_by(points, "variant"),
        "label_dist": {
            "teacher_usable": count_by([{"k": str(p["labels"]["teacher_usable"])} for p in points], "k"),
            "teacher_quality": count_by([{"k": str(p["labels"]["teacher_quality"])} for p in points], "k"),
            "source": count_by([{"k": str(p["labels"]["teacher_source"])} for p in points], "k"),
        },
        "vlm_verdict_dist": count_by(
            [{"k": str((p.get("vlm_annotation") or {}).get("verdict"))} for p in points if p["variant"] == "original"],
            "k",
        ),
        "originals_with_vlm": sum(1 for p in points if p["variant"] == "original" and p["vlm"] is not None),
        "originals_with_videoscore": sum(
            1 for p in points if p["variant"] == "original" and p["videoscore_mean"] is not None
        ),
        "variants_with_vlm": sum(1 for p in points if p["variant"] != "original" and p["vlm"] is not None),
        "points_with_vlm": sum(1 for p in points if p["vlm"] is not None),
        "points_with_videoscore": sum(1 for p in points if p["videoscore_mean"] is not None),
        "vlm_annotations_used": covered,
        "splits": splits,
    }
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "splits"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
