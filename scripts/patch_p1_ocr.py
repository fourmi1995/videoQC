#!/usr/bin/env python3
"""给已有的 P1 全量结果补 T5.1 OCR CER（不重跑 VLM/VideoScore/像素指标）。

只对 prompt 能抽出「期望渲染文字」的样本跑 OCR（其余标 not_applicable），
原地更新 `p1_scores_all246.json` 里每条的 `report.dimensions.T5.1_ocr_cer`，
并刷新 `ocr_analysis` 段；不触碰其它维度。

用法：
  python scripts/patch_p1_ocr.py --dry-run
  python scripts/patch_p1_ocr.py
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

FLAG_ABOVE = 0.05
NORM = (0.0, 0.2)


def _norm(cer: float) -> float:
    lo, hi = NORM
    v = (float(cer) - lo) / (hi - lo)
    return round(max(0.0, min(1.0, 1.0 - v)), 5)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="results/reports/p1_scores_all246.json")
    ap.add_argument("--manifest", default="data/processed/clips_all.jsonl")
    ap.add_argument("--num-frames", type=int, default=8)
    ap.add_argument("--max-side", type=int, default=720)
    ap.add_argument("--lang", default="eng")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    from videoqc.io import load_frames
    from videoqc.metrics.text import extract_expected_text, ocr_cer

    scores_path = ROOT / args.scores
    payload = json.loads(scores_path.read_text(encoding="utf-8"))
    clips = payload["clips"]
    print(f"[ocr] {len(clips)} 条，开始扫描 prompt 中的期望文字", flush=True)

    n_app = n_missing = n_err = 0
    t0 = time.time()
    for i, row in enumerate(clips, 1):
        clip = row["clip"]
        dims = row["report"]["dimensions"]
        expected = extract_expected_text(clip.get("prompt"))
        if expected is None:
            dims["T5.1_ocr_cer"] = {
                "name": "T5.1_ocr_cer",
                "raw": None,
                "normalized": None,
                "flag": "not_applicable",
                "direction": "lower_is_better",
                "details": {
                    "reason": "prompt 中未给出要渲染的文字",
                    "applicable_when": "prompt_contains_text",
                },
            }
            continue
        n_app += 1
        video = ROOT / clip["video"]
        try:
            frames = load_frames(video, num_frames=args.num_frames, max_side=args.max_side)
            res = ocr_cer(frames, expected, lang=args.lang)
            cer = float(res["cer"])
            flag = "text_error" if cer > FLAG_ABOVE else None
            dims["T5.1_ocr_cer"] = {
                "name": "T5.1_ocr_cer",
                "raw": round(cer, 5),
                "normalized": _norm(cer),
                "flag": flag,
                "direction": "lower_is_better",
                "details": res,
            }
            if res.get("text_missing"):
                n_missing += 1
            if flag == "text_error":
                n_err += 1
            print(
                f"[{i}/{len(clips)}] {clip['clip_id']} cer={cer:.4f} "
                f"missing={res.get('text_missing')} pred={res.get('pred_text','')[:50]!r}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            dims["T5.1_ocr_cer"] = {
                "name": "T5.1_ocr_cer",
                "raw": None,
                "normalized": None,
                "flag": "unavailable",
                "direction": "lower_is_better",
                "details": {"reason": f"OCR 失败: {type(exc).__name__}: {exc}"},
            }
            print(f"[{i}/{len(clips)}] {clip['clip_id']} OCR 失败: {exc}", flush=True)

    rows = []
    for row in clips:
        t51 = row["report"]["dimensions"].get("T5.1_ocr_cer") or {}
        d = t51.get("details") or {}
        if d.get("expected_text"):
            rows.append(
                {
                    "clip_id": row["clip"]["clip_id"],
                    "expected_text": d["expected_text"],
                    "cer": t51.get("raw"),
                    "wer": d.get("wer"),
                    "text_missing": d.get("text_missing"),
                    "flag": t51.get("flag"),
                    "detected_frames": len(d.get("detected_frames") or []),
                    "pred_text": (d.get("pred_text") or "")[:120],
                }
            )
    payload["ocr_analysis"] = (
        {
            "n_applicable": len(rows),
            "n_text_missing": sum(1 for x in rows if x["text_missing"]),
            "n_text_error": sum(1 for x in rows if x["flag"] == "text_error"),
            "mean_cer": round(sum(x["cer"] for x in rows if x["cer"] is not None) / len(rows), 4) if rows else None,
            "rows": rows,
            "note": "T5.1 只在 prompt 能抽出期望文字时适用（引号文案 / letters: xxx）；"
            "cer=1.0 且 text_missing=true 表示画面中未检出任何文字（模型未渲染出要求的文字）。",
        }
        if rows
        else {}
    )

    print(
        f"[ocr] 适用 {n_app} 条（text_missing {n_missing}、text_error {n_err}），耗时 {time.time() - t0:.0f}s"
        + ("  [dry-run]" if args.dry_run else ""),
        flush=True,
    )
    if not args.dry_run:
        scores_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        print(f"[ocr] 已写回 {scores_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
