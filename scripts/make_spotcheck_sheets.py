#!/usr/bin/env python3
"""为 P2 人工抽检清单（96 条候选）生成 contact sheet，供逐条复核。

输入：`results/reports/p2_human_spotcheck_sheet.md`（`run_teacher_p2.py` 产出）
输出：`data/processed/spotcheck_sheets/sheet_XXX_YYY.png` + `index.json`

用法：
  python scripts/make_spotcheck_sheets.py --per-sheet 12 --frames 4 --tile-w 200
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.make_contact_sheets import build_sheet  # noqa: E402


def parse_rows(md: Path) -> list[dict]:
    rows = []
    for line in md.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| ") or "`" not in line:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 7 or not cells[0].isdigit():
            continue
        cand_id = cells[1].strip("`")
        clip_id = cells[2].strip("`")
        variant = cells[3]
        source_model = cells[4]
        qual, usable = (cells[5].split("/") + ["", ""])[:2]
        video = cells[6].strip("`")
        rows.append({
            "idx": int(cells[0]),
            "cand_id": cand_id,
            "clip_id": clip_id,
            "variant": variant,
            "source_model": source_model,
            "teacher_quality": qual,
            "teacher_usable": usable,
            "video": video,
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet-md", default="results/reports/p2_human_spotcheck_sheet.md")
    ap.add_argument("--out-dir", default="data/processed/spotcheck_sheets")
    ap.add_argument("--per-sheet", type=int, default=12)
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--tile-w", type=int, default=200)
    args = ap.parse_args()

    rows = parse_rows(ROOT / args.sheet_md)
    print(f"[spot] rows={len(rows)}", flush=True)
    if not rows:
        raise SystemExit("解析不到抽检行")

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    index: list[dict] = []
    for s in range(0, len(rows), args.per_sheet):
        chunk = rows[s : s + args.per_sheet]
        items = []
        for it in chunk:
            items.append({
                "_idx": it["idx"],
                "clip_id": f"{it['clip_id']}__{it['variant']}",
                "video": it["video"],
                "human_score_sum": it["teacher_quality"],
                "source_model": it["source_model"],
            })
        sheet = build_sheet(items, args.frames, args.tile_w)
        name = f"sheet_{chunk[0]['idx']:03d}_{chunk[-1]['idx']:03d}.png"
        sheet.save(out_dir / name)
        for it in chunk:
            index.append({**{k: v for k, v in it.items() if k != "video"}, "sheet": name})
        print(f"[spot] {name} rows={len(chunk)}", flush=True)

    (out_dir / "index.json").write_text(
        json.dumps({"n": len(index), "rows": index}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[spot] done -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
