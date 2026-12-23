#!/usr/bin/env python3
"""按 make_contact_sheets.py 的同一交错顺序，输出 idx → clip 映射（便于标注时查 prompt）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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


def ordered(rows: list[dict]) -> list[dict]:
    rows = sorted(rows, key=lambda r: (r.get("human_score_sum", 0), r["clip_id"]))
    out: list[dict] = []
    lo, hi = 0, len(rows) - 1
    while lo <= hi:
        out.append(rows[lo])
        lo += 1
        if lo <= hi:
            out.append(rows[hi])
            hi -= 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/clips_all.jsonl")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--width", type=int, default=72)
    args = ap.parse_args()
    rows = ordered(load_jsonl(ROOT / args.manifest))
    end = args.end or len(rows)
    for i in range(args.start, min(end, len(rows))):
        r = rows[i]
        print(f"{i:3d} {r['clip_id']} hs={r.get('human_score_sum')} {r.get('source_model')} | {(r.get('prompt') or '')[:args.width]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
