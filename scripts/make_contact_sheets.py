#!/usr/bin/env python3
"""生成 contact sheet（多视频抽帧拼图），供 VLM/人工标注员逐张审阅。

每个视频取 4 帧均匀抽样、横向排一行；一张 sheet 放 `--per-sheet` 个视频（默认 6）。
左上角标注序号 + clip_id 短码 + 人工总分（便于对照，但标注时不应依赖它）。

用法：
  python scripts/make_contact_sheets.py --manifest data/processed/clips_all.jsonl \
    --out-dir data/processed/sheets --per-sheet 6 --frames 4 --tile-w 240
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from videoqc.io import load_frames  # noqa: E402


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


def pick_even(n: int, k: int) -> list[int]:
    if k <= 1:
        return [0]
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})


def build_sheet(items: list[dict], frames_per: int, tile_w: int) -> Image.Image:
    rows_imgs: list[list[Image.Image]] = []
    for it in items:
        frames = load_frames(ROOT / it["video"], num_frames=32, max_side=480)
        idx = pick_even(len(frames), frames_per)
        tiles = []
        for i in idx:
            im = Image.fromarray(frames[i])
            w, h = im.size
            th = max(1, int(round(tile_w * h / w)))
            tiles.append(im.resize((tile_w, th), Image.BILINEAR))
        rows_imgs.append(tiles)

    pad = 6
    label_h = 16
    tile_h = max(t.size[1] for row in rows_imgs for t in row)
    width = pad + frames_per * (tile_w + pad)
    height = pad + len(rows_imgs) * (tile_h + label_h + pad)
    sheet = Image.new("RGB", (width, height), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    y = pad
    for it, tiles in zip(items, rows_imgs):
        label = f"#{it['_idx']}  {it['clip_id'].replace('vf_test_','')}  hs={it.get('human_score_sum')}  {it.get('source_model')}"
        draw.text((pad, y), label, fill=(255, 220, 120))
        y += label_h
        x = pad
        for t in tiles:
            sheet.paste(t, (x, y))
            x += tile_w + pad
        y += tile_h + pad
    return sheet


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/clips_all.jsonl")
    ap.add_argument("--out-dir", default="data/processed/sheets")
    ap.add_argument("--per-sheet", type=int, default=6)
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--tile-w", type=int, default=240)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args()

    rows = load_jsonl(ROOT / args.manifest)
    # 按 human_score_sum 排序后交错取样，保证每张 sheet 内质量档混合（减少顺序偏置）
    rows = sorted(rows, key=lambda r: (r.get("human_score_sum", 0), r["clip_id"]))
    interleaved: list[dict] = []
    lo, hi = 0, len(rows) - 1
    while lo <= hi:
        interleaved.append(rows[lo])
        lo += 1
        if lo <= hi:
            interleaved.append(rows[hi])
            hi -= 1
    if args.start:
        interleaved = interleaved[args.start :]
    if args.limit:
        interleaved = interleaved[: args.limit]

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    index: list[dict] = []
    for s in range(0, len(interleaved), args.per_sheet):
        chunk = interleaved[s : s + args.per_sheet]
        for i, it in enumerate(chunk):
            it["_idx"] = args.start + s + i
        sheet = build_sheet(chunk, args.frames, args.tile_w)
        name = f"sheet_{args.start + s:03d}_{args.start + s + len(chunk) - 1:03d}.png"
        path = out_dir / name
        sheet.save(path)
        for it in chunk:
            index.append(
                {
                    "idx": it["_idx"],
                    "sheet": str(path.relative_to(ROOT)),
                    "clip_id": it["clip_id"],
                    "prompt": it.get("prompt"),
                    "source_model": it.get("source_model"),
                    "human_score_sum": it.get("human_score_sum"),
                    "human_scores": it.get("human_scores"),
                }
            )
        print(f"[sheet] {name}  {sheet.size}  n={len(chunk)}")
    (out_dir / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[sheet] total {len(index)} clips -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
