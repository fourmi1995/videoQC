#!/usr/bin/env python3
"""合并 score_variants_vlm.py 的分片结果（--shard/--n-shards 并行时用）。

两个分片各自输出 `{generated_at, config, n, scores}`，按 `cand_id` 取并集后写全量文件；
同 cand_id 冲突时以 s0 为准并打印警告（正常分片不会重叠）。

用法：
  python scripts/merge_variant_vlm_shards.py \
      --inputs results/reports/p4_variant_vlm_s0.json results/reports/p4_variant_vlm_s1.json \
      --out results/reports/p4_variant_vlm_full.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", default="results/reports/p4_variant_vlm_full.json")
    args = ap.parse_args()

    merged: dict[str, dict] = {}
    per_input: dict[str, int] = {}
    config: dict = {}
    conflicts = 0
    for name in args.inputs:
        path = ROOT / name if not Path(name).is_absolute() else Path(name)
        if not path.exists():
            print(f"[merge] 跳过缺失分片 {path}", flush=True)
            per_input[str(path)] = 0
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        scores = data.get("scores") or {}
        config = config or (data.get("config") or {})
        per_input[path.name] = len(scores)
        for cid, rec in scores.items():
            if cid in merged and merged[cid] != rec:
                conflicts += 1
            merged[cid] = rec
        print(f"[merge] {path.name}: {len(scores)} 条", flush=True)

    errs = sum(1 for r in merged.values() if r.get("error"))
    out_path = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "config": config,
                "n": len(merged),
                "n_error": errs,
                "shards": per_input,
                "conflicts": conflicts,
                "scores": merged,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[merge] 合计 {len(merged)} 条（error={errs}, conflicts={conflicts}） -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
