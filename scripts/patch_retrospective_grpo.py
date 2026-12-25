#!/usr/bin/env python3
"""把 P6 mini GRPO 的实跑结果填进 docs/retrospective.md §8.4。

用法（p6_grpo.json / p6_grpo_eval.json 已取回后）：
  python3 scripts/patch_retrospective_grpo.py --dry-run
  python3 scripts/patch_retrospective_grpo.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "retrospective.md"
GRPO = ROOT / "results" / "reports" / "p6_grpo.json"
EVAL = ROOT / "results" / "reports" / "p6_grpo_eval.json"


def _fmt(x, nd: int = 4) -> str:
    if x is None:
        return "—"
    if isinstance(x, str):
        return x
    return f"{float(x):.{nd}f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not GRPO.exists():
        raise SystemExit(f"缺少 {GRPO}（GRPO 还没跑完？）")
    g = json.loads(GRPO.read_text(encoding="utf-8"))
    e = json.loads(EVAL.read_text(encoding="utf-8")) if EVAL.exists() else {}

    curve = g.get("reward_curve") or {}
    cfg = g.get("config") or {}
    first, second = curve.get("first_half_mean"), curve.get("second_half_mean")

    # 人眼对照结论：用 aesthetic/clipscore 的同 seed 差值客观描述，
    # 人眼主观判断由人补充（脚本只给可量化部分，不代写结论）
    human = "—"
    if e:
        da = (e.get("after_aesthetic_mean") or 0) - (e.get("base_aesthetic_mean") or 0)
        dc = (e.get("after_clipscore_mean") or 0) - (e.get("base_clipscore_mean") or 0)
        n_better = e.get("n_prompts_aesthetic_improved")
        n_tot = e.get("n_prompts")
        human = (
            f"aesthetic {da:+.4f}、clipscore {dc:+.4f}，"
            f"{n_better}/{n_tot} 条 prompt 提升"
            f"（需人眼复核 contact sheet，目录 results/reports/p6_grpo_eval/）"
        )

    rows = [
        ("reward 前半程均值", _fmt(first)),
        ("reward 后半程均值", _fmt(second)),
        ("KL 均值（对参考策略）", _fmt(g.get("kl_ref_mean"))),
        ("裁剪比例均值", _fmt(g.get("clip_frac_mean"), 3)),
        ("人眼对照（reward 涨了质量涨没涨）", human),
    ]

    print("[patch] GRPO 结果：")
    print(f"  steps={g.get('n_steps_done')} elapsed={g.get('elapsed_s')}s "
          f"G={cfg.get('group_size')} res={cfg.get('resolution')} reward={cfg.get('reward')}")
    for k, v in rows:
        print(f"  {k}: {v}")

    if args.dry_run:
        print("[patch] dry-run，不写文件")
        return 0

    text = DOC.read_text(encoding="utf-8")
    start = text.find("### 8.4 状态")
    if start < 0:
        raise SystemExit("找不到 §8.4")
    end = text.find("\n---\n\n## 9.", start)
    if end < 0:
        end = len(text)
    seg = text[start:end]

    # 更新状态表：GPU 实跑行
    seg = re.sub(
        r"\| GPU 实跑 \|[^\n]*",
        f"| GPU 实跑 | ✅ 已完成（{g.get('n_steps_done')} 步，耗时 {g.get('elapsed_s')}s） |",
        seg, count=1,
    )

    # 重写「待补」表格
    table = (
        "| 指标 | 值 |\n"
        "|---|---|\n"
        + "\n".join(f"| {k} | {v} |" for k, v in rows)
    )
    tbl_start = seg.find("| 指标 | 值 |")
    if tbl_start >= 0:
        tbl_end = seg.find("\n\n**要回答的问题**", tbl_start)
        if tbl_end < 0:
            tbl_end = len(seg)
        seg = seg[:tbl_start] + table + "\n" + seg[tbl_end:]

    seg = seg.replace("**待补（实跑后填写）**：", "**实跑结果**：")

    text = text[:start] + seg + text[end:]
    DOC.write_text(text, encoding="utf-8")
    print(f"[patch] 已更新 {DOC}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
