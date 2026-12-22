#!/usr/bin/env python3
"""P2-3 teacher 标注脚本：Qwen-VL pointwise + pairwise（需 GPU），或离线阶梯弱标签。

后端：
  - `ladder`（默认，CPU 可跑）：校验/刷新 `points.jsonl` 中的人总分阶梯弱标签
    （`teacher_source=human_sum_ladder`），并抽取 10% 人工抽检清单；
  - `vlm`（需 GPU + Qwen3-VL 权重，如远程 3080Ti）：对每个候选跑 `score_frames`
    （pointwise 1–5 + evidence-first + 多次采样中位数），对偏好对跑 A/B 两次（交换顺序，
    取一致/平均）以消除位置偏差；结果缓存到 `data/processed/p2_teacher/*.json`。

产出：
  - `results/reports/p2_teacher_summary.json`
  - `results/reports/p2_human_spotcheck_sheet.md`（10% 抽检清单，人工填写用）

用法：
  python scripts/run_teacher_p2.py --backend ladder --spot-check-frac 0.10
  HF_HUB_OFFLINE=1 python scripts/run_teacher_p2.py --backend vlm --limit 50
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "results" / "reports"
TEACHER_DIR = PROCESSED / "p2_teacher"

from videoqc.data.build_dataset import ladder_labels  # noqa: E402

PAIRWISE_PROMPT = """你是严格的视频质量评审员。下面给出同一个 prompt 的两段候选视频（A 与 B）的抽帧：
目标 prompt：「{prompt}」
A 与 B 中，哪一个更符合 prompt、主体更一致、时序更自然、画质伪影更少？
只输出一个 JSON：{{"winner": "A" 或 "B" 或 "tie", "confidence": 0-1, "reason": "不超过60字"}}"""


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if "_note" in obj and "cand_id" not in obj and "pair_id" not in obj:
            continue
        rows.append(obj)
    return rows


def write_jsonl(path: Path, rows: list[dict], note: str) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"_note": note}, ensure_ascii=False) + "\n")
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- ladder backend
def run_ladder(points: list[dict], prefs: list[dict], spot_frac: float, seed: int) -> dict[str, Any]:
    """校验阶梯弱标签自洽（同 clip 原片 > 变体），并生成人工抽检清单。"""
    bad = 0
    for p in points:
        expect = ladder_labels(p.get("human_score_sum"), int(p.get("penalty") or 0))
        got = p.get("labels") or {}
        if any(got.get(k) != v for k, v in expect.items()):
            bad += 1
    rng = random.Random(seed)
    # 分层抽 10%：按 variant 分层，保证原片与各降质类型都被抽到
    by_variant: dict[str, list[dict]] = {}
    for p in points:
        by_variant.setdefault(str(p.get("variant")), []).append(p)
    picked: list[dict] = []
    for variant in sorted(by_variant):
        group = sorted(by_variant[variant], key=lambda x: str(x["cand_id"]))
        k = max(1, int(round(len(group) * spot_frac)))
        picked.extend(rng.sample(group, min(k, len(group))))
    picked.sort(key=lambda x: (x["clip_id"], x["cand_id"]))

    sheet = REPORTS / "p2_human_spotcheck_sheet.md"
    lines = [
        "# P2 teacher 抽检清单（10% 分层抽样，人工填写用）",
        "",
        f"> 由 `scripts/run_teacher_p2.py --backend ladder` 生成；共 {len(points)} 条候选，抽检 {len(picked)} 条（{spot_frac:.0%}）。",
        "> 填写方式：复制本表到 `data/processed/p2_human_spotcheck.jsonl`，每条写 `cand_id / verdict(usable|fixable|bad) / rubric_scores / note`；",
        "> 填完后运行 `python scripts/run_teacher_p2.py --backend ladder --agreement data/processed/p2_human_spotcheck.jsonl` 计算自动-人工一致率。",
        "",
        "| # | cand_id | clip_id | variant | source_model | 弱标签 quality/usable | 视频 | 人工 verdict | 备注 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for i, p in enumerate(picked, 1):
        lab = p.get("labels") or {}
        lines.append(
            f"| {i} | `{p['cand_id']}` | `{p['clip_id']}` | {p.get('variant')} | {p.get('source_model')} "
            f"| {lab.get('teacher_quality')}/{lab.get('teacher_usable')} | `{p.get('video')}` | | |"
        )
    sheet.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "backend": "ladder",
        "n_points": len(points),
        "n_prefs": len(prefs),
        "ladder_consistent": bad == 0,
        "ladder_mismatches": bad,
        "spot_check_n": len(picked),
        "spot_check_sheet": str(sheet.relative_to(ROOT)),
        "teacher_source": "human_sum_ladder",
        "notes": "local CPU 后端：teacher 标签来自人工总分阶梯（弱监督）；VLM teacher 需 GPU（见 --backend vlm）",
    }


# ---------------------------------------------------------------- vlm backend
def run_vlm(points: list[dict], prefs: list[dict], limit: int, n_samples: int, max_frames: int) -> dict[str, Any]:
    """GPU teacher：pointwise（score_frames）+ pairwise（A/B 双序平均）。结果写 p2_teacher 缓存。"""
    from videoqc.io import load_frames
    from videoqc.judge.vlm_judge import score_frames

    TEACHER_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    done = 0
    failures = 0
    for p in points[: limit or len(points)]:
        cache = TEACHER_DIR / f"{p['cand_id']}.json"
        if cache.exists():
            done += 1
            continue
        try:
            frames = load_frames(ROOT / p["video"], num_frames=max_frames, max_side=480)
            res = score_frames(frames, p["prompt"], n_samples=n_samples, max_frames=max_frames)
            cache.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
            done += 1
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"[teacher] {p['cand_id']} 失败: {type(exc).__name__}: {exc}", flush=True)
    return {
        "backend": "vlm",
        "n_points": len(points),
        "n_done": done,
        "n_failed": failures,
        "elapsed_s": round(time.time() - t0, 1),
        "cache_dir": str(TEACHER_DIR.relative_to(ROOT)),
        "pairwise_pending": True,
        "note": "pairwise VLM teacher 为 A/B 双序平均；本机无 GPU 时该后端不可运行，暂以 ladder 弱标签替代",
    }


# ---------------------------------------------------------------- agreement
def agreement(human_path: Path, points: list[dict]) -> dict[str, Any]:
    """计算人工抽检 vs 弱标签/自动标签的 verdict 一致率与 usable 二分类 kappa。"""
    human = {r["cand_id"]: r for r in load_jsonl(human_path)}
    by_id = {p["cand_id"]: p for p in points}
    pairs = [(human[k], by_id[k]) for k in human if k in by_id]
    n = len(pairs)
    if n == 0:
        return {"n": 0, "error": "没有匹配的 cand_id"}
    # verdict：human usable ↔ ladder teacher_usable
    agree = sum(
        1 for h, p in pairs
        if (h.get("verdict") == "usable") == bool(p["labels"]["teacher_usable"])
    )
    tp = sum(1 for h, p in pairs if h.get("verdict") == "usable" and p["labels"]["teacher_usable"])
    fp = sum(1 for h, p in pairs if h.get("verdict") != "usable" and p["labels"]["teacher_usable"])
    fn = sum(1 for h, p in pairs if h.get("verdict") == "usable" and not p["labels"]["teacher_usable"])
    tn = n - tp - fp - fn
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (n * n)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 0.0
    return {
        "n": n,
        "verdict_agreement": round(agree / n, 4),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "cohen_kappa": round(kappa, 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default="data/processed/points.jsonl")
    ap.add_argument("--prefs", default="data/processed/prefs.jsonl")
    ap.add_argument("--backend", choices=["ladder", "vlm"], default="ladder")
    ap.add_argument("--spot-check-frac", type=float, default=0.10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-samples", type=int, default=3)
    ap.add_argument("--max-frames", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--agreement", default="", help="人工抽检 jsonl 路径，计算一致率")
    args = ap.parse_args()

    points = load_jsonl(ROOT / args.points)
    prefs = load_jsonl(ROOT / args.prefs)

    if args.agreement:
        out = agreement(ROOT / args.agreement, points)
    elif args.backend == "vlm":
        out = run_vlm(points, prefs, args.limit, args.n_samples, args.max_frames)
    else:
        out = run_ladder(points, prefs, args.spot_check_frac, args.seed)

    out["generated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "p2_teacher_summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
