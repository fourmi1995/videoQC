#!/usr/bin/env python3
"""P4 补充实验：VLM-as-reward（用 Qwen3-VL rubric 综合分直接做选择器）。

`run_bon.py` 里 reward 是 P3 GBDT（依赖手工指标+CLIP+VLM 特征），本脚本回答一个更朴素的问题：
**「不训练模型、直接拿 VLM 打分当 reward 排序」能不能替代 GBDT？**

数据：`results/reports/p4_variant_vlm.json`（`scripts/score_variants_vlm.py` 在 GPU 上产出，
对指定 split 的全部 16 个候选逐个跑 Qwen3-VL rubric）。

产出：`results/reports/p4_vlm_reward.{json,md}`

用法：
  python scripts/analyze_vlm_reward.py
  python scripts/analyze_vlm_reward.py --label-source vlm
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REPORTS = ROOT / "results" / "reports"
N_LIST = (1, 2, 4, 8, 16)
TRIALS = 80
SEED = 42


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if "_note" in obj and "cand_id" not in obj:
            continue
        rows.append(obj)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default="data/processed/points.jsonl")
    ap.add_argument("--vlm-scores", default="results/reports/p4_variant_vlm.json")
    ap.add_argument("--model", default="results/models/reward_gbdt_p3_vlm.joblib")
    ap.add_argument("--label-source", choices=("vlm", "human"), default="vlm")
    ap.add_argument("--out-json", default="results/reports/p4_vlm_reward.json")
    ap.add_argument("--out-md", default="results/reports/p4_vlm_reward.md")
    args = ap.parse_args()

    from videoqc.reward.gbdt import predict_rows, load_bundle

    vlm_path = ROOT / args.vlm_scores
    if not vlm_path.exists():
        raise SystemExit(f"缺少 {vlm_path}（先跑 scripts/score_variants_vlm.py）")
    vlm = json.loads(vlm_path.read_text(encoding="utf-8"))["scores"]

    points = load_jsonl(ROOT / args.points)
    by_clip: dict[str, list[dict]] = {}
    for p in points:
        by_clip.setdefault(p["clip_id"], []).append(p)

    bundle = load_bundle(ROOT / args.model) if (ROOT / args.model).exists() else None
    reward_by_cand: dict[str, float] = {}
    if bundle is not None:
        for clip_points in by_clip.values():
            for p, pr in zip(clip_points, predict_rows(bundle, clip_points)):
                reward_by_cand[p["cand_id"]] = float(pr)

    def quality_of(p: dict) -> int:
        if args.label_source == "human":
            from videoqc.data.build_dataset import parent_quality_5

            return parent_quality_5(p.get("human_score_sum"))
        return int(p["labels"]["teacher_quality"])

    def usable_of(p: dict) -> int:
        if args.label_source == "human":
            return int(p.get("human_usable", 0))
        return int(p["labels"]["teacher_usable"])

    # ---- 只保留 16 个候选都有 VLM 分的 clip ----
    pools: list[dict[str, Any]] = []
    for clip_id in sorted(by_clip):
        members = []
        for p in by_clip[clip_id]:
            rec = vlm.get(p["cand_id"]) or {}
            comp = rec.get("composite")
            if comp is None:
                break
            members.append({
                "cand_id": p["cand_id"],
                "variant": p["variant"],
                "split": p["split"],
                "quality": quality_of(p),
                "usable": usable_of(p),
                "vlm": float(comp),
                "reward": reward_by_cand.get(p["cand_id"]),
            })
        else:
            if len(members) == 16:
                pools.append({"clip_id": clip_id, "split": members[0]["split"], "members": members})

    if not pools:
        raise SystemExit("没有完整打分的候选池")
    n_clips = len(pools)
    print(f"[vlm-reward] 完整候选池 {n_clips} clips（{len(vlm)} 条候选分）", flush=True)

    # ---- 分数与真实质量的相关性 ----
    xs = [m["vlm"] for pool in pools for m in pool["members"]]
    ys = [m["quality"] for pool in pools for m in pool["members"]]
    rho_vlm = spearmanr(xs, ys)
    corr: dict[str, Any] = {
        "vlm_vs_teacher_quality": {"rho": round(float(rho_vlm.statistic), 4),
                                  "p": round(float(rho_vlm.pvalue), 6), "n": len(xs)},
    }
    if reward_by_cand:
        rxs = [m["reward"] for pool in pools for m in pool["members"]]
        rho_rew = spearmanr(rxs, ys)
        corr["gbdt_reward_vs_teacher_quality"] = {
            "rho": round(float(rho_rew.statistic), 4), "p": round(float(rho_rew.pvalue), 6), "n": len(rxs)
        }
        rho_both = spearmanr(xs, rxs)
        corr["vlm_vs_gbdt_reward"] = {"rho": round(float(rho_both.statistic), 4),
                                      "p": round(float(rho_both.pvalue), 6), "n": len(xs)}

    # ---- N 曲线：vlm / reward / random / oracle ----
    strategies = ["random", "vlm"] + (["reward"] if reward_by_cand else []) + ["oracle"]
    rng = np.random.default_rng(SEED)
    by_n: dict[str, Any] = {}
    for N in N_LIST:
        q: dict[str, list[float]] = {s: [] for s in strategies}
        u: dict[str, list[float]] = {s: [] for s in strategies}
        n_draws = 1 if N == 16 else TRIALS
        for pool in pools:
            members = pool["members"]
            k = min(N, len(members))
            for _ in range(n_draws):
                idx = rng.choice(len(members), size=k, replace=False)
                cand = [members[int(i)] for i in idx]
                picks = {
                    "random": cand[int(rng.integers(0, len(cand)))],
                    "vlm": max(cand, key=lambda m: m["vlm"]),
                    "oracle": max(cand, key=lambda m: (m["quality"], -m["vlm"])),
                }
                if reward_by_cand:
                    picks["reward"] = max(cand, key=lambda m: m["reward"] or 0.0)
                for s in strategies:
                    q[s].append(picks[s]["quality"])
                    u[s].append(picks[s]["usable"])
        by_n[str(N)] = {
            s: {"mean_quality": round(float(np.mean(q[s])), 4),
                "usable_rate": round(float(np.mean(u[s])), 4),
                "n": len(q[s])}
            for s in strategies
        }
        print(f"[vlm-reward] N={N} " + "  ".join(
            f"{s}={by_n[str(N)][s]['mean_quality']}" for s in strategies), flush=True)

    # ---- 每变体均值：VLM 是否把「重降质」压下去 ----
    per_variant: dict[str, Any] = {}
    names = sorted({m["variant"] for pool in pools for m in pool["members"]})
    for v in names:
        vs = [m["vlm"] for pool in pools for m in pool["members"] if m["variant"] == v]
        qs = [m["quality"] for pool in pools for m in pool["members"] if m["variant"] == v]
        per_variant[v] = {"n": len(vs), "vlm_mean": round(float(np.mean(vs)), 3),
                          "quality_mean": round(float(np.mean(qs)), 3)}

    report = {
        "label_source": args.label_source,
        "n_clips": n_clips,
        "n_scored_cands": len(vlm),
        "splits": sorted({p["split"] for p in pools}),
        "correlations": corr,
        "by_n": by_n,
        "per_variant": per_variant,
        "notes": [
            "vlm 策略 = 直接用 Qwen3-VL rubric 综合分（prompt_alignment/subject_consistency/temporal_quality 均值×0.75 + (6-artifact)×0.25）argmax；",
            "reward 策略 = P3 GBDT p_usable argmax（需要训练 + 62 维特征）；",
            "两策略的可比前提：同一批 clip、同一 16 候选池、同一真实质量口径。",
        ],
    }
    out_json = ROOT / args.out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# P4 补充实验：VLM-as-reward vs 训练好的 GBDT reward",
        "",
        f"> 生成时间：2026-12-24　|　完整打分候选池：**{n_clips} clips × 16 候选**（split：{', '.join(report['splits'])}，"
        f"共 {len(vlm)} 条候选被 Qwen3-VL 打过分）",
        "> 目的：不训练任何模型、直接拿 VLM rubric 综合分当 reward，能否替代 P3 GBDT？",
        "",
        "## 1. 分数与真实质量的相关性（16 候选池内，{n} 条候选）".format(n=len(xs)),
        "",
        "| 分数 | Spearman ρ（vs `teacher_quality`） | p |",
        "|---|---:|---:|",
    ]
    for k, v in corr.items():
        lines.append(f"| {k} | **{v['rho']}** | {v['p']} |")
    lines += [
        "",
        "## 2. Best-of-N：VLM 选择器 vs GBDT reward",
        "",
        "| N | " + " | ".join(strategies) + " |",
        "|---:|" + "---:|" * len(strategies),
    ]
    for N in N_LIST:
        row = by_n[str(N)]
        lines.append(f"| {N} | " + " | ".join(str(row[s]["mean_quality"]) for s in strategies) + " |")
    lines += ["", "usable 率：", "", "| N | " + " | ".join(strategies) + " |",
              "|---:|" + "---:|" * len(strategies)]
    for N in N_LIST:
        row = by_n[str(N)]
        lines.append(f"| {N} | " + " | ".join(str(row[s]["usable_rate"]) for s in strategies) + " |")
    lines += [
        "",
        "## 3. 各变体的 VLM 均分 vs 真实质量",
        "",
        "| 变体 | n | VLM 综合分均值 | teacher_quality 均值 |",
        "|---|---:|---:|---:|",
    ]
    for v in names:
        d = per_variant[v]
        lines.append(f"| {v} | {d['n']} | {d['vlm_mean']} | {d['quality_mean']} |")
    lines += ["", "## 4. 解读", ""]
    lines += [f"- {n}" for n in report["notes"]]
    (ROOT / args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[vlm-reward] 写出 {out_json} 与 {args.out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
