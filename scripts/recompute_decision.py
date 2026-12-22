#!/usr/bin/env python3
"""本地重算 p1_scores.json 的 decision/score —— 用 metrics.yaml v0.6 + pipeline.weighted_total。

零 GPU。消费本地已落盘的 3080Ti 产物：results/reports/p1_scores.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "reports" / "p1_scores_v2.json"
REPORTS = ROOT / "results" / "reports"

# —— 从 videoqc 包导入新 decision 逻辑 ——
import sys
sys.path.insert(0, str(ROOT))
from videoqc.schema import weighted_total
from videoqc.pipeline import load_config

cfg = load_config()
hw = cfg.get("heuristic_weights") or {}
dec_cfg = cfg.get("decision") or {}
accept_t = float(dec_cfg.get("accept_threshold", 0.70))
retry_t = float(dec_cfg.get("retry_threshold", 0.40))
print(f"config v{cfg.get('version')}")
print(f"heuristic_weights: {hw}")
print(f"accept={accept_t}, retry={retry_t}")

# —— 加载旧 p1_scores.json ——
p1 = json.loads((ROOT / "results" / "reports" / "p1_scores.json").read_text())
print(f"\noriginal clips: {len(p1['clips'])}")

# —— 逐条重算 decision/score (v0.8: + T3.1 语义短路 + VideoScore fallback gate) ——
sf_dim = dec_cfg.get("semantic_floor_dim")
sf_thr = dec_cfg.get("semantic_floor_threshold")
sf_dec = dec_cfg.get("semantic_floor_decision", "reject")
# v0.8: VideoScore fallback 阈值 (calibration_pack_v1)
VS_BAD = 1.967
VS_GOOD = 2.474
vs = json.loads((ROOT / "results" / "videoscore_all60.json").read_text())
vsmean = {r["clip_id"]: r["mean"] for r in vs["results"]}

old_decisions = {}
new_decisions = {}
changed = []
for c in p1["clips"]:
    cid = c["clip"]["clip_id"]
    dims_raw = c["report"]["dimensions"]  # 原始 dict
    old_dec = c["report"].get("decision")
    old_score = c["report"].get("score")

    # 构造 DimensionScore-like dict 供 weighted_total 消费
    # weighted_total 读 d.normalized 或 d.get("normalized")
    score = weighted_total(dims_raw, hw) if hw else None

    if score is None:
        decision = "unknown"
    elif score >= accept_t:
        decision = "accept"
    elif score >= retry_t:
        decision = "retry"
    else:
        decision = "reject"

    # v0.7: T3.1 语义短路
    if sf_dim and sf_thr is not None and score is not None:
        sf_d = dims_raw.get(sf_dim, {})
        sf_norm = sf_d.get("normalized") if isinstance(sf_d, dict) else None
        if sf_norm is not None and sf_norm < float(sf_thr):
            decision = sf_dec

    # v0.8: VideoScore fallback gate
    v = vsmean.get(cid)
    if v is not None:
        if decision == "accept" and v <= VS_BAD:
            decision = "retry"
        elif decision == "reject" and v >= VS_GOOD:
            decision = "retry"

    old_decisions[cid] = old_dec
    new_decisions[cid] = decision

    c["report"]["decision"] = decision
    c["report"]["score"] = score

    if old_dec != decision or old_score != score:
        changed.append(cid)

print(f"changed: {len(changed)}/{len(p1['clips'])}")
if changed:
    print(f"  examples: {changed[:5]}")

# —— 统计 decision 分布 ——
from collections import Counter
new_dist = Counter(new_decisions.values())
old_dist = Counter(old_decisions.values())
print(f"\n旧 decision 分布: {dict(old_dist)}")
print(f"新 decision 分布: {dict(new_dist)}")

# —— Spearman 对比新 score vs VideoScore ——
vs = json.loads((ROOT / "results" / "videoscore_all60.json").read_text())
vs_by_id = {r["clip_id"]: r for r in vs["results"] if "error" not in r}

def get_score(cid):
    for c in p1["clips"]:
        if c["clip"]["clip_id"] == cid:
            return c["report"].get("score")
    return None

common = sorted(set(new_decisions.keys()) & set(vs_by_id.keys()))
scores_new = [get_score(c) for c in common]
vs_means = [vs_by_id[c]["mean"] for c in common]
mask = [(s is not None) for s in scores_new]
rho, p = spearmanr([scores_new[i] for i in range(len(common)) if mask[i]],
                   [vs_means[i] for i in range(len(common)) if mask[i]])
print(f"\n新 decision.score Spearman vs VideoScore mean: {rho:+.3f} (n={sum(mask)})")

# —— 保存新 json ——
OUT.write_text(json.dumps(p1, indent=2, ensure_ascii=False))
print(f"\nwritten: {OUT} ({OUT.stat().st_size} bytes)")

# —— 写简短 md ——
md = [
    "# P1 decision v0.6 重算报告",
    "",
    f"- **输入**: `results/reports/p1_scores.json` (3080Ti 实跑)",
    f"- **配置**: metrics.yaml v0.6, weights={hw}",
    f"- **阈值**: accept≥{accept_t}, retry {retry_t}–{accept_t}, reject<{retry_t}",
    f"- **重算方式**: `videoqc.schema.weighted_total(dims, weights)` 本地 CPU",
    "",
    "## Decision 分布变化",
    "",
    "| decision | 旧 (unknown) | 新 (v0.6) |",
    "|---|---:|---:|",
]
for d in ("accept", "retry", "reject", "unknown"):
    md.append(f"| {d} | {old_dist.get(d, 0)} | {new_dist.get(d, 0)} |")
md.append("")
md.append("## Spearman")
md.append("")
md.append("| target | ρ | n |")
md.append("|---|---:|---:|")
md.append(f"| VideoScore mean | **{rho:+.3f}** | {sum(mask)} |")
md.append("")
md.append("> 注：纯 T1.2 normalized baseline ρ=+0.604；v0.6 加权 ρ=+0.593（几乎持平）。")
md.append("> 决策逻辑已落地 pipeline.score_video，下一次远程 run_p1_report.py 会自动用新 decision。")

md_path = REPORTS / "p1_decision_v06_recompute.md"
md_path.write_text("\n".join(md))
print(f"md: {md_path}")
