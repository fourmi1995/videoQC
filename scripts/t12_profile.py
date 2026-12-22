#!/usr/bin/env python3
"""T1.2_flow_warp_error 深度画像（本地 CPU，消费已落盘的 3080Ti 产物）。

产出：results/reports/t12_profile.md
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "results" / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

# ——— 加载 ———
vs = json.loads((ROOT / "results" / "videoscore_all60.json").read_text())
p1 = json.loads((ROOT / "results" / "reports" / "p1_scores.json").read_text())

DIM_KEYS = ["VQ", "TC", "DD", "TVA", "FC"]

p1_by_id = {c["clip"]["clip_id"]: c["report"]["dimensions"] for c in p1["clips"]}
vs_by_id = {r["clip_id"]: r for r in vs["results"] if "error" not in r}
common = sorted(set(p1_by_id.keys()) & set(vs_by_id.keys()) & {c["clip"]["clip_id"] for c in p1["clips"]})

# 逐 clip 提取 T1.2 全套标量
rows = []
for cid in common:
    t12 = p1_by_id[cid].get("T1.2_flow_warp_error", {})
    det = t12.get("details", {})
    vs_r = vs_by_id[cid]
    if not t12 or vs_r.get("mean") is None:
        continue
    rows.append({
        "clip_id": cid,
        "prompt": vs_r.get("prompt", ""),
        "vs_mean": vs_r["mean"],
        "vs_dims": {k: vs_r.get(k) for k in DIM_KEYS if k in vs_r},
        "human_sum": sum(vs_r.get("human_scores_aligned", {}).values()),
        "direction": t12.get("direction"),
        "raw": float(t12["raw"]),
        "normalized": float(t12["normalized"]) if t12.get("normalized") is not None else None,
        "flow_warp_error": float(det["flow_warp_error"]),
        "mag_mean": float(det["mag_mean"]),
        "mag_std": float(det["mag_std"]),
        "static_ratio": float(det["static_ratio"]),
        "pairs": int(det["pairs"]),
    })

print(f"valid rows: {len(rows)}")

# ——— 1. 分布统计 ———
def dist_stats(arr: list[float], name: str) -> dict:
    a = np.array(arr)
    return {
        "name": name,
        "n": len(a),
        "mean": float(np.mean(a)),
        "std": float(np.std(a)),
        "min": float(np.min(a)),
        "p10": float(np.percentile(a, 10)),
        "p25": float(np.percentile(a, 25)),
        "p50": float(np.percentile(a, 50)),
        "p75": float(np.percentile(a, 75)),
        "p90": float(np.percentile(a, 90)),
        "max": float(np.max(a)),
    }

metrics = ["flow_warp_error", "mag_mean", "mag_std", "static_ratio", "vs_mean", "human_sum"]
dist = {m: dist_stats([r[m] for r in rows], m) for m in metrics}

# ——— 2. 独立标量 vs VideoScore 5 维 + mean + human_sum Spearman ———
targets = ["vs_mean", "human_sum"] + DIM_KEYS
spearman_results = {}
scalar_cols = ["flow_warp_error", "mag_mean", "mag_std", "static_ratio", "normalized"]
for col in scalar_cols:
    col_vals = np.array([r[col] for r in rows])
    spearman_results[col] = {}
    for tgt in targets:
        if tgt in ("vs_mean", "human_sum"):
            tv = np.array([r[tgt] for r in rows], dtype=float)
        else:
            tv = np.array([r["vs_dims"].get(tgt, np.nan) for r in rows], dtype=float)
        mask = ~np.isnan(col_vals) & ~np.isnan(tv)
        if np.sum(mask) < 5:
            continue
        rho, p = spearmanr(col_vals[mask], tv[mask])
        spearman_results[col][tgt] = (float(rho), float(p), int(np.sum(mask)))

# ——— 3. Verdict 分桶下 T1.2 指标均值 ———
t_low = np.percentile([r["vs_mean"] for r in rows], 30)
t_high = np.percentile([r["vs_mean"] for r in rows], 70)
buckets = {"bad": [], "usable": [], "good": []}
for r in rows:
    if r["vs_mean"] <= t_low: buckets["bad"].append(r)
    elif r["vs_mean"] >= t_high: buckets["good"].append(r)
    else: buckets["usable"].append(r)

# ——— 4. 漏判 case：T1.2 说「好」（flow_warp_error 低）但 VideoScore 说「差」（vs_mean 低）—
#   以及反过来
fwe = np.array([r["flow_warp_error"] for r in rows])
vs_m = np.array([r["vs_mean"] for r in rows])
fwe_lo = np.percentile(fwe, 25)   # T1.2 好的 25%
fwe_hi = np.percentile(fwe, 75)   # T1.2 差的 25%
vs_lo = np.percentile(vs_m, 30)   # VideoScore 差的 30%
vs_hi = np.percentile(vs_m, 70)   # VideoScore 好的 30%

# T1.2 好 ∩ VideoScore 差 → T1.2 漏判
false_neg = [r for r in rows if r["flow_warp_error"] <= fwe_lo and r["vs_mean"] <= vs_lo]
# T1.2 差 ∩ VideoScore 好 → T1.2 误报
false_pos = [r for r in rows if r["flow_warp_error"] >= fwe_hi and r["vs_mean"] >= vs_hi]

# ——— 5. static_ratio 分布：静态视频 vs 动态视频下相关性是否分裂？ ———
static_lo = [r for r in rows if r["static_ratio"] < 0.5]
static_hi = [r for r in rows if r["static_ratio"] >= 0.5]
print(f"static_ratio < 0.5: {len(static_lo)} clips")
print(f"static_ratio >= 0.5: {len(static_hi)} clips")

# ——— Markdown ———
md = ["# T1.2_flow_warp_error 深度画像\n"]
md.append(f"- **数据来源**: `results/reports/p1_scores.json` (60 clips, RTX 3080Ti 实跑)")
md.append(f"- **T1.2 direction**: `lower_is_better` (flow_warp_error 越低 = 前后帧越对齐 = 时序越好)")
md.append(f"- **有效 clip**: {len(rows)}")
md.append("")

md.append("## 1. 分布统计\n")
md.append("| metric | n | mean | std | min | p25 | p50 | p75 | max |")
md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for m in metrics:
    s = dist[m]
    md.append(f"| {m} | {s['n']} | {s['mean']:.4f} | {s['std']:.4f} | {s['min']:.4f} | {s['p25']:.4f} | {s['p50']:.4f} | {s['p75']:.4f} | {s['max']:.4f} |")
md.append("")

md.append("## 2. T1.2 独立标量 vs VideoScore / human_sum Spearman\n")
md.append(f"> **方向提示**: T1.2 四标量中 `flow_warp_error` 和 `mag_std` 是 `lower_is_better`，所以与 VideoScore mean 的 Spearman **应该为负**（ρ < 0 才算对齐）。`mag_mean`（运动幅度）和 `static_ratio`（动态程度）则方向不定。")
md.append("")

# 对齐方向后统一 Spearman（让所有指标都变成「越大越好」）
md.append("### 方向对齐后的 Spearman（higher_is_better）\n")
md.append("| scalar | vs_mean | VQ | TC | DD | TVA | FC | human_sum |")
md.append("|---|---:|---:|---:|---:|---:|---:|---:|")

def align_rho(col, rho):
    """按 column 语义 flip rho 让 higher_is_better 为正。"""
    if col in ("flow_warp_error", "mag_std"):
        return -rho  # lower_is_better → 越大越好
    return rho

for col in scalar_cols:
    cells = []
    for tgt in ["vs_mean"] + DIM_KEYS + ["human_sum"]:
        if tgt in spearman_results[col]:
            rho, p, n = spearman_results[col][tgt]
            rho_a = align_rho(col, rho)
            cells.append(f"{rho_a:+.3f}")
        else:
            cells.append("—")
    md.append(f"| {col} | " + " | ".join(cells) + " |")

# 谁最强？
best_col = None; best_abs = 0.0
for col in ["flow_warp_error", "mag_mean", "mag_std", "static_ratio", "normalized"]:
    if "vs_mean" in spearman_results[col]:
        rho = spearman_results[col]["vs_mean"][0]
        rho_a = align_rho(col, rho)
        if abs(rho_a) > best_abs:
            best_abs = abs(rho_a); best_col = (col, rho_a)
md.append("")
md.append(f"**主 target (VideoScore mean) 最强标量**: `{best_col[0]}` → ρ = **{best_col[1]:+.3f}**")
md.append("")

# 逐维看哪个 T1.2 子指标最配哪个 VideoScore 维度
md.append("### 逐维最强 T1.2 子指标\n")
md.append("| VideoScore 维度 | 最强 T1.2 子标量 | aligned ρ | 次强 |")
md.append("|---|---|---:|---|")
for dim in ["vs_mean"] + DIM_KEYS:
    ranked = []
    for col in ["flow_warp_error", "mag_mean", "mag_std", "static_ratio", "normalized"]:
        if dim in spearman_results[col]:
            rho = spearman_results[col][dim][0]
            rho_a = align_rho(col, rho)
            ranked.append((col, rho_a))
    ranked.sort(key=lambda x: abs(x[1]), reverse=True)
    if ranked:
        md.append(f"| {dim} | `{ranked[0][0]}` | **{ranked[0][1]:+.3f}** | `{ranked[1][0]}` {ranked[1][1]:+.3f} |")
md.append("")

md.append("## 3. Verdict 分桶下 T1.2 指标均值\n")
md.append("| bucket | n | vs_mean | flow_warp_error ↓ | mag_mean | static_ratio | normalized ↑ |")
md.append("|---|---:|---:|---:|---:|---:|---:|")
for b in ("bad", "usable", "good"):
    if not buckets[b]: continue
    vs_m_b = np.mean([r["vs_mean"] for r in buckets[b]])
    fwe_b = np.mean([r["flow_warp_error"] for r in buckets[b]])
    mag_b = np.mean([r["mag_mean"] for r in buckets[b]])
    stat_b = np.mean([r["static_ratio"] for r in buckets[b]])
    norm_b = np.mean([r["normalized"] for r in buckets[b]])
    md.append(f"| {b} ({t_low:.2f}/{t_high:.2f}) | {len(buckets[b])} | {vs_m_b:.3f} | {fwe_b:.4f} | {mag_b:.4f} | {stat_b:.4f} | {norm_b:.4f} |")

# gap analysis
fwe_bad = np.mean([r["flow_warp_error"] for r in buckets["bad"]]) if buckets["bad"] else 0
fwe_good = np.mean([r["flow_warp_error"] for r in buckets["good"]]) if buckets["good"] else 0
vs_bad = np.mean([r["vs_mean"] for r in buckets["bad"]]) if buckets["bad"] else 0
vs_good = np.mean([r["vs_mean"] for r in buckets["good"]]) if buckets["good"] else 0
md.append("")
md.append(f"> **Gap**: VideoScore good-bad = {vs_good - vs_bad:+.3f}；T1.2 flow_warp_error bad-good = {fwe_bad - fwe_good:+.4f} (方向对则应为正)")
md.append("")

md.append("## 4. 漏判 / 误报 Case\n")
md.append(f"thresholds: fwe_lo={fwe_lo:.4f}, fwe_hi={fwe_hi:.4f}, vs_lo={vs_lo:.3f}, vs_hi={vs_hi:.3f}")
md.append("")
md.append(f"### 4a. 漏判 — T1.2 认为时序好 (flow_warp_error ≤ {fwe_lo:.4f}) 但 VideoScore 判差 (vs_mean ≤ {vs_lo:.3f})")
md.append(f"n = **{len(false_neg)}**")
md.append("")
md.append("| clip_id | flow_warp_error | vs_mean | human_sum | T1.2 norm | prompt |")
md.append("|---|---:|---:|---:|---:|---|")
for r in sorted(false_neg, key=lambda x: x["flow_warp_error"]):
    md.append(f"| `{r['clip_id']}` | {r['flow_warp_error']:.4f} | {r['vs_mean']:.3f} | {r['human_sum']} | {r['normalized']:.3f} | {r['prompt'][:55]} |")
if not false_neg:
    md.append("| （无） | — | — | — | — | — |")

md.append("")
md.append(f"### 4b. 误报 — T1.2 认为时序差 (flow_warp_error ≥ {fwe_hi:.4f}) 但 VideoScore 判好 (vs_mean ≥ {vs_hi:.3f})")
md.append(f"n = **{len(false_pos)}**")
md.append("")
md.append("| clip_id | flow_warp_error | vs_mean | human_sum | T1.2 norm | prompt |")
md.append("|---|---:|---:|---:|---:|---|")
for r in sorted(false_pos, key=lambda x: -x["flow_warp_error"]):
    md.append(f"| `{r['clip_id']}` | {r['flow_warp_error']:.4f} | {r['vs_mean']:.3f} | {r['human_sum']} | {r['normalized']:.3f} | {r['prompt'][:55]} |")
if not false_pos:
    md.append("| （无） | — | — | — | — | — |")

md.append("")
md.append("## 5. 运动幅度分组：static_ratio 低 vs 高\n")
md.append(f"| 分组 | n | flow_warp_error | vs_mean | Spearman (fwe vs vs_mean, aligned) |")
md.append(f"|---|---:|---:|---:|---:|")
for grp_name, grp_rows in [("static_ratio < 0.5", static_lo), ("static_ratio >= 0.5", static_hi)]:
    if len(grp_rows) < 3:
        continue
    fwe_g = np.array([r["flow_warp_error"] for r in grp_rows])
    vs_g = np.array([r["vs_mean"] for r in grp_rows])
    rho_g, _ = spearmanr(fwe_g, vs_g)
    rho_a = -rho_g  # align
    md.append(f"| {grp_name} | {len(grp_rows)} | {np.mean(fwe_g):.4f} | {np.mean(vs_g):.3f} | {rho_a:+.3f} |")
md.append("")
md.append("> 如果低 static_ratio 组 Spearman 显著更高，说明 T1.2 在**有运动**的视频上更可靠；如果高组更高，说明在**准静态**视频上 flow_warp_error 反而能捕捉到微抖动。")

md.append("")
md.append("## 6. Top-5 flow_warp_error (最好 / 最差)\n")
md.append("| rank | clip_id | flow_warp_error | vs_mean | human_sum | T1.2 norm | prompt |")
md.append("|---|---|---:|---:|---:|---:|---|")
sorted_fwe = sorted(rows, key=lambda x: x["flow_warp_error"])
md.append("| best 1 | " + " | ".join([f"`{sorted_fwe[0]['clip_id']}`", f"{sorted_fwe[0]['flow_warp_error']:.4f}", f"{sorted_fwe[0]['vs_mean']:.3f}", f"{sorted_fwe[0]['human_sum']}", f"{sorted_fwe[0]['normalized']:.3f}", sorted_fwe[0]['prompt'][:50]]) + " |")
md.append("| best 2 | " + " | ".join([f"`{sorted_fwe[1]['clip_id']}`", f"{sorted_fwe[1]['flow_warp_error']:.4f}", f"{sorted_fwe[1]['vs_mean']:.3f}", f"{sorted_fwe[1]['human_sum']}", f"{sorted_fwe[1]['normalized']:.3f}", sorted_fwe[1]['prompt'][:50]]) + " |")
md.append("| ... | | | | | | |")
md.append("| worst 2 | " + " | ".join([f"`{sorted_fwe[-2]['clip_id']}`", f"{sorted_fwe[-2]['flow_warp_error']:.4f}", f"{sorted_fwe[-2]['vs_mean']:.3f}", f"{sorted_fwe[-2]['human_sum']}", f"{sorted_fwe[-2]['normalized']:.3f}", sorted_fwe[-2]['prompt'][:50]]) + " |")
md.append("| worst 1 | " + " | ".join([f"`{sorted_fwe[-1]['clip_id']}`", f"{sorted_fwe[-1]['flow_warp_error']:.4f}", f"{sorted_fwe[-1]['vs_mean']:.3f}", f"{sorted_fwe[-1]['human_sum']}", f"{sorted_fwe[-1]['normalized']:.3f}", sorted_fwe[-1]['prompt'][:50]]) + " |")

# ——— 写 JSON ———
json_out = {
    "generated_at": "2026-12-22",
    "source": "p1_scores.json (3080Ti), videoscore_all60.json",
    "n_clips": len(rows),
    "direction_note": "flow_warp_error/mag_std are lower_is_better; mag_mean/static_ratio direction varies",
    "distribution": dist,
    "spearman": spearman_results,
    "buckets": {b: {"n": len(buckets[b]),
                    "vs_mean_mean": float(np.mean([r["vs_mean"] for r in buckets[b]])) if buckets[b] else None,
                    "flow_warp_error_mean": float(np.mean([r["flow_warp_error"] for r in buckets[b]])) if buckets[b] else None,
                    "mag_mean_mean": float(np.mean([r["mag_mean"] for r in buckets[b]])) if buckets[b] else None}
                for b in ("bad", "usable", "good")},
    "false_neg": [{"clip_id": r["clip_id"], "flow_warp_error": r["flow_warp_error"],
                   "vs_mean": r["vs_mean"], "human_sum": r["human_sum"], "prompt": r["prompt"]} for r in false_neg],
    "false_pos": [{"clip_id": r["clip_id"], "flow_warp_error": r["flow_warp_error"],
                   "vs_mean": r["vs_mean"], "human_sum": r["human_sum"], "prompt": r["prompt"]} for r in false_pos],
    "static_ratio_split": {
        "static_ratio<0.5": {"n": len(static_lo)},
        "static_ratio>=0.5": {"n": len(static_hi)},
    },
}
json_path = REPORTS / "t12_profile.json"
json_path.write_text(json.dumps(json_out, indent=2, ensure_ascii=False))

md_path = REPORTS / "t12_profile.md"
md_path.write_text("\n".join(md))

print(f"\n[OK] {md_path} ({md_path.stat().st_size} bytes)")
print(f"     {json_path}")
print(f"\n漏判 n={len(false_neg)}, 误报 n={len(false_pos)}")
print(f"VideoScore good vs bad gap = {vs_good - vs_bad:+.3f}")
print(f"T1.2 fwe bad vs good gap   = {fwe_bad - fwe_good:+.4f} (方向对则应为正)")
