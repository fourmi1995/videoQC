#!/usr/bin/env python3
"""A'：P1 decision 重构 — 按 T1.2 画像 + GBDT 结论设权重，本地 CPU 重算。

消费：
  - results/reports/p1_scores.json (3080Ti 已跑完，60 clips)
  - results/videoscore_all60.json (人工对齐基准)
  - data/processed/clips.jsonl (human_sum 真值)

产出：
  - results/reports/p1_decision_v2.md (新旧 decision Spearman 对比)

**关键改动**（t12_profile + gbdt_p1 结论驱动）：
  1. T1.2_flow_warp_error 主权重 (ρ=+0.605 vs_mean, TC 上 +0.721)
  2. T1.2 normalized ≈ raw 单调变换 → 两者等价，保留 normalized 方便 clip
  3. T2.1 次强 (ρ=+0.538)
  4. DD target 发现 T1.2 vs DD = -0.461 (方向反), mag_mean vs DD = +0.637
     → 但我们只有 9 个 normalized 特征没有独立 mag_mean normalized
     → 简化：保持 T1.2 权重低一点 + T2.1 平衡 + T1.1/T1.3/T1.4 辅助
  5. T3.2/T3.1 语义弱 (ρ=+0.219/+0.147) → 权重最低
  6. GBDT 没赢单一 T1.2 → 不如 hand-tuned 权重来得透明
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "results" / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

# ——— 从 metrics.yaml v0.6 读 decision 权重（与 pipeline.score_video 同源）———
import yaml
with open(ROOT / "configs" / "metrics.yaml") as _f:
    _cfg = yaml.safe_load(_f)
WEIGHTS_V2 = _cfg.get("heuristic_weights") or {}
DEC_CFG = _cfg.get("decision") or {}
ACCEPT_T = float(DEC_CFG.get("accept_threshold", 0.70))
RETRY_T = float(DEC_CFG.get("retry_threshold", 0.40))

# 等权 baseline（对照）
WEIGHTS_UNIFORM = {k: 1.0 for k in WEIGHTS_V2}

# ——— 加载 ———
p1 = json.loads((ROOT / "results" / "reports" / "p1_scores.json").read_text())
vs = json.loads((ROOT / "results" / "videoscore_all60.json").read_text())

p1_by_id = {c["clip"]["clip_id"]: c["report"]["dimensions"] for c in p1["clips"]}
vs_by_id = {r["clip_id"]: r for r in vs["results"] if "error" not in r}

# human_sum
human_all = {}
for line in (ROOT / "data" / "processed" / "clips.jsonl").read_text().splitlines():
    line = line.strip()
    if not line: continue
    obj = json.loads(line)
    if "_note" in obj: continue
    human_all[obj["clip_id"]] = sum(obj.get("human_scores", {}).values())

common = sorted(set(p1_by_id.keys()) & set(vs_by_id.keys()))

# ——— 方案 A' 权重（按 t12_profile + gbdt_p1 校准）———
# 注意：方向统一 normalized 是 higher_is_better（schema.normalize 已处理）
# 单一最强 T1.2 ρ=+0.605 → 主权重
# T2.1 ρ=+0.538 → 次权重
# T1.1/T1.3/T1.4 ρ=+0.432/+0.512/+0.367 → 辅助
# T3.2/T3.1 ρ=+0.219/+0.147 → 低权重
# T4.1/T4.2 方向存疑 → 暂不纳入（之前发现 Spearman 方向反）
WEIGHTS_V2 = {
    "T1.2_flow_warp_error": 4.0,    # 主信号 (ρ=+0.605 vs_mean, TC 上 +0.721)
    "T2.1_frame_frame_similarity": 2.5,  # 次强 (ρ=+0.538)
    "T1.3_temporal_jitter": 1.5,        # 时序辅助 (ρ=+0.512)
    "T1.1_frame_ssim": 1.2,             # 时序辅助 (ρ=+0.432)
    "T1.4_flicker": 1.0,                # 时序辅助 (ρ=+0.367)
    "T3.2_vlm_rubric": 0.5,             # 语义弱 (ρ=+0.219)
    "T3.1_clip_i": 0.3,                 # 语义最弱 (ρ=+0.147)
}

# 等权 baseline（对照）
WEIGHTS_UNIFORM = {k: 1.0 for k in WEIGHTS_V2}


def weighted_decision(dims: dict, weights: dict) -> tuple[float | None, dict]:
    """按权重聚合成 0–1 score，同时返回各维度贡献。"""
    num = 0.0
    den = 0.0
    contrib = {}
    for name, w in weights.items():
        if w <= 0: continue
        d = dims.get(name, {})
        nv = d.get("normalized") if isinstance(d, dict) else getattr(d, "normalized", None)
        if nv is None: continue
        num += float(w) * float(nv)
        den += float(w)
        contrib[name] = float(w) * float(nv)
    score = round(num / den, 4) if den > 0 else None
    return score, contrib


# ——— 计算三种 decision ———
results = []
for cid in common:
    dims = p1_by_id[cid]
    vs_r = vs_by_id[cid]
    hs = human_all.get(cid, 0)

    score_v2, contrib_v2 = weighted_decision(dims, WEIGHTS_V2)
    score_uni, _ = weighted_decision(dims, WEIGHTS_UNIFORM)

    results.append({
        "clip_id": cid,
        "vs_mean": vs_r["mean"],
        "human_sum": hs,
        "p1_score_v2": score_v2,
        "p1_score_uniform": score_uni,
        "contrib_v2": contrib_v2,
        "prompt": vs_r.get("prompt", ""),
    })

# ——— Spearman 对比 ———
valid_v2 = [r for r in results if r["p1_score_v2"] is not None]
valid_uni = [r for r in results if r["p1_score_uniform"] is not None]

def compute_spearman(valid, score_key, target_key):
    xs = [r[score_key] for r in valid]
    ys = [r[target_key] for r in valid]
    rho, p = spearmanr(xs, ys)
    return float(rho), float(p), len(valid)

rho_v2_vs, p_v2_vs, n_v2_vs = compute_spearman(valid_v2, "p1_score_v2", "vs_mean")
rho_v2_hs, p_v2_hs, n_v2_hs = compute_spearman(valid_v2, "p1_score_v2", "human_sum")
rho_uni_vs, p_uni_vs, n_uni_vs = compute_spearman(valid_uni, "p1_score_uniform", "vs_mean")

# 单一 T1.2 全样本 baseline
t12_norm = [p1_by_id[cid]["T1.2_flow_warp_error"]["normalized"] for cid in common
            if p1_by_id[cid].get("T1.2_flow_warp_error", {}).get("normalized") is not None]
vs_m_vals = [vs_by_id[cid]["mean"] for cid in common
             if p1_by_id[cid].get("T1.2_flow_warp_error", {}).get("normalized") is not None]
rho_single_t12, _ = spearmanr(t12_norm, vs_m_vals)

# ——— Verdict 分桶对比 ———
t_low = np.percentile([r["vs_mean"] for r in results], 30)
t_high = np.percentile([r["vs_mean"] for r in results], 70)
vs_buckets = {"bad": [], "good": []}
for r in results:
    if r["vs_mean"] <= t_low: vs_buckets["bad"].append(r)
    elif r["vs_mean"] >= t_high: vs_buckets["good"].append(r)

v2_bad = np.mean([r["p1_score_v2"] for r in vs_buckets["bad"] if r["p1_score_v2"] is not None])
v2_good = np.mean([r["p1_score_v2"] for r in vs_buckets["good"] if r["p1_score_v2"] is not None])
uni_bad = np.mean([r["p1_score_uniform"] for r in vs_buckets["bad"] if r["p1_score_uniform"] is not None])
uni_good = np.mean([r["p1_score_uniform"] for r in vs_buckets["good"] if r["p1_score_uniform"] is not None])

# ——— Markdown ———
md = ["# P1 decision v2（按 T1.2 画像加权）— 本地 CPU 重算\n"]
md.append(f"- **数据源**: `results/reports/p1_scores.json` (3080Ti 已跑, 60 clips); 本地纯 CPU 重算")
md.append(f"- **权重**: T1.2=4.0 / T2.1=2.5 / T1.3=1.5 / T1.1=1.2 / T1.4=1.0 / T3.2=0.5 / T3.1=0.3")
md.append(f"- **排除**: T4.1/T4.2（之前发现 Spearman 方向存疑）")
md.append(f"- **对比**: v2 加权 vs 等权 vs 单一 T1.2")
md.append("")

md.append("## 权重依据（t12_profile + gbdt_p1 校准）\n")
md.append("| 维度 | 权重 | 依据 (vs_mean Spearman aligned) |")
md.append("|---|---:|---|")
md.append(f"| T1.2_flow_warp_error | **4.0** | t12_profile ρ=+0.605 (最强单一, TC 上 +0.721) |")
md.append(f"| T2.1_frame_frame_similarity | 2.5 | gbdt_p1 ρ=+0.538 (次强) |")
md.append(f"| T1.3_temporal_jitter | 1.5 | gbdt_p1 ρ=+0.512 (时序辅助) |")
md.append(f"| T1.1_frame_ssim | 1.2 | gbdt_p1 ρ=+0.432 (时序辅助) |")
md.append(f"| T1.4_flicker | 1.0 | gbdt_p1 ρ=+0.367 (时序辅助) |")
md.append(f"| T3.2_vlm_rubric | 0.5 | gbdt_p1 ρ=+0.219 (语义弱) |")
md.append(f"| T3.1_clip_i | 0.3 | gbdt_p1 ρ=+0.147 (语义最弱) |")
md.append("")

md.append("## Spearman 对比（vs VideoScore mean / human_sum）\n")
md.append("| decision | n | ρ vs VideoScore mean | ρ vs human_sum |")
md.append("|---|---:|---:|---:|")
md.append(f"| **单一 T1.2 normalized** | {len(t12_norm)} | **{rho_single_t12:+.3f}** | — |")
md.append(f"| 等权 7 维 | {n_uni_vs} | {rho_uni_vs:+.3f} | — |")
md.append(f"| **v2 加权 (hand-tuned)** | **{n_v2_vs}** | **{rho_v2_vs:+.3f}** | **{rho_v2_hs:+.3f}** |")
md.append("")
md.append(f"> **增益**: v2 vs 单一 T1.2 = **{rho_v2_vs - rho_single_t12:+.3f}**")
md.append(f"> **增益**: v2 vs 等权 = **{rho_v2_vs - rho_uni_vs:+.3f}**")
md.append("")

# verdict gap
md.append("## Verdict 分桶 gap (VideoScore mean bad vs good)\n")
md.append(f"| decision | bad mean | good mean | gap (good-bad) |")
md.append(f"|---|---:|---:|---:|")
md.append(f"| v2 加权 | {v2_bad:.4f} | {v2_good:.4f} | **{v2_good - v2_bad:+.4f}** |")
md.append(f"| 等权 | {uni_bad:.4f} | {uni_good:.4f} | {uni_good - uni_bad:+.4f} |")
md.append("")

# Top-5 贡献分解
md.append("## Top-5 v2 加权贡献分解\n")
md.append("| clip_id | v2 score | vs_mean | top-3 contrib | prompt |")
md.append("|---|---:|---:|---|---|")
for r in sorted(results, key=lambda x: x["p1_score_v2"] if x["p1_score_v2"] is not None else -1, reverse=True)[:5]:
    top3 = sorted(r["contrib_v2"].items(), key=lambda x: x[1], reverse=True)[:3]
    top3_str = ", ".join(f"{k.split('_')[-1]}={v:.3f}" for k, v in top3)
    md.append(f"| `{r['clip_id']}` | {r['p1_score_v2']:.3f} | {r['vs_mean']:.3f} | {top3_str} | {r['prompt'][:45]} |")
md.append("")
for r in sorted(results, key=lambda x: x["p1_score_v2"] if x["p1_score_v2"] is not None else 1)[:5]:
    top3 = sorted(r["contrib_v2"].items(), key=lambda x: x[1], reverse=True)[:3]
    top3_str = ", ".join(f"{k.split('_')[-1]}={v:.3f}" for k, v in top3)
    md.append(f"| `{r['clip_id']}` | {r['p1_score_v2']:.3f} | {r['vs_mean']:.3f} | {top3_str} | {r['prompt'][:45]} |")

md.append("")
md.append("## 冲突 clip（v2 与 VideoScore 严重背离）\n")
md.append("| clip_id | v2 score | vs_mean | human_sum | prompt |")
md.append("|---|---:|---:|---:|---|")
# 按 |v2_score - vs_mean_norm| 找背离（先把 vs_mean norm 到 0-1）
vs_arr = np.array([r["vs_mean"] for r in results])
vs_lo, vs_hi = float(np.min(vs_arr)), float(np.max(vs_arr))
for r in results:
    vs_norm = (r["vs_mean"] - vs_lo) / (vs_hi - vs_lo)
    r["vs_norm_01"] = vs_norm
for r in sorted(results, key=lambda x: abs(x["p1_score_v2"] - x["vs_norm_01"]), reverse=True)[:5]:
    md.append(f"| `{r['clip_id']}` | {r['p1_score_v2']:.3f} | {r['vs_mean']:.3f} | {r['human_sum']} | {r['prompt'][:45]} |")

md_path = REPORTS / "p1_decision_v2.md"
md_path.write_text("\n".join(md))
print(f"[OK] {md_path} ({md_path.stat().st_size} bytes)")
print(f"\n=== Spearman 对比 ===")
print(f"单一 T1.2 normalized:    {rho_single_t12:+.3f}")
print(f"等权 7 维:              {rho_uni_vs:+.3f}")
print(f"v2 加权 hand-tuned:     {rho_v2_vs:+.3f}")
print(f"v2 vs 单一增益:         {rho_v2_vs - rho_single_t12:+.3f}")
print(f"\n=== Verdict gap ===")
print(f"v2 bad={v2_bad:.4f}, good={v2_good:.4f}, gap={v2_good-v2_bad:+.4f}")
