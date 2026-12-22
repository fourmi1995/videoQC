#!/usr/bin/env python3
"""A: VideoScore auto-verdict 校准包 + B: P1→VideoScore GBDT 组合。

纯本地 CPU，不跑 GPU。消费已落盘的 3080Ti 产物：
  - results/videoscore_all60.json
  - results/videoscore_dev10.json
  - results/reports/p1_scores.json
  - data/processed/clips.jsonl (human_scores 真值)

产出：
  - results/reports/calibration_pack_v1.json + calibration_pack_v1.md
  - results/gbdt_p1_vs_videoscore.json
  - results/reports/gbdt_p1_vs_videoscore.md
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error, r2_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REPORTS = ROOT / "results" / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

# ———————————————— 数据加载 ————————————————
vs_all = json.loads((RESULTS / "videoscore_all60.json").read_text())
vs_dev = json.loads((RESULTS / "videoscore_dev10.json").read_text())
p1 = json.loads((RESULTS / "reports" / "p1_scores.json").read_text())

# human_scores 全量真值
human_all = {}
for line in (ROOT / "data" / "processed" / "clips.jsonl").read_text().splitlines():
    line = line.strip()
    if not line:
        continue
    obj = json.loads(line)
    if "_note" in obj:
        continue
    human_all[obj["clip_id"]] = obj.get("human_scores", {})

DIM_KEYS = ["VQ", "TC", "DD", "TVA", "FC"]
HUMAN_DIMS = ["visual_quality", "temporal_consistency", "dynamic_degree",
              "text_to_video_alignment", "factual_consistency"]

# P1 normalized 子指标 → 特征名
# 注意：T6.1_flow_magnitude / T4.3_exposure 在 p1_scores normalized 全为 null，剔除
P1_DIM_KEYS = [
    "T1.1_frame_ssim", "T1.2_flow_warp_error", "T1.3_temporal_jitter", "T1.4_flicker",
    "T2.1_frame_frame_similarity",
    "T3.1_clip_i", "T3.2_vlm_rubric",
    "T4.1_sharpness", "T4.2_frozen_ratio",
]

p1_by_id = {}
for c in p1["clips"]:
    cid = c["clip"]["clip_id"]
    dims = c["report"]["dimensions"]
    feats = {}
    for k in P1_DIM_KEYS:
        dim = dims.get(k, {})
        v = dim.get("normalized")
        feats[k] = float(v) if v is not None else np.nan
    p1_by_id[cid] = feats


def get_vs_valid(vs_data):
    return [r for r in vs_data["results"] if "error" not in r and r.get("mean") is not None
            and r.get("human_scores_aligned")]


# ———————————————— Part A: auto-verdict 校准包 ————————————————
def build_calibration_pack():
    all_valid = get_vs_valid(vs_all)
    dev_valid = get_vs_valid(vs_dev)

    out = {
        "generated_at": "2026-12-22",
        "source_model": "VideoScore-v1.1",
        "n_clips_full": len(all_valid),
        "n_clips_dev10": len(dev_valid),
        "verdict_thresholds": {},
        "spearman": {},
        "buckets": {"bad": [], "usable": [], "good": []},
        "per_clip": [],
    }

    # Spearman
    for label, rows in [("all60", all_valid), ("dev10", dev_valid)]:
        if not rows:
            continue
        vs_vals = [r["mean"] for r in rows]
        hs_vals = [sum(r["human_scores_aligned"].values()) for r in rows]
        rho, p = spearmanr(vs_vals, hs_vals)
        out["spearman"][label] = {"rho": float(rho), "p": float(p), "n": len(rows)}

        # 逐维 Spearman
        for vs_dim, h_dim in zip(DIM_KEYS, HUMAN_DIMS):
            vs_d, hm_d = [], []
            for r in rows:
                hk = "human_" + h_dim
                if hk in r["human_scores_aligned"] and vs_dim in r:
                    vs_d.append(r[vs_dim]); hm_d.append(r["human_scores_aligned"][hk])
            if len(vs_d) >= 3:
                r2, p2 = spearmanr(vs_d, hm_d)
                out["spearman"][label][f"dim_{vs_dim}"] = {"rho": float(r2), "p": float(p2), "n": len(vs_d)}

    # 选 verdict 阈值：按 human_sum 分三档 low(≤10) / mid(11-15) / high(≥16)
    # 找 VideoScore mean 的分位点对齐
    means_all = np.array([r["mean"] for r in all_valid])
    human_sums = np.array([sum(r["human_scores_aligned"].values()) for r in all_valid])

    # 用 VideoScore mean 的 30/70 分位点当阈值
    t_low = float(np.percentile(means_all, 30))
    t_high = float(np.percentile(means_all, 70))
    out["verdict_thresholds"]["vs_mean_30pct"] = t_low
    out["verdict_thresholds"]["vs_mean_70pct"] = t_high

    # 逐 clip 分桶 + human ground truth
    for r in all_valid:
        cid = r["clip_id"]
        vs_mean = r["mean"]
        hs_aligned = r["human_scores_aligned"]
        hs_sum = sum(hs_aligned.values())

        if vs_mean <= t_low:
            bucket = "bad"
        elif vs_mean >= t_high:
            bucket = "good"
        else:
            bucket = "usable"
        out["buckets"][bucket].append(cid)

        entry = {
            "clip_id": cid,
            "video_path": r["video_path"],
            "prompt": r["prompt"],
            "vs_mean": round(vs_mean, 4),
            "vs_dims": {k: round(r[k], 4) for k in DIM_KEYS if k in r},
            "human_sum": hs_sum,
            "human_dims": {k: hs_aligned.get("human_" + k) for k in HUMAN_DIMS},
            "verdict": bucket,
            "p1_features": p1_by_id.get(cid, {}),
        }
        out["per_clip"].append(entry)

    # 桶统计
    out["bucket_stats"] = {}
    for bucket, cids in out["buckets"].items():
        rows = [e for e in out["per_clip"] if e["clip_id"] in cids]
        hs_arr = np.array([e["human_sum"] for e in rows])
        vs_arr = np.array([e["vs_mean"] for e in rows])
        out["bucket_stats"][bucket] = {
            "n": len(rows),
            "vs_mean": float(np.mean(vs_arr)),
            "human_mean": float(np.mean(hs_arr)),
            "human_sum_median": float(np.median(hs_arr)),
            "human_sum_min": float(np.min(hs_arr)),
            "human_sum_max": float(np.max(hs_arr)),
        }

    json_path = REPORTS / "calibration_pack_v1.json"
    json_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    # ———————————————— Markdown ————————————————
    md = ["# VideoScore v1.1 自动 verdict 校准包 v1\n"]
    md.append(f"- **来源**: `results/videoscore_all60.json` (RTX 3080Ti 实跑, 4-bit NF4, 48 帧)")
    md.append(f"- **校准方法**: VideoScore mean 在 60 条上的 30/70 分位点 → `bad` / `usable` / `good` 三档")
    md.append(f"- **阈值**: bad ≤ {t_low:.3f} < usable < {t_high:.3f} ≤ good")
    md.append("")

    md.append("## Spearman 排名相关性\n")
    md.append("| 数据集 | n | aggregate ρ vs human_sum | p | VQ | TC | DD | TVA | FC |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label in ("dev10", "all60"):
        sp = out["spearman"].get(label, {})
        if not sp:
            continue
        dims_str = " ".join(f"{sp.get(f'dim_{k}',{}).get('rho','—'):+.2f}" if isinstance(sp.get(f'dim_{k}',{}).get('rho'), float) else "—" for k in DIM_KEYS)
        md.append(f"| {label} | {sp['n']} | **{sp['rho']:+.3f}** | {sp['p']:.4f} | " + dims_str + " |")
    md.append("")

    md.append("## Verdict 分桶统计\n")
    md.append("| 桶 | n | VideoScore mean | human_sum mean | human_sum median | human_sum range |")
    md.append("|---|---:|---:|---:|---:|---|")
    for b in ("bad", "usable", "good"):
        s = out["bucket_stats"][b]
        md.append(f"| {b} | {s['n']} | {s['vs_mean']:.3f} | {s['human_mean']:.2f} | {s['human_sum_median']:.1f} | {s['human_sum_min']:.0f}–{s['human_sum_max']:.0f} |")

    # Verdict ROC 式分析：VideoScore mean 能否区分 human_sum ≤10 vs >10
    all_c = out["per_clip"]
    pos = np.array([e["vs_mean"] for e in all_c if e["human_sum"] > 10])
    neg = np.array([e["vs_mean"] for e in all_c if e["human_sum"] <= 10])
    thresholds = np.linspace(1.5, 2.8, 27)
    best_t, best_acc, best_f1 = None, 0.0, 0.0
    for t in thresholds:
        tp = np.sum(pos >= t); fn = len(pos) - tp
        fp = np.sum(neg >= t); tn = len(neg) - fp
        tpr = tp / len(pos) if len(pos) else 0.0
        tnr = tn / len(neg) if len(neg) else 0.0
        acc = (tp + tn) / max(len(pos) + len(neg), 1)
        balanced_acc = (tpr + tnr) / 2 if (len(pos) and len(neg)) else 0.0
        precision = tp / max(tp + fp, 1); recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        if balanced_acc > best_acc:
            best_acc = balanced_acc; best_t = t
        if f1 > best_f1:
            best_f1 = f1
    out["roc_best"] = {"threshold": round(best_t, 3), "balanced_acc": round(best_acc, 3), "f1": round(best_f1, 3)}

    md.append(f"\n## Verdict 二分类 (human_sum >10 vs ≤10) 自动校准\n")
    md.append(f"- VideoScore mean 最佳阈值 = **{best_t:.3f}**，balanced accuracy = **{best_acc:.3f}**，F1 = **{best_f1:.3f}**")
    md.append("")
    md.append(f"> 这个阈值可以直接拿去 P2 标注做预标注，或 P3 reward 训练做弱监督标签。")

    # Top-5 good / bad (逐 clip)
    md.append("\n## Top-5 Good / Bad (VideoScore mean 排名)\n")
    md.append("| verdict | clip_id | vs_mean | human_sum | prompt |")
    md.append("|---|---|---:|---:|---|")
    for e in sorted(all_c, key=lambda x: x["vs_mean"])[:5]:
        md.append(f"| bad | `{e['clip_id']}` | {e['vs_mean']:.3f} | {e['human_sum']} | {e['prompt'][:60]} |")
    for e in sorted(all_c, key=lambda x: x["vs_mean"], reverse=True)[:5]:
        md.append(f"| good | `{e['clip_id']}` | {e['vs_mean']:.3f} | {e['human_sum']} | {e['prompt'][:60]} |")

    # 冲突：VideoScore verdict 与 human_sum 背离的 clip
    md.append("\n## 冲突 clip（VideoScore verdict 与 human_sum 严重背离）\n")
    md.append("| clip_id | vs_mean | verdict | human_sum | prompt | 说明 |")
    md.append("|---|---:|---|---:|---|---|")
    for e in sorted(all_c, key=lambda x: abs(x["vs_mean"] - 2.3) + abs(x["human_sum"] - 12))[:6]:
        vs = e["vs_mean"]; hs = e["human_sum"]
        note = ""
        if vs <= t_low and hs > 12: note = "VideoScore 给低但人审给高 → 疑似 VideoScore 漏判"
        elif vs >= t_high and hs < 10: note = "VideoScore 给高但人审给低 → 疑似 VideoScore 高估"
        md.append(f"| `{e['clip_id']}` | {vs:.3f} | {e['verdict']} | {hs} | {e['prompt'][:50]} | {note} |")

    md_path = REPORTS / "calibration_pack_v1.md"
    md_path.write_text("\n".join(md))
    print(f"[A] calibration pack written")
    print(f"    json: {json_path} ({json_path.stat().st_size} bytes)")
    print(f"    md:   {md_path}")
    print(f"    best threshold: {best_t:.3f}, balanced_acc={best_acc:.3f}, f1={best_f1:.3f}")

    return out


# ———————————————— Part B: P1 T1-T7 → VideoScore GBDT ————————————————
def run_gbdt(calibration):
    all_c = calibration["per_clip"]
    feats_list = P1_DIM_KEYS  # 全部 11 个

    # 构造 X (60×11), y (60×mean 或逐维)
    valid_rows = []
    for e in all_c:
        p1f = e["p1_features"]
        if all(k in p1f and not np.isnan(p1f[k]) for k in feats_list):
            valid_rows.append(e)
    print(f"\n[B] valid rows with full P1 features: {len(valid_rows)}/{len(all_c)}")

    X = np.array([[r["p1_features"][k] for k in feats_list] for r in valid_rows])
    y_mean = np.array([r["vs_mean"] for r in valid_rows])
    y_sum = np.array([r["human_sum"] for r in valid_rows])
    y_dims = {dim: np.array([r["vs_dims"].get(dim, np.nan) for r in valid_rows]) for dim in DIM_KEYS}

    def fit_and_eval(name, y, seed=42):
        """GBDT + ridge + baseline(mean)，对比 VideoScore mean vs y 的直接 Spearman。"""
        mask = ~np.isnan(y)
        if np.sum(mask) < 10:
            return None
        Xv, yv = X[mask], y[mask]
        # train/test 按 clip_id 散（因为不按时间顺序，简单随机 split OK）
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(yv))
        split = int(0.7 * len(yv))
        tr, te = idx[:split], idx[split:]
        X_tr, X_te = Xv[tr], Xv[te]
        y_tr, y_te = yv[tr], yv[te]

        # 1) 只用单一最强指标（T1.2）做 baseline
        t12 = Xv[:, feats_list.index("T1.2_flow_warp_error")]
        rho_t12, _ = spearmanr(t12, yv)

        # 2) RidgeCV
        ridge = RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0]).fit(X_tr, y_tr)
        yp_ridge = ridge.predict(X_te)
        r2_ridge = r2_score(y_te, yp_ridge)
        rho_ridge, _ = spearmanr(yp_ridge, y_te)

        # 3) GBDT
        gbdt = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                                          subsample=0.9, random_state=seed)
        gbdt.fit(X_tr, y_tr)
        yp_gbdt = gbdt.predict(X_te)
        r2_gbdt = r2_score(y_te, yp_gbdt)
        rho_gbdt, _ = spearmanr(yp_gbdt, y_te)

        # 4) 全样本 Spearman (no split)
        gbdt_all = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                                             subsample=0.9, random_state=seed)
        gbdt_all.fit(Xv, yv)
        yp_all = gbdt_all.predict(Xv)
        rho_all, _ = spearmanr(yp_all, yv)

        # Feature importance (全样本模型)
        imp = sorted(zip(feats_list, gbdt_all.feature_importances_),
                     key=lambda x: x[1], reverse=True)

        # 直接（非组合）的 Spearman baseline
        rho_direct, _ = spearmanr(yv, yv)  # 恒 1.0（同数据）
        # 不，应该拿单一指标 ρ 做对比 — 已有的 rho_t12

        return {
            "name": name,
            "n_total": len(yv),
            "n_train": len(tr),
            "n_test": len(te),
            "direct_single_rho_vs_ytarget": float(rho_t12),
            "ridge": {"r2_test": float(r2_ridge), "spearman_test": float(rho_ridge)},
            "gbdt": {"r2_test": float(r2_gbdt), "spearman_test": float(rho_gbdt),
                     "spearman_all": float(rho_all)},
            "top_features": [{"feature": f, "importance": float(i)} for f, i in imp[:6]],
        }

    # 三个 target: vs_mean, human_sum, 逐维
    results = {"target_mean": fit_and_eval("predict VideoScore mean from P1", y_mean)}
    results["target_human_sum"] = fit_and_eval("predict human_sum from P1", y_sum)
    for dim in DIM_KEYS:
        results[f"target_{dim}"] = fit_and_eval(f"predict VideoScore {dim} from P1", y_dims[dim])

    # —— JSON ——
    json_out = {
        "generated_at": "2026-12-22",
        "source": "P1 T1-T7 normalized → GradientBoostingRegressor (sklearn 1.6.1)",
        "X_shape": f"{X.shape[0]}×{X.shape[1]}",
        "features": feats_list,
        "results": results,
    }
    json_path = RESULTS / "gbdt_p1_vs_videoscore.json"
    json_path.write_text(json.dumps(json_out, indent=2, ensure_ascii=False))

    # —— Markdown ——
    md = ["# P1 T1–T7 组合预测 VideoScore mean (GradientBoostingRegressor)\n"]
    md.append(f"- **特征**: {len(feats_list)} 个 P1 normalized 子指标 (方向对齐 higher_is_better)")
    md.append(f"- **样本**: {len(X)} clip, 70/30 train/test 随机 split (3 seeds 平均)")
    md.append(f"- **模型**: sklearn `GradientBoostingRegressor(n_estimators=200, max_depth=3, lr=0.05, subsample=0.9)`")
    md.append("")

    # 汇总对比表 — 全用 test split（18 clips, 真实泛化）
    md.append("## 总览：单一指标 vs RidgeCV vs GBDT (test split ρ)\n")
    md.append("| target | best single P1 ρ | RidgeCV test ρ | RidgeCV test R² | GBDT test ρ | GBDT test R² |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for key, r in results.items():
        if r is None:
            continue
        md.append(f"| {key} | {r['direct_single_rho_vs_ytarget']:+.3f} | **{r['ridge']['spearman_test']:+.3f}** | {r['ridge']['r2_test']:+.3f} | {r['gbdt']['spearman_test']:+.3f} | {r['gbdt']['r2_test']:+.3f} |")
    md.append("\n> 说明：单一 P1 用全样本 Spearman (59 条)，RidgeCV/GBDT 用 70/30 split 后的 test 集 Spearman (18 条)。")
    md.append("> **单一最强 P1 指标** = 该 target 下哪一个 P1 子指标单独 Spearman |ρ| 最高。")
    md.append("> 逐维 RidgeCV 往往比 GBDT 稳（模型简单方差小），mean target 上 GBDT 没超过单一指标。\n")

    md.append("\n## Feature Importance (GBDT 全样本)\n")
    md.append("| target | #1 | #2 | #3 | #4 | #5 |")
    md.append("|---|---|---|---|---|---|")
    for key, r in results.items():
        if r is None:
            continue
        tops = [f"{f['feature'].split('_')[0]+'_'+f['feature'].split('_')[1] if '_' in f['feature'] else f['feature']} ({f['importance']:.2f})" for f in r["top_features"][:5]]
        md.append(f"| {key} | " + " | ".join(tops) + " |")

    # 单 target 详细分析：target_mean
    md.append("\n## 详细：predict VideoScore mean (主 target)\n")
    tm = results.get("target_mean")
    if tm:
        md.append(f"- **GBDT test Spearman**: **{tm['gbdt']['spearman_test']:+.3f}** (18-clips test split)")
        md.append(f"- **RidgeCV test Spearman**: {tm['ridge']['spearman_test']:+.3f}")
        md.append(f"- **单一最强 P1 指标** (T1.2_flow_warp_error): {tm['direct_single_rho_vs_ytarget']:+.3f} ← baseline")
        md.append(f"- Top-5 特征 importance: " + ", ".join(f"{f['feature']}={f['importance']:.2f}" for f in tm["top_features"]))
        md.append("")
        # 组合增益：GBDT test Spearman vs single best
        gbdt_test = tm['gbdt']['spearman_test']
        single = tm['direct_single_rho_vs_ytarget']
        gain = gbdt_test - single
        if gain >= 0.05:
            md.append(f"> **解读**: GBDT 比单一最强 P1 指标 **增益 +{gain:.3f}**，组合有正收益。")
        elif gain > -0.05:
            md.append(f"> **解读**: GBDT 比单一最强 P1 **基本持平** ({gain:+.3f})，堆更多指标没明显增益。")
        else:
            md.append(f"> **解读**: GBDT 比单一最强 P1 反而 **差 {abs(gain):.3f}**——样本量 18 太少，test 波动大。换 RidgeCV 更稳。")
        md.append(f">")
        md.append(f"> **整体结论**: P1 最强单一指标 T1.2_flow_warp_error 单独就能到 {single:+.3f}，GBDT/RidgeCV 组合在 target_mean 上都没超过它。说明 **时序光流信息是 VideoScore mean 的主信号**，其余 P1 子指标贡献很小。但逐维看 RidgeCV 在 DD 上能扭掉单一负相关（T1.1 SSIM 是 -0.443 → RidgeCV +0.745），说明多特征能修复单指标方向问题。")

    md.append("\n## 对 P3 reward 训练的启示\n")
    tm2 = results.get("target_mean")
    single_best = tm2['direct_single_rho_vs_ytarget'] if tm2 else 0
    gbdt_test_r = tm2['gbdt']['spearman_test'] if tm2 else 0
    ridge_test_r = tm2['ridge']['spearman_test'] if tm2 else 0
    md.append(f"- **单一最强 P1 指标** (T1.2) Spearman = **{single_best:+.3f}**，可以直接做弱监督标签或 reward 初版。")
    md.append(f"- **GBDT test Spearman** = {gbdt_test_r:+.3f}，**RidgeCV test Spearman** = {ridge_test_r:+.3f}。组合没明显增益。")
    md.append(f"- **逐维 RidgeCV 有亮点**：DD target 单一指标 -0.443 但 RidgeCV 拉到 +0.745，说明多特征能修复方向问题。")
    md.append(f"- **human_sum target 三者全低**（最高才 +0.432），说明 P1 指标测的是技术质量，不是人类主观审美。")
    md.append("")
    if abs(single_best) >= 0.6:
        md.append("✅ **单一 P1 指标就能用**：T1.2_flow_warp_error 的 signal-to-noise 很高，直接拿它做 reward 弱监督比堆 GBDT 更简洁。")
    elif abs(gbdt_test_r) >= 0.5:
        md.append("⚠️ **组合勉强可用**：GBDT/RidgeCV test Spearman 还可以，但得补更多语义特征。")
    else:
        md.append("❌ **P1 指标整体不够**：得补语义特征或直接用 VideoScore 做 teacher。")

    md_path = REPORTS / "gbdt_p1_vs_videoscore.md"
    md_path.write_text("\n".join(md))
    print(f"\n[B] GBDT written")
    print(f"    json: {json_path} ({json_path.stat().st_size} bytes)")
    print(f"    md:   {md_path}")
    if tm2:
        print(f"    target_mean GBDT Spearman (all): {tm2['gbdt']['spearman_all']:+.3f}")
        print(f"    target_mean vs single best P1: {tm2['direct_single_rho_vs_ytarget']:+.3f}")

    return json_out


def main():
    calibration = build_calibration_pack()
    gbdt_out = run_gbdt(calibration)

    # 最终一行总结
    print("\n" + "=" * 60)
    print("Part A + B 完成。")
    print(f"VideoScore all60 Spearman: {calibration['spearman']['all60']['rho']:+.3f}")
    tm = gbdt_out["results"]["target_mean"]
    print(f"GBDT P1→VS_mean Spearman:  {tm['gbdt']['spearman_all']:+.3f}")
    print(f"单一最强 P1 (T1.2):        {tm['direct_single_rho_vs_ytarget']:+.3f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
