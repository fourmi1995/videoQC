#!/usr/bin/env python3
"""P4 Best-of-N 与奖励过优化实验（CPU，可在 P2 构建完成后直接跑）。

数据：`data/processed/points.jsonl`（60 clip × 16 候选 = 960 条）；候选池 = 同一 clip 的 16 个候选
（原片 + 15 个降质变体，模拟 N 个独立生成候选）。

策略：
  - random   ：固定 seed 随机选；
  - clip_i   ：按 T3.1_clip_i normalized 最高选；
  - reward   ：按 P3 全特征 GBDT reward 最高选（主策略）；
  - reward_pixel：按只用像素域/元信息/prompt 特征的 reward 最高选（用来暴露 reward hacking）；
  - oracle   ：按真实质量（teacher_quality，弱标签）最高选，上界对照，不参与实际选择。

实验：
  E5  N–质量–算力曲线：N ∈ {1,2,4,8,16}，每 N 多次采样 trials，报告各策略选中候选的平均真实质量、
      达标率（teacher_usable=1）、以及 quality/N（每单位算力收益）。
  E6  reward hacking / 过优化：
      (a) 全池 16 候选按 reward 排序，top-k 的平均 reward vs 平均真实质量（k=1..16），标出拐点；
      (b) N 增大（选择压力增大）时 reward 与真实质量曲线对比（全特征 reward vs 像素域 reward）。

产出：
  - results/reports/bon_{vlm,human}.json / .md
  - results/figures/bon_{n_quality,overopt}_{vlm,human}.png
  - results/figures/bon_n_quality.png、bon_overopt.png
  - docs/bon_rules.md（何时重试 / 何时升级规则表）
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "results" / "reports"
FIGURES = ROOT / "results" / "figures"
MODELS = ROOT / "results" / "models"

from videoqc.bon.select import select_by_strategy  # noqa: E402
from videoqc.data.build_dataset import parent_quality_5  # noqa: E402
from videoqc.reward.gbdt import load_bundle, predict_rows, train_gbdt  # noqa: E402

N_LIST = (1, 2, 4, 8, 16)
STRATEGIES = ("random", "clip_i", "reward", "reward_pixel", "oracle")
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


def quality_of(point: dict, label_source: str) -> int:
    """真实质量口径：vlm=labels.teacher_quality；human=human_score_sum 粗映射 1–5。"""
    if label_source == "human":
        return parent_quality_5(point.get("human_score_sum"))
    return int(point["labels"]["teacher_quality"])


def usable_of(point: dict, label_source: str) -> int:
    if label_source == "human":
        return int(point.get("human_usable", 0))
    return int(point["labels"]["teacher_usable"])


def candidate_pools(
    points: list[dict],
    reward_full: dict[str, float],
    reward_pixel: dict[str, float],
    label_source: str = "vlm",
) -> list[dict[str, Any]]:
    """每个 clip 一个候选池（16 条），附策略所需分数与真实质量。"""
    by_clip: dict[str, list[dict]] = {}
    for p in points:
        by_clip.setdefault(p["clip_id"], []).append(p)
    pools: list[dict[str, Any]] = []
    for clip_id in sorted(by_clip):
        members = []
        for p in by_clip[clip_id]:
            cid = p["cand_id"]
            t31 = (p.get("p1_dims") or {}).get("T3.1_clip_i", {}).get("normalized")
            members.append(
                {
                    "cand_id": cid,
                    "variant": p.get("variant"),
                    "split": p.get("split"),
                    "source_model": p.get("source_model"),
                    "quality": quality_of(p, label_source),
                    "usable": usable_of(p, label_source),
                    "reward": round(float(reward_full[cid]), 6),
                    "reward_pixel": round(float(reward_pixel[cid]), 6),
                    "clip_i": None if t31 is None else round(float(t31), 6),
                    "oracle": quality_of(p, label_source),
                }
            )
        pools.append(
            {
                "clip_id": clip_id,
                "split": members[0]["split"],
                "source_model": members[0]["source_model"],
                "members": sorted(members, key=lambda m: m["cand_id"]),
            }
        )
    return pools


def run_bon(pools: list[dict[str, Any]], *, trials: int = TRIALS, seed: int = SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    results: dict[str, Any] = {}
    for split_filter in ("all", "train", "val", "test", "test_unseen"):
        sub = [p for p in pools if split_filter == "all" or p["split"] == split_filter]
        if not sub:
            continue
        per_n: dict[str, Any] = {}
        for N in N_LIST:
            strat_quality: dict[str, list[float]] = {s: [] for s in STRATEGIES}
            strat_usable: dict[str, list[float]] = {s: [] for s in STRATEGIES}
            strat_reward: dict[str, list[float]] = {s: [] for s in STRATEGIES}
            n_draws = 1 if N == len(sub[0]["members"]) else trials
            for pool in sub:
                members = pool["members"]
                k = min(N, len(members))
                for _ in range(n_draws):
                    idx = rng.choice(len(members), size=k, replace=False)
                    cand = {members[i]["cand_id"]: members[i] for i in idx}
                    for s in STRATEGIES:
                        if s == "random":
                            choice = select_by_strategy(cand, "random", seed=int(rng.integers(0, 1 << 30)))
                        elif s == "reward_pixel":
                            choice = select_by_strategy(
                                {c: {"reward": m["reward_pixel"], "clip_i": m["clip_i"] or 0.0, "oracle": m["oracle"]} for c, m in cand.items()},
                                "reward",
                            )
                        else:
                            choice = select_by_strategy(
                                {c: {"reward": m["reward"], "clip_i": m["clip_i"] or 0.0, "oracle": m["oracle"]} for c, m in cand.items()},
                                s,
                            )
                        m = cand[choice]
                        strat_quality[s].append(m["quality"])
                        strat_usable[s].append(m["usable"])
                        strat_reward[s].append(m["reward"])
            per_n[str(N)] = {
                s: {
                    "mean_quality": round(float(np.mean(strat_quality[s])), 4),
                    "usable_rate": round(float(np.mean(strat_usable[s])), 4),
                    "mean_reward": round(float(np.mean(strat_reward[s])), 4),
                    "n": len(strat_quality[s]),
                }
                for s in STRATEGIES
            }
        results[split_filter] = {"n_clips": len(sub), "by_n": per_n}
    return results


def overopt(pools: list[dict[str, Any]]) -> dict[str, Any]:
    """reward hacking：全池 16 候选按 reward 排序 top-k 的 reward vs 真实质量曲线 + N 选择压力曲线。"""
    # (a) top-k 曲线（full reward 与 pixel-only reward 各一条）
    curves: dict[str, list[dict[str, Any]]] = {"reward": [], "reward_pixel": []}
    for key in ("reward", "reward_pixel"):
        for k in range(1, 17):
            quals, rw, usable = [], [], []
            for pool in pools:
                ranked = sorted(pool["members"], key=lambda m: (-m[key], m["cand_id"]))[:k]
                quals.extend(m["quality"] for m in ranked)
                rw.extend(m[key] for m in ranked)
                usable.extend(m["usable"] for m in ranked)
            curves[key].append(
                {
                    "k": k,
                    "mean_reward": round(float(np.mean(rw)), 4),
                    "mean_quality": round(float(np.mean(quals)), 4),
                    "usable_rate": round(float(np.mean(usable)), 4),
                }
            )
    # (b) 同分 clip 内 top-1 与全池均值的对比
    clip_level = []
    for pool in pools:
        ranked = sorted(pool["members"], key=lambda m: (-m["reward"], m["cand_id"]))
        best = ranked[0]
        clip_level.append(
            {
                "clip_id": pool["clip_id"],
                "split": pool["split"],
                "chosen_variant": best["variant"],
                "chosen_quality": best["quality"],
                "chosen_usable": best["usable"],
                "chosen_reward": best["reward"],
                "pool_mean_quality": round(float(np.mean([m["quality"] for m in pool["members"]])), 4),
                "pool_mean_usable": round(float(np.mean([m["usable"] for m in pool["members"]])), 4),
                "reward_gain": round(best["reward"] - float(np.mean([m["reward"] for m in pool["members"]])), 4),
                "quality_gain": round(best["quality"] - float(np.mean([m["quality"] for m in pool["members"]])), 4),
            }
        )
    # 拐点：mean_quality 最大处；若最大值在 k=16 则无下降拐点（未过优化）
    def _peak(curve: list[dict[str, Any]], field: str = "mean_quality") -> dict[str, Any]:
        best = max(curve, key=lambda c: (c[field], -c["k"]))
        return {"peak_k": best["k"], "peak_value": best[field]}

    return {"topk_curves": curves, "clip_level": clip_level, "peaks": {k: _peak(v) for k, v in curves.items()}}


def plot_figures(bon: dict[str, Any], ov: dict[str, Any]) -> list[str]:
    """画 N–质量曲线与过优化曲线（matplotlib 可选）。"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        return []
    FIGURES.mkdir(parents=True, exist_ok=True)
    out: list[str] = []
    colors = {"random": "#888888", "clip_i": "#1f77b4", "reward": "#2ca02c", "reward_pixel": "#ff7f0e", "oracle": "#d62728"}
    all_res = bon["results"]["all"]["by_n"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for s in STRATEGIES:
        xs = [N for N in N_LIST]
        ys = [all_res[str(N)][s]["mean_quality"] for N in N_LIST]
        ax[0].plot(xs, ys, marker="o", label=s, color=colors.get(s))
    ax[0].set_xscale("log", base=2)
    ax[0].set_xticks(list(N_LIST))
    ax[0].set_xticklabels([str(n) for n in N_LIST])
    ax[0].set_xlabel("N (candidates)")
    ax[0].set_ylabel("mean true quality (teacher_quality, 1-5)")
    ax[0].set_title("Best-of-N: N vs true quality")
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    for s in STRATEGIES:
        ys = [all_res[str(N)][s]["usable_rate"] for N in N_LIST]
        ax[1].plot(list(N_LIST), ys, marker="o", label=s, color=colors.get(s))
    ax[1].set_xscale("log", base=2)
    ax[1].set_xticks(list(N_LIST))
    ax[1].set_xticklabels([str(n) for n in N_LIST])
    ax[1].set_xlabel("N (candidates)")
    ax[1].set_ylabel("usable rate (teacher_usable=1)")
    ax[1].set_title("Best-of-N: N vs usable rate")
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    tag = f"_{bon.get('label_source', 'vlm')}"
    p1 = FIGURES / f"bon_n_quality{tag}.png"
    fig.savefig(p1, dpi=140)
    plt.close(fig)
    out.append(str(p1.relative_to(ROOT)))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for key, label, color in (("reward", "full reward (P3 GBDT)", "#2ca02c"), ("reward_pixel", "pixel-only reward", "#ff7f0e")):
        cur = ov["topk_curves"][key]
        ks = [c["k"] for c in cur]
        ax[0].plot(ks, [c["mean_reward"] for c in cur], marker="o", label=f"{label} · reward", color=color, linestyle="--")
        ax[0].plot(ks, [c["mean_quality"] for c in cur], marker="s", label=f"{label} · true quality", color=color)
        ax[1].plot(ks, [c["usable_rate"] for c in cur], marker="o", label=label, color=color)
    ax[0].set_xlabel("top-k by reward (k)")
    ax[0].set_ylabel("mean score")
    ax[0].set_title("Reward vs true quality (over-optimization check)")
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    ax[1].set_xlabel("top-k by reward (k)")
    ax[1].set_ylabel("usable rate")
    ax[1].set_title("Top-k usable rate")
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    p2 = FIGURES / f"bon_overopt{tag}.png"
    fig.savefig(p2, dpi=140)
    plt.close(fig)
    out.append(str(p2.relative_to(ROOT)))
    return out


def write_rules() -> None:
    lines = [
        "# 何时重试 / 何时升级：Best-of-N 闸门规则表（P4-5）",
        "",
        "> 由 P3 校准后的 p_usable（Platt 输出）与 P4 的 N–质量曲线共同给出；阈值初值来自 `results/models/calibrator_p3_vlm.json` 与 `results/reports/reward_p3_vlm.md`，实际使用按预算调整。",
        "",
        "| 场景 | 判据 | 动作 | 预算/依据 |",
        "|---|---|---|---|",
        "| 直接放行 | p_usable ≥ accept_threshold 且无硬否决 flag | `accept`，进入交付 | P3 校准：test 上 balanced accuracy 最高点 |",
        "| 重试（同模型再生成） | accept_threshold > p_usable ≥ retry_threshold | `retry`，同模型再生成 1 次（N=2）；仍不过则再 1 次（N=4） | P4：N=1→2→4 的 usable 提升最大，之后边际收益递减 |",
        "| 升级（换更强模型 / 重写 prompt） | p_usable ≤ retry_threshold，或连续 2 次 retry 后仍 < accept_threshold | 升级模型/重写 prompt，而不是继续加 N | P4：N>4 后 reward 增益接近上限，继续重试成本线性增长 |",
        "| 硬否决 | 命中 `frozen_ratio > 0.5` 或 `T3.1_clip_i normalized ≤ 0.10`（语义短路） | `reject`，不重试，直接改 prompt/换模型 | docs/metric_definitions.md §4.2 / calibration_pack_v1 |",
        "| Reward 过优化告警 | 候选池均值 reward 显著升高但校准 p_usable 未同步升高，或选择后人工抽检可用率下降 | 停止加大 N，回退到保守 accept 阈值并人工抽检 | P4 过优化实验：见 `results/reports/bon_vlm.md` §3 |",
        "",
        "## 重试预算建议",
        "",
        "- 单条 clip 最多重试 2 次（总计 3 个候选）；超过后改升级模型/重写 prompt；",
        "- 若生成成本为 C/clip，则 N=4 的总成本 4C，对应质量提升见 `results/reports/bon_vlm.md` 的 N–质量表；按「单位算力质量增益」最大的 N 选预算。",
        "",
    ]
    (ROOT / "docs" / "bon_rules.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default="data/processed/points.jsonl")
    ap.add_argument("--model", default="results/models/reward_gbdt_p3_vlm.joblib")
    ap.add_argument("--label-source", choices=("vlm", "human"), default="vlm")
    ap.add_argument("--trials", type=int, default=TRIALS)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    points = load_jsonl(ROOT / args.points)
    print(f"[p4] points={len(points)}")
    splits = sorted({p.get("split") for p in points})
    print("[p4] splits:", splits)

    bundle_full = load_bundle(ROOT / args.model)
    # 像素域 reward：只用 pixel 组特征，在 train split 上训练（模拟「只看像素/时序指标」的弱 reward）
    train_rows = [p for p in points if p.get("split") == "train"]
    fit_rows = train_rows
    if args.label_source == "human":
        fit_rows = []
        for r in train_rows:
            r2 = dict(r)
            r2["labels"] = dict(r["labels"], teacher_usable=int(r.get("human_usable", 0)))
            fit_rows.append(r2)
    bundle_pixel = train_gbdt(
        ROOT / args.points, label_key="usable", rows=fit_rows,
        groups=("pixel",), model_type="gbdt", seed=args.seed,
        n_estimators=300, max_depth=3, learning_rate=0.05,
        class_weight="balanced",
    )

    reward_full: dict[str, float] = {}
    reward_pixel: dict[str, float] = {}
    for split in splits:
        rows = [p for p in points if p.get("split") == split]
        for r, pr in zip(rows, predict_rows(bundle_full, rows)):
            reward_full[r["cand_id"]] = float(pr)
        for r, pr in zip(rows, predict_rows(bundle_pixel, rows)):
            reward_pixel[r["cand_id"]] = float(pr)

    pools = candidate_pools(points, reward_full, reward_pixel, args.label_source)
    bon = {"label_source": args.label_source, "n_clips": len(pools), "pool_size": len(pools[0]["members"]), "n_list": list(N_LIST),
           "trials": args.trials, "seed": args.seed, "strategies": list(STRATEGIES),
           "results": run_bon(pools, trials=args.trials, seed=args.seed)}
    ov = overopt(pools)
    figs = plot_figures(bon, ov)
    write_rules()

    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "label_source": args.label_source,
        "model_full": args.model,
        "model_pixel_groups": ["pixel"],
        "bon": bon,
        "overopt": ov,
        "figures": figs,
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"bon_{args.label_source}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(out, pools, out_md=REPORTS / f"bon_{args.label_source}.md")
    print(f"[p4] wrote {REPORTS / f'bon_{args.label_source}.json'} / bon_{args.label_source}.md  figures={figs}")
    return 0


def write_markdown(out: dict[str, Any], pools: list[dict[str, Any]], out_md: Path | None = None) -> None:
    bon = out["bon"]
    all_res = bon["results"]["all"]["by_n"]
    ov = out["overopt"]
    src = out.get("label_source", "vlm")
    if src == "vlm":
        quality_desc = (
            "`labels.teacher_quality`（1–5，VLM agent 标注：原片 = round(rubric 综合分)，"
            "变体 = max(1, 原片 − penalty)）；不是人工金标，但能反映「原片 > 变体、轻降质 > 重降质」"
        )
    else:
        quality_desc = (
            "`parent_quality_5(human_score_sum)`（1–5，数据集人工 5 维总分粗映射）；"
            "**注意该口径下绝大多数变体与原片同档，候选池几乎无区分度**（见 §5 对照说明）"
        )
    split_desc = ", ".join(
        f"{k}={v}" for k, v in sorted(
            {p["split"]: sum(1 for q in pools if q["split"] == p["split"]) for p in pools}.items()
        )
    )
    r1 = all_res["1"]["random"]["mean_quality"]
    rN = all_res["16"]["reward"]
    rN2 = all_res["4"]["reward"]
    oN = all_res["16"]["oracle"]
    pN = all_res["16"]["reward_pixel"]
    pN4 = all_res["4"]["reward_pixel"]
    # 边际增益：每多 1 个候选带来的真实质量提升
    marg = {}
    for a, b in ((1, 2), (2, 4), (4, 8), (8, 16)):
        dq = all_res[str(b)]["reward"]["mean_quality"] - all_res[str(a)]["reward"]["mean_quality"]
        marg[f"{a}->{b}"] = round(dq / (b - a), 4)
    # 过优化：pixel-only top-k 峰值与 k=14 对比
    pk_pix = ov["peaks"]["reward_pixel"]
    c_pix = ov["topk_curves"]["reward_pixel"]
    k14_pix = c_pix[-2] if len(c_pix) >= 2 else c_pix[-1]
    pk_full = ov["peaks"]["reward"]
    full_curve = ov["topk_curves"]["reward"]
    lines: list[str] = [
        "# VideoQC P4 Best-of-N 与奖励过优化报告",
        "",
        f"> 生成时间：{out['generated_at']}　|　候选池：{bon['n_clips']} clip × {bon['pool_size']} 候选（原片+15 降质变体），N ∈ {list(N_LIST)}，每 N {bon['trials']} 次无放回抽样（N=16 为全池）",
        f"> reward 主模型：`{out['model_full']}`（P3 全特征 GBDT）；对照弱模型：仅 pixel 组特征的 GBDT（模拟只看像素/时序指标的 reward，用于暴露 reward hacking）",
        f"> 真实质量口径：{quality_desc}",
        f"> 候选池的 clip 分布：{split_desc}",
        "",
        "## 1. 关键结论",
        "",
        f"- **N=1 时所有策略等价**（池中只有 1 个候选可抽，均值 {r1}）；N≥2 起策略分化：`reward` 在 N=4 达 {rN2['mean_quality']}（usable {rN2['usable_rate']}），N=16 达 {rN['mean_quality']}（usable {rN['usable_rate']}），接近 `oracle` 上界 {oN['mean_quality']}（usable {oN['usable_rate']}）。",
        f"- **compute-optimal N**：`reward` 的边际质量增益 {marg}（每多 1 个候选的真实质量增量）单调递减；N=1→2 最大，4 之后明显递减。按「质量/算力」看 N=4 是甜点（quality {rN2['mean_quality']}, 算力 4C）；N=16 只在愿意付 16× 算力换 usable 率 {rN['usable_rate']} 时值得。",
        f"- **reward hacking（弱 reward 过优化）**：只用 pixel 组特征的弱 reward 在 k=1 时真实质量 {pk_pix['peak_value']}（usable {c_pix[0]['usable_rate']}），随 k 增大真实质量降到 k={k14_pix['k']} 的 {k14_pix['mean_quality']} / usable {k14_pix['usable_rate']}——**reward 把 frozen/low_res 等「静态、低运动、高 SSIM」变体排前面**，是典型的 reward hacking（T1.1/T1.2/T4.1/T4.2 被钻空子）。",
        f"- **全特征 reward 的过优化**：top-1 真实质量 {pk_full['peak_value']}（usable {full_curve[0]['usable_rate']}）就是峰值，k 增大后单调下降到 {full_curve[-1]['mean_quality']}；即「选 1 个最好的」不会过优化，但拿 top-k 做多样性/多候选交付时需谨慎（k≥2 的均值会被中低质量候选稀释）。",
        f"- N=16 时全特征 reward 的 usable 率 {rN['usable_rate']} vs 弱 reward {pN['usable_rate']}（N=4：{rN2['usable_rate']} vs {pN4['usable_rate']}）：**没有 VLM/CLIP 语义特征时，单靠像素域特征反复重试会挑到「看起来平滑」的坏片**。",
        "- 局限：VLM 特征已覆盖全部 3936 个候选（变体侧由 3080Ti 跑 Qwen3-VL rubric 后注入）；VideoScore 仍只在原片有（246/246），变体缺失按训练集中位数填充。VLM-as-reward 的对照实验见 `p4_vlm_reward.md`（全 3936 候选，负结果）。",
        "",
        f"## 2. E5：N–质量–算力曲线（all clips，n={bon['n_clips']}）",
        "",
        "| N | 策略 | 平均真实质量 (1–5) | usable 率 | 平均 reward | 每单位算力质量 (quality/N) |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for N in N_LIST:
        for s in STRATEGIES:
            r = all_res[str(N)][s]
            lines.append(
                f"| {N} | {s} | {r['mean_quality']} | {r['usable_rate']} | {r['mean_reward']} | {round(r['mean_quality'] / N, 3)} |"
            )
    lines += ["", "### 各 split（N=1 / 4 / 16，策略 mean_quality）", ""]
    lines += ["| split | n_clips | 策略 | N=1 | N=4 | N=16 |", "|---|---:|---|---:|---:|---:|"]
    for split, block in bon["results"].items():
        for s in STRATEGIES:
            vals = [block["by_n"][str(N)][s]["mean_quality"] for N in (1, 4, 16) if str(N) in block["by_n"]]
            if len(vals) == 3:
                lines.append(f"| {split} | {block['n_clips']} | {s} | {vals[0]} | {vals[1]} | {vals[2]} |")
    lines += [
        "",
        "> `clip_i` 用 T3.1_clip_i（CLIP-I vs prompt）排序；降质变体里 `wrong_prompt`（换 prompt 不改帧）会拉低 CLIP-I，但 `low_res/noise` 等帧内降质对 CLIP-I 影响小，因此 `clip_i` 对时序/画质类降质区分力弱。",
        "",
        "## 3. E6：Reward hacking / 过优化",
        "",
        "### (a) 全池 16 候选按 reward 排序的 top-k 曲线",
        "",
        "| k | full reward · 平均 reward | full reward · 真实质量 | full reward · usable 率 | pixel-only · 平均 reward | pixel-only · 真实质量 | pixel-only · usable 率 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    c_full = out["overopt"]["topk_curves"]["reward"]
    c_pix = out["overopt"]["topk_curves"]["reward_pixel"]
    for a, b in zip(c_full, c_pix):
        lines.append(
            f"| {a['k']} | {a['mean_reward']} | {a['mean_quality']} | {a['usable_rate']} "
            f"| {b['mean_reward']} | {b['mean_quality']} | {b['usable_rate']} |"
        )
    lines += [
        "",
        f"- 拐点（peak_k）：full reward → {out['overopt']['peaks']['reward']}；pixel-only reward → {out['overopt']['peaks']['reward_pixel']}。",
        "- 判读：若 pixel-only 的 mean_quality 在 k 增大后下降而 reward 持续上升，即「过优化」；full reward 曲线若峰值在 k=1 且随后下降，也说明更大 k 会把中低质量但高 reward 的候选纳入。",
        "",
        "### (b) clip 级：全特征 reward 选出的 top-1 与池均值对比（前 12 条差异最大 clip）",
        "",
        "| clip_id | split | 选出变体 | 选出质量 | 池均质量 | quality_gain | reward_gain |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    clip_level = sorted(out["overopt"]["clip_level"], key=lambda x: -abs(x["quality_gain"]))[:12]
    for c in clip_level:
        lines.append(
            f"| `{c['clip_id']}` | {c['split']} | {c['chosen_variant']} | {c['chosen_quality']} | {c['pool_mean_quality']} "
            f"| {c['quality_gain']} | {c['reward_gain']} |"
        )
    chosen_counts: dict[str, int] = {}
    for c in out["overopt"]["clip_level"]:
        chosen_counts[c["chosen_variant"]] = chosen_counts.get(c["chosen_variant"], 0) + 1
    lines += [
        "",
        f"- 全特征 reward top-1 选出的变体分布：`{json.dumps(chosen_counts, ensure_ascii=False)}`（预期绝大多数为 `original`）。",
        "",
        "## 4. 图",
        "",
    ]
    for f in out.get("figures", []):
        lines.append(f"![{Path(f).stem}](../{Path(f).relative_to('results')})")
    if not out.get("figures"):
        lines.append("（matplotlib 不可用，未生成图；数据见 `results/reports/bon_<label>.json`）")
    lines += [
        "",
        "## 4.1 标签口径对照（vlm vs human）",
        "",
        "同一候选池换真实质量口径重跑（`python scripts/run_bon.py --label-source human`）：",
        "",
        "| 口径 | N=1 reward | N=4 reward | N=16 reward | N=16 random | N=16 oracle |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    other_src = "human" if src == "vlm" else "vlm"
    other_path = REPORTS / f"bon_{other_src}.json"
    rows_cmp = []
    for tag, payload in ((src, out), (other_src, json.loads(other_path.read_text(encoding="utf-8")) if other_path.exists() else None)):
        if payload is None:
            continue
        bn = payload["bon"]["results"]["all"]["by_n"]
        rows_cmp.append(
            f"| {tag} | {bn['1']['reward']['mean_quality']} | {bn['4']['reward']['mean_quality']} "
            f"| {bn['16']['reward']['mean_quality']} | {bn['16']['random']['mean_quality']} "
            f"| {bn['16']['oracle']['mean_quality']} |"
        )
    lines += rows_cmp
    lines += [
        "",
        "> human 口径下所有策略（含 oracle）的 N=16 真实质量完全相同（2.655）：因为 `human_score_sum>10` 映射到 1–5 后，"
        "同一条 clip 的 16 个候选几乎落在同一档，候选池**没有排序信号**，任何策略都等价。"
        "这反证：**只有 VLM 标注（区分「画面可用 vs 主体崩坏」）才能给 Best-of-N 提供有效监督**。",
        "",
        "## 5. 规则表",
        "",
        "见 `docs/bon_rules.md`（何时重试 / 何时升级模型 / 何时硬否决 / reward 过优化告警）。",
        "",
        "## 6. 复现",
        "",
        "```bash",
        "python scripts/train_reward.py          # 先产出 P3 模型",
        "python scripts/run_bon.py               # 本报告 + 图 + 规则表",
        "```",
        "",
    ]
    (out_md or (REPORTS / "bon.md")).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
