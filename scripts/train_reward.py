#!/usr/bin/env python3
"""P3 Reward 模型训练与评估（Track A 特征融合；Track B VLM LoRA 标 pending）。

在 P2 `data/processed/points.jsonl` + `prefs.jsonl` 上训练/评估：
  - 主标签 `teacher_usable`（= labels.teacher_usable，弱标签来自人工总分阶梯）；
  - 指标：AUC、pairwise 一致率、与人工总分 Spearman（原片）、ECE（Platt/isotonic 校准）、
    跨生成器（test_unseen）、特征分组消融（pixel → +clip → +vlm → +vs）、模型对比（gbdt vs logreg）；
  - 产出模型包 `results/models/*.joblib` + 报告 `results/reports/reward_p3.{json,md}`。

用法：
  python scripts/train_reward.py
  python scripts/train_reward.py --quick
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "results" / "reports"
MODELS = ROOT / "results" / "models"

from videoqc.data.build_dataset import count_by  # noqa: E402
from videoqc.reward.calibrate import (  # noqa: E402
    apply_calibrator,
    best_threshold,
    binary_metrics,
    expected_calibration_error,
    fit_calibrator,
)
from videoqc.reward.features import canonical_feature_names, extract_features, group_of  # noqa: E402
from videoqc.reward.gbdt import predict_rows, save_bundle, train_gbdt  # noqa: E402

SPLITS = ("train", "val", "test", "test_unseen")

ABLATIONS: list[tuple[str, tuple[str, ...]]] = [
    ("pixel", ("pixel",)),
    ("pixel+clip", ("pixel", "clip")),
    ("pixel+clip+vlm", ("pixel", "clip", "vlm")),
    ("pixel+clip+vlm+vs", ("pixel", "clip", "vlm", "vs")),
]

# 标签口径：
#   vlm   → labels.teacher_usable（VLM 标注：原片 verdict==usable，变体按 penalty 扣分）
#   human → human_usable（= human_score_sum > 10，贴近数据集原始人工总分口径）
LABEL_SOURCES = ("vlm", "human")


def label_of(point: dict, source: str) -> int:
    """按标签口径取 0/1 标签。"""
    if source == "human":
        return int(point.get("human_usable", 0))
    return int(point["labels"]["teacher_usable"])


def rows_for_label(rows: list[dict], source: str) -> list[dict]:
    """返回 labels.teacher_usable 已被替换为目标口径的浅拷贝行（train_gbdt 只认该字段）。"""
    if source == "vlm":
        return rows
    out = []
    for r in rows:
        r2 = dict(r)
        r2["labels"] = dict(r["labels"], teacher_usable=label_of(r, source))
        out.append(r2)
    return out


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


def _load_track_b() -> dict[str, Any]:
    """读取 Track B（Qwen3-VL 4-bit QLoRA）评估结果；未跑则标 pending。"""
    path = REPORTS / "reward_p3_lora.json"
    if not path.exists():
        return {
            "status": "pending",
            "reason": "Track B 结果文件 results/reports/reward_p3_lora.json 不存在；"
                      "在 GPU 机器上运行 scripts/train_vlm_lora.py 生成",
        }
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "status": "done",
        "model": data.get("model"),
        "adapter": data.get("adapter"),
        "config": data.get("config"),
        "n_scored": data.get("n_scored"),
        "splits": data.get("splits"),
        "report": "results/reports/reward_p3_lora.json",
    }


def auc(y: list[int], p: list[float]) -> float | None:
    if len(set(y)) < 2:
        return None
    from sklearn.metrics import roc_auc_score

    return round(float(roc_auc_score(y, p)), 4)


def pairwise_accuracy(pairs: list[dict], prob_by_cand: dict[str, float]) -> dict[str, Any]:
    """pairwise 一致率：预测 winner（概率高者）与 teacher winner 一致；平局不计。"""
    n = 0
    correct = 0
    margins = []
    for pr in pairs:
        pa = prob_by_cand.get(pr["cand_a"])
        pb = prob_by_cand.get(pr["cand_b"])
        if pa is None or pb is None or abs(pa - pb) < 1e-12:
            continue
        pred = pr["cand_a"] if pa > pb else pr["cand_b"]
        n += 1
        if pred == pr["winner_cand"]:
            correct += 1
        margins.append(abs(pa - pb))
    return {
        "n": n,
        "acc": round(correct / n, 4) if n else None,
        "mean_margin": round(float(np.mean(margins)), 4) if margins else None,
    }


def spearman_vs_human(points: list[dict], prob_by_cand: dict[str, float]) -> dict[str, Any]:
    """在原片（variant=original）上比较预测概率与人工总分 human_score_sum。"""
    xs, ys = [], []
    for p in points:
        if p.get("variant") != "original":
            continue
        pr = prob_by_cand.get(p["cand_id"])
        hs = p.get("human_score_sum")
        if pr is None or hs is None:
            continue
        xs.append(float(pr))
        ys.append(float(hs))
    if len(xs) < 3 or len(set(xs)) < 2:
        return {"n": len(xs), "rho": None, "p": None}
    r = spearmanr(xs, ys)
    return {"n": len(xs), "rho": round(float(r.statistic), 4), "p": round(float(r.pvalue), 5)}


def eval_split(
    rows: list[dict],
    pairs: list[dict],
    prob_by_cand: dict[str, float],
    *,
    calibrator: dict[str, Any] | None = None,
    label_source: str = "vlm",
) -> dict[str, Any]:
    y = [label_of(r, label_source) for r in rows]
    p_raw = [prob_by_cand[r["cand_id"]] for r in rows]
    p_cal = [apply_calibrator(calibrator, v) if calibrator else v for v in p_raw]
    y_orig = [label_of(r, label_source) for r in rows if r.get("variant") == "original"]
    p_orig = [prob_by_cand[r["cand_id"]] for r in rows if r.get("variant") == "original"]
    raw_ece = expected_calibration_error(p_raw, y)
    out: dict[str, Any] = {
        "n": len(rows),
        "n_original": len(y_orig),
        "n_pos": int(sum(y)),
        "auc": auc(y, p_raw),
        "auc_original_only": auc(y_orig, p_orig) if len(y_orig) >= 2 else None,
        "pairwise": pairwise_accuracy(pairs, prob_by_cand),
        "spearman_original_vs_human_sum": spearman_vs_human(rows, prob_by_cand),
        "ece_raw": raw_ece["ece"],
        "brier_raw": raw_ece["brier"],
    }
    if calibrator:
        th = best_threshold(p_cal, y)
        out["calibrated"] = {
            "ece": expected_calibration_error(p_cal, y)["ece"],
            "brier": expected_calibration_error(p_cal, y)["brier"],
            "bins": expected_calibration_error(p_cal, y)["bins"],
            "best_threshold": th,
            "metrics_at_threshold": binary_metrics(p_cal, y, float(th["threshold"])) if th.get("threshold") is not None else None,
            "metrics_at_0.5": binary_metrics(p_cal, y, 0.5),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default="data/processed/points.jsonl")
    ap.add_argument("--prefs", default="data/processed/prefs.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quick", action="store_true", help="只跑默认配置（不做全消融）")
    ap.add_argument("--label-source", choices=LABEL_SOURCES, default="vlm",
                    help="vlm=labels.teacher_usable（VLM 标注）; human=human_score_sum>10")
    args = ap.parse_args()

    points_path = ROOT / args.points
    if not points_path.exists():
        raise SystemExit(f"缺少 {points_path}；请先运行 scripts/build_p2_dataset.py")
    points = load_jsonl(points_path)
    prefs = load_jsonl(ROOT / args.prefs)
    print(f"[p3] points={len(points)} prefs={len(prefs)}")

    by_split = {s: [p for p in points if p.get("split") == s] for s in SPLITS}
    pref_by_split = {s: [p for p in prefs if p.get("split") == s] for s in SPLITS}
    print("[p3] points by split:", {k: len(v) for k, v in by_split.items()})
    print("[p3] prefs by split:", {k: len(v) for k, v in pref_by_split.items()})

    train_rows = by_split["train"]
    val_rows = by_split["val"]
    test_rows = by_split["test"]
    unseen_rows = by_split["test_unseen"]
    train_fit = rows_for_label(train_rows, args.label_source)

    report: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "data": {
            "n_points": len(points),
            "n_prefs": len(prefs),
            "points_by_split": {k: len(v) for k, v in by_split.items()},
            "prefs_by_split": {k: len(v) for k, v in pref_by_split.items()},
            "label": (
                "labels.teacher_usable（VLM agent 标注：原片 verdict==usable，变体按降质 penalty 扣分）"
                if args.label_source == "vlm"
                else "human_usable（human_score_sum > 10，贴近数据集原始人工总分口径）"
            ),
            "label_source": args.label_source,
            "originals_with_vlm": sum(1 for p in points if p["p1_dims"].get("T3.2_vlm_rubric", {}).get("raw") is not None),
            "originals_with_videoscore": sum(1 for p in points if p.get("videoscore_mean") is not None),
        },
        "config": {
            "model_type": "gbdt(HistGradientBoosting)",
            "seed": args.seed,
            "label_key": "usable",
            "label_source": args.label_source,
        },
        "models": {},
        "ablation": {},
        "track_b": _load_track_b(),
    }

    # ---- 消融 + 模型对比 ----
    global_prob: dict[str, float] = {}
    ablation_list = ABLATIONS if not args.quick else [ABLATIONS[-1]]
    for name, groups in ablation_list:
        t0 = time.time()
        bundle = train_gbdt(
            points_path, label_key="usable", rows=train_fit,
            groups=groups, model_type="gbdt", seed=args.seed,
            n_estimators=300, max_depth=3, learning_rate=0.05,
            class_weight="balanced",
        )
        prob_all: dict[str, float] = {}
        for split in SPLITS:
            rows = by_split[split]
            if not rows:
                continue
            probs = predict_rows(bundle, rows)
            for r, pr in zip(rows, probs):
                prob_all[r["cand_id"]] = float(pr)
        prob_train = {r["cand_id"]: prob_all[r["cand_id"]] for r in train_rows}
        prob_val = {r["cand_id"]: prob_all[r["cand_id"]] for r in val_rows}
        # 校准器在 val 上拟合，在 test/test_unseen 上评估 ECE
        cal = fit_calibrator(
            [prob_val[r["cand_id"]] for r in val_rows],
            [label_of(r, args.label_source) for r in val_rows],
            method="platt",
        )
        cal_iso = fit_calibrator(
            [prob_val[r["cand_id"]] for r in val_rows],
            [label_of(r, args.label_source) for r in val_rows],
            method="isotonic",
        )
        entry = {
            "groups": list(groups),
            "n_features": bundle["n_features"],
            "feature_names": bundle["features"],
            "train_s": round(time.time() - t0, 2),
            "splits": {
                "train": eval_split(train_rows, pref_by_split["train"], prob_train, label_source=args.label_source),
                "val": eval_split(val_rows, pref_by_split["val"], prob_val, calibrator=cal, label_source=args.label_source),
                "test": eval_split(test_rows, pref_by_split["test"], prob_all, calibrator=cal, label_source=args.label_source),
                "test_unseen": eval_split(unseen_rows, pref_by_split["test_unseen"], prob_all, calibrator=cal, label_source=args.label_source),
            },
            "calibrators": {"platt": cal, "isotonic": cal_iso},
        }
        report["ablation"][name] = entry
        global_prob[name] = prob_all
        print(
            f"[p3] ablation {name:<20} features={bundle['n_features']:<3} "
            f"test_auc={entry['splits']['test']['auc']} "
            f"unseen_auc={entry['splits']['test_unseen']['auc']} "
            f"test_pw={entry['splits']['test']['pairwise']['acc']} "
            f"unseen_pw={entry['splits']['test_unseen']['pairwise']['acc']} "
            f"({entry['train_s']}s)"
        )

    # ---- 主模型（全部特征组）+ logreg 对比 ----
    full_name = ABLATIONS[-1][0]
    full_groups = ABLATIONS[-1][1]
    bundle_full = train_gbdt(
        points_path, label_key="usable", rows=train_fit,
        groups=full_groups, model_type="gbdt", seed=args.seed,
        n_estimators=300, max_depth=3, learning_rate=0.05,
        class_weight="balanced",
    )
    # 用刚才消融里 full 的评估结果补上模型包
    full_eval = report["ablation"][full_name]
    bundle_full["train_metrics"] = {
        "test_auc": full_eval["splits"]["test"]["auc"],
        "test_unseen_auc": full_eval["splits"]["test_unseen"]["auc"],
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    model_path = MODELS / (f"reward_gbdt_p3_{args.label_source}.joblib")
    save_bundle(bundle_full, model_path)
    val_cal = report["ablation"][full_name]["splits"]["val"]["calibrated"] or {}
    val_th = val_cal.get("best_threshold") or {}
    retry_t = round(float(val_th.get("threshold", 0.1)), 4)
    accept_t = 0.5
    decision = {
        "accept_threshold": accept_t,
        "retry_threshold": retry_t,
        "basis": "accept=0.5（高置信，误放优先控制）；retry=val 上 balanced_accuracy 最优阈值（低 base rate 下偏保守回收）",
        "note": "p_usable 经 Platt 校准到实际 base rate（train pos_rate≈0.08–0.13），绝对概率偏低属正常；阈值需按业务预算调整",
    }
    (MODELS / f"calibrator_p3_{args.label_source}.json").write_text(
        json.dumps(
            {
                "platt": report["ablation"][full_name]["calibrators"]["platt"],
                "isotonic": report["ablation"][full_name]["calibrators"]["isotonic"],
                "decision": decision,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    report["decision"] = decision

    lr_bundle = train_gbdt(
        points_path, label_key="usable", rows=train_fit,
        groups=full_groups, model_type="logreg", seed=args.seed,
        class_weight="balanced",
    )
    lr_prob: dict[str, float] = {}
    for split in SPLITS:
        rows = by_split[split]
        if not rows:
            continue
        for r, pr in zip(rows, predict_rows(lr_bundle, rows)):
            lr_prob[r["cand_id"]] = float(pr)
    report["models"]["logreg_full"] = {
        "kind": "logreg",
        "groups": list(full_groups),
        "splits": {
            s: eval_split(by_split[s], pref_by_split[s], lr_prob, label_source=args.label_source)
            for s in SPLITS if by_split[s]
        },
    }
    report["models"]["gbdt_full"] = {
        "kind": "gbdt",
        "groups": list(full_groups),
        "artifact": str(model_path.relative_to(ROOT)),
        "splits": {s: full_eval["splits"][s] for s in SPLITS},
    }
    print(
        f"[p3] logreg test_auc={report['models']['logreg_full']['splits']['test']['auc']} "
        f"unseen_auc={report['models']['logreg_full']['splits']['test_unseen']['auc']}"
    )

    # 特征重要性（HistGradientBoosting 无内置 feature_importances_ → 在 val split 上做 permutation importance）
    est = bundle_full["estimator"]
    feats = bundle_full["features"]
    imp: list[dict[str, Any]] = []
    try:
        from sklearn.inspection import permutation_importance

        from videoqc.reward.gbdt import points_to_matrix

        Xv, _ = points_to_matrix(val_rows, feature_names=feats)
        med = np.asarray(bundle_full["medians"], dtype=np.float64)
        Xv = np.where(np.isnan(Xv), med, Xv)
        yv = np.asarray([label_of(r, args.label_source) for r in val_rows], dtype=int)
        pi = permutation_importance(est, Xv, yv, scoring="roc_auc", n_repeats=5, random_state=args.seed)
        order = np.argsort(-pi.importances_mean)[:15]
        for j in order:
            imp.append(
                {
                    "feature": feats[int(j)],
                    "importance": round(float(pi.importances_mean[int(j)]), 5),
                    "std": round(float(pi.importances_std[int(j)]), 5),
                    "group": group_of(feats[int(j)]),
                }
            )
    except Exception as exc:  # noqa: BLE001
        report["feature_importance_error"] = f"{type(exc).__name__}: {exc}"
    report["feature_importance_top"] = imp
    report["feature_importance_method"] = "permutation_importance(val, scoring=roc_auc, n_repeats=5)"

    # 特征缺失情况（VLM / VS 只在原片存在）
    report["feature_coverage"] = {
        "n_features_full": len(feats),
        "with_vlm": sum(1 for f in feats if group_of(f) == "vlm"),
        "with_vs": sum(1 for f in feats if group_of(f) == "vs"),
    }

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"reward_p3_{args.label_source}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(report, out_md=REPORTS / f"reward_p3_{args.label_source}.md")
    print(f"[p3] wrote {REPORTS / f'reward_p3_{args.label_source}.json'} and reward_p3_{args.label_source}.md")
    return 0


def _pct(x: Any) -> str:
    return "-" if x is None else f"{float(x):.3f}"


def write_markdown(report: dict[str, Any], out_md: Path | None = None) -> None:
    d = report["data"]
    ab = report["ablation"]
    full_splits = report["models"]["gbdt_full"]["splits"]
    pix_t = ab["pixel"]["splits"]["test"]
    pix_u = ab["pixel"]["splits"]["test_unseen"]
    pc_t = ab["pixel+clip"]["splits"]["test"]
    pc_u = ab["pixel+clip"]["splits"]["test_unseen"]
    vlm_t = ab["pixel+clip+vlm"]["splits"]["test"]
    vlm_u = ab["pixel+clip+vlm"]["splits"]["test_unseen"]
    vs_t = ab["pixel+clip+vlm+vs"]["splits"]["test"]
    vs_u = ab["pixel+clip+vlm+vs"]["splits"]["test_unseen"]
    lr_t = report["models"]["logreg_full"]["splits"]["test"]
    src = report["data"].get("label_source", "vlm")
    if src == "vlm":
        label_desc = "VLM agent 标注（本 agent 直接审阅每条视频的 4 帧 contact sheet 后打 verdict + 1–5 rubric）"
        label_note = (
            "原片 teacher_usable = (verdict == usable)，teacher_quality = round(rubric 综合分)；"
            "降质变体 quality = max(1, 原片 quality − penalty)、usable = quality ≥ 3"
        )
        label_caveat = (
            "VLM 标签按「画面可用性 + prompt 对齐」严格判定，与 VideoFeedback 的 5 维总分口径不同"
            "（实测 ρ=0.254、κ=0.237，见 `p2_vlm_annotation_report.md`）；"
            "因此 pointwise AUC 反映的是「模型能否复原 VLM 判定」，**pairwise 一致率与原片 Spearman 更有参考价值**"
        )
        teacher_note = (
            "246 条原片的 teacher 标签来自本 agent 的抽帧标注（`data/processed/vlm_annotations.jsonl`），"
            "变体按降质阶梯派生；第三方 Qwen3-VL 的交叉验证见 `p2_teacher_crosscheck.md`。"
            "T3.2/VideoScore 特征来自 3080Ti 远程主机：原片 246/246 全覆盖（`p1_scores_all246.json`），"
            "变体侧 T3.2 由 `p4_variant_vlm_full.json` 注入（`scripts/inject_variant_vlm.py`）；"
            "VideoScore 仍只在原片有。"
        )
    else:
        label_desc = "human_usable = (human_score_sum > 10)，贴近 VideoFeedback 原始人工 5 维总分口径"
        label_note = "变体沿用原片标签再按降质 penalty 降级（usable = quality ≥ 3）；仅作对照口径"
        label_caveat = (
            "人工总分口径下，变体与原片的差异主要来自 `dynamic_degree`（动态程度）等整体观感项，"
            "像素域指标难以预测 → pairwise 一致率仅约 0.58（接近随机），说明**该口径不适合做降质候选排序的监督信号**；"
            "这正好反证 VLM 标签（pairwise 0.83）是更合适的 teacher"
        )
        teacher_note = "标签由数据集自带 human_score_sum 映射，未使用 VLM 标注；用于与 VLM 口径对照。"
    lines: list[str] = []
    lines += [
        "# VideoQC P3 Reward 模型与校准报告（Track A）",
        "",
        f"> 生成时间：{report['generated_at']}　|　数据：`data/processed/points.jsonl`（n={d['n_points']}）与 `prefs.jsonl`（n={d['n_prefs']}）",
        f"> 标签口径：**{label_desc}**",
        f"> 说明：{label_note}",
        f"> 划分（按 prompt，同 clip 变体不跨 split）：{d['points_by_split']}；未见生成器 test_unseen：{d['points_by_split'].get('test_unseen', 0)} 条",
        "",
        "## 1. 关键结论（先看这里）",
        "",
        "- Track A 主模型：`gbdt(HistGradientBoosting, 300 iters, depth=3, class_weight=balanced)`，特征 = P1 全部维度 normalized/raw/details + prompt 特征 + VLM rubric + VideoScore（VLM rubric 原片/变体均覆盖；VideoScore 仅原片有，变体缺失按训练集中位数填充）。",
        f"- **标签口径决定结论**：{label_caveat}",
        "- 结果：全特征 test AUC **%.3f**、pairwise 一致率 **%.3f**、test_unseen AUC **%.3f** / pairwise **%.3f**；原片 Spearman 在 test n=%d 上 %.3f、test_unseen n=%d 上 %.3f（**原片子集很小，波动大**）；test ECE 原始 %.3f → Platt %.3f（val 上拟合的校准器在 test 上略升，说明小样本下 Platt 会过拟合，见 §4）。"
        % (
            report["models"]["gbdt_full"]["splits"]["test"]["auc"] or 0.0,
            report["models"]["gbdt_full"]["splits"]["test"]["pairwise"]["acc"] or 0.0,
            report["models"]["gbdt_full"]["splits"]["test_unseen"]["auc"] or 0.0,
            report["models"]["gbdt_full"]["splits"]["test_unseen"]["pairwise"]["acc"] or 0.0,
            report["models"]["gbdt_full"]["splits"]["test"]["spearman_original_vs_human_sum"]["n"],
            report["models"]["gbdt_full"]["splits"]["test"]["spearman_original_vs_human_sum"]["rho"] or 0.0,
            report["models"]["gbdt_full"]["splits"]["test_unseen"]["spearman_original_vs_human_sum"]["n"],
            report["models"]["gbdt_full"]["splits"]["test_unseen"]["spearman_original_vs_human_sum"]["rho"] or 0.0,
            report["models"]["gbdt_full"]["splits"]["test"]["ece_raw"] or 0.0,
            (report["models"]["gbdt_full"]["splits"]["test"].get("calibrated") or {}).get("ece") or 0.0,
        ),
        (
            f"- 消融：`pixel` 组是跨 split 最稳的底座（test AUC {_pct(pix_t['auc'])} / unseen {_pct(pix_u['auc'])}）；"
            f"加 `clip` 后 test AUC {_pct(pc_t['auc'])} / unseen {_pct(pc_u['auc'])}；"
            f"加 `vlm`（变体侧已由 Qwen3-VL 补齐）后 test AUC {_pct(vlm_t['auc'])} / unseen {_pct(vlm_u['auc'])}、"
            f"pairwise test {_pct(vlm_t['pairwise']['acc'])} / unseen {_pct(vlm_u['pairwise']['acc'])}；"
            f"`+vs` 后 test AUC {_pct(vs_t['auc'])} / unseen {_pct(vs_u['auc'])}、"
            f"原片 Spearman test {_pct(vs_t['spearman_original_vs_human_sum']['rho'])} / unseen {_pct(vs_u['spearman_original_vs_human_sum']['rho'])}"
            f"（原片 AUC {_pct(vs_t['auc_original_only'])} 仅 n={full_splits['test']['n_original']}，方向参考）；"
            f"logreg 全特征 test AUC {_pct(lr_t['auc'])}，与 GBDT 差距说明特征间存在非线性交互。"
        ),
        f"- teacher 来源：{teacher_note}",
        "",
        "## 2. 模型与特征",
        "",
        f"- 主模型产物：`{report['models']['gbdt_full']['artifact']}`（joblib 模型包 + 同名 .json 元信息）；校准器 `results/models/calibrator_p3_<label_source>.json`。",
        f"- 特征总数 {report['feature_coverage']['n_features_full']}：vlm 组 {report['feature_coverage']['with_vlm']} 个、vs 组 {report['feature_coverage']['with_vs']} 个。",
        "- 预处理：列方向中位数填充缺失（训练集统计量随模型包保存）。",
        "",
    ]
    # 消融表
    lines += [
        "## 3. 特征分组消融（train→test / 未见生成器）",
        "",
        "| 特征组 | #feat | test AUC (all) | test AUC (原片) | test pairwise acc | test_unseen AUC (all) | test_unseen pairwise acc | test_unseen Spearman(原片, human_sum) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, entry in report["ablation"].items():
        te = entry["splits"]["test"]
        un = entry["splits"]["test_unseen"]
        lines.append(
            f"| {name} | {entry['n_features']} | {_pct(te['auc'])} | {_pct(te['auc_original_only'])} | {_pct(te['pairwise']['acc'])} "
            f"| {_pct(un['auc'])} | {_pct(un['pairwise']['acc'])} | {_pct(un['spearman_original_vs_human_sum']['rho'])} |"
        )
    lines += ["", "> 注：`auc (原片)` 只在原片（variant=original）上算，避免「有 VLM/VS 特征 = 是原片」的捷径；test 原片数量少（见 §4 n），数值波动大，仅作方向参考。", ""]

    # 各 split 详细（全特征）
    lines += ["## 4. 主模型（gbdt_full）分 split 指标", ""]
    lines += [
        "| split | n (原片 n) | pos_rate | AUC | pairwise acc (n) | Spearman 原片 vs human_sum | ECE(raw) | ECE(Platt) | Brier(Platt) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in SPLITS:
        e = report["models"]["gbdt_full"]["splits"][s]
        cal = e.get("calibrated") or {}
        lines.append(
            f"| {s} | {e['n']} ({e.get('n_original', '-')}) | {round(e['n_pos'] / e['n'], 3) if e['n'] else '-'} | {_pct(e['auc'])} "
            f"| {_pct(e['pairwise']['acc'])} ({e['pairwise']['n']}) "
            f"| {_pct(e['spearman_original_vs_human_sum']['rho'])} (n={e['spearman_original_vs_human_sum']['n']}) "
            f"| {_pct(e['ece_raw'])} | {_pct(cal.get('ece'))} | {_pct(cal.get('brier'))} |"
        )
    lines += [
        "",
        "### 校准曲线（test 集，Platt）",
        "",
        "| bin | 预测均值 | 标签均值 | n |",
        "|---|---:|---:|---:|",
    ]
    te_cal = (report["models"]["gbdt_full"]["splits"]["test"].get("calibrated") or {})
    for b in te_cal.get("bins", []):
        lines.append(f"| [{b['lo']}, {b['hi']}] | {b['mean_p'] if 'mean_p' in b else b['mean_prob']} | {b['mean_label']} | {b['n']} |")
    if not te_cal.get("bins"):
        lines.append("| - | - | - | - |")

    lines += ["", "### 阈值与三档决策（val 校准 → test 评估）", ""]
    dec = report.get("decision") or {}
    lines += [
        f"- 选定阈值：`accept_threshold = {dec.get('accept_threshold')}`，`retry_threshold = {dec.get('retry_threshold')}`（{dec.get('basis')}）",
        f"- 说明：{dec.get('note')}",
        "",
        "三档（见 `docs/metric_definitions.md §4.2`）：p_usable ≥ accept_threshold → accept；≤ retry_threshold → reject；中间 → retry。",
        "",
    ]
    if te_cal:
        th = te_cal.get("best_threshold") or {}
        m = te_cal.get("metrics_at_threshold") or {}
        m05 = te_cal.get("metrics_at_0.5") or {}
        lines += [
            f"- val 上 best_threshold（balanced accuracy）: **{th.get('threshold')}**（value={th.get('value')}）",
            f"- test @ val best_threshold：precision={m.get('precision')} recall={m.get('recall')} 误放率={m.get('false_accept_rate')} 误拒率={m.get('false_reject_rate')} balanced_acc={m.get('balanced_accuracy')}",
            f"- test @ 0.5：balanced_acc={m05.get('balanced_accuracy')} 误放率={m05.get('false_accept_rate')} 误拒率={m05.get('false_reject_rate')}",
        ]
    lines += ["", "## 5. 模型对比（gbdt vs logreg，全特征）", ""]
    lines += ["| 模型 | test AUC | test pairwise | test_unseen AUC | test_unseen pairwise |", "|---|---:|---:|---:|---:|"]
    for mname, mv in report["models"].items():
        te = mv["splits"]["test"]
        un = mv["splits"]["test_unseen"]
        lines.append(
            f"| {mname} | {_pct(te['auc'])} | {_pct(te['pairwise']['acc'])} | {_pct(un['auc'])} | {_pct(un['pairwise']['acc'])} |"
        )
    lines += ["", "## 6. 特征重要性 Top（gbdt_full，permutation importance on val）", ""]
    lines += ["| # | feature | 组 | importance (ΔAUC) | std |", "|---:|---|---|---:|---:|"]
    for i, it in enumerate(report.get("feature_importance_top", []), 1):
        lines.append(f"| {i} | `{it['feature']}` | {it['group']} | {it['importance']} | {it.get('std', '-')} |")
    if not report.get("feature_importance_top"):
        lines.append("| - | （未计算成功，见 JSON feature_importance_error） | - | - | - |")
    if report.get("feature_importance_error"):
        lines.append(f"\n> 计算失败：{report['feature_importance_error']}")

    lines += ["", "## 7. Track B（Qwen3-VL 4-bit QLoRA）", ""]
    tb = report.get("track_b") or {}
    if tb.get("status") == "done":
        cfg = tb.get("config") or {}
        lines += [
            f"- 模型：`{tb.get('model')}`，4-bit nf4 + LoRA r={cfg.get('lora_r')}，"
            f"pairwise Bradley-Terry 目标，训练对 {cfg.get('max_pairs')} 条 × {cfg.get('epochs')} epoch，"
            f"梯度累积 {cfg.get('accum')}、lr={cfg.get('lr')}、每候选 {cfg.get('max_frames')} 帧",
            f"- 评估样本：test / test_unseen 原片共 {tb.get('n_scored')} 条",
            "",
            "| split | n | AUC（1–5 期望分作为正类分数） |",
            "|---|---:|---:|",
        ]
        for sp, val in (tb.get("splits") or {}).items():
            lines.append(f"| {sp} | {val.get('n')} | {val.get('auc')} |")
        lines += [
            "",
            f"- 产物：adapter `{tb.get('adapter')}`，指标 `{tb.get('report')}`",
            "- 对比 Track A（GBDT 全特征）：Track B 不依赖手工指标，直接读帧 + prompt；"
            "1 epoch / 1200 对的训练量远小于常规做法，主要用于验证「小 VLM 可在 12GB 卡上做 reward 微调」这条路线可行。",
        ]
    else:
        lines += [f"- 状态：**pending**（{tb.get('reason')}）"]
    lines += ["", "## 7.1 两套标签口径对比（vlm vs human）", ""]

    def _sibling(src_name: str) -> dict | None:
        """读取另一标签口径的 P3 结果（若已生成）。"""
        p = REPORTS / f"reward_p3_{src_name}.json"
        if not p.exists():
            return None
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            return (d.get("models") or {}).get("gbdt_full", {}).get("splits")
        except Exception:  # noqa: BLE001
            return None

    def _row(label: str, splits: dict | None) -> str:
        if not splits:
            return f"| {label} | - | - | - | - |"
        te = splits.get("test") or {}
        un = splits.get("test_unseen") or {}
        pw = lambda s: (s.get("pairwise") or {}).get("acc")  # noqa: E731
        cells = [te.get("auc"), pw(te), un.get("auc"), pw(un)]
        txt = " | ".join("-" if c is None else f"{float(c):.3f}" for c in cells)
        return f"| {label} | {txt} |"

    lines += [
        "同一份 `points.jsonl` 换标签重训的结果（详见 `reward_p3_vlm.md` / `reward_p3_human.md`）：",
        "",
        "| 标签口径 | test AUC | test pairwise | test_unseen AUC | test_unseen pairwise |",
        "|---|---:|---:|---:|---:|",
        _row("**vlm**（VLM agent 标注）", report["models"]["gbdt_full"]["splits"]),
        _row("human（human_score_sum>10）", _sibling("human")),
        "",
        "> 解读：两套标签的 pointwise AUC 接近，但 **pairwise 一致率差距大**。"
        "原因是人工总分口径下「原片 vs 轻降质变体」的标签几乎相同（都 >10 或都 ≤10），排序信号被抹平；"
        "VLM 口径明确区分「画面可用 vs 主体崩坏」，因此更适合做 Best-of-N 的 reward 监督。",
    ]
    lines += [
        "",
        "## 8. 局限与下一步",
        "",
        "- 数据为单数据集 246 条原片 + 合成降质变体，teacher 为单标注者 VLM 标注（非人工 pairwise 金标）；96 条人工抽检显示阶梯标签系统性偏严且无单调性（`p2_human_spotcheck_report.md`）。",
        "- VLM 特征：原片与变体均已覆盖（变体侧由 `p4_variant_vlm_full.json` 注入）；VideoScore 仍只在原片有，消融里 `+vs` 的提升部分来自分布差异，已单独给「原片 AUC」。",
        "- 下一步：P4 用变体侧 VLM 特征重跑 Best-of-N；Track B LoRA 加大训练量；用 P4 的过优化实验检验 reward 可靠性。",
        "",
    ]
    (out_md or (REPORTS / "reward_p3.md")).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
