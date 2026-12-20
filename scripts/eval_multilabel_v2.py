#!/usr/bin/env python3
"""按 v2 多标签口径重算 dev10 指标。

- 真值：`data/processed/p0_human_init.jsonl` 的 v2 标注；多标签集合 = primary ∪ secondary（candidate 不计入）。
- 指标：CLIP T2.1/T3.1、Qwen2.5-VL-3B / Qwen3-VL-4B / Qwen3-VL-8B 的标签级 P/R/F1 与分数 AUC。
- 输出：`results/reports/p1_multilabel_v2_eval.{md,json}`。
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data/processed/p0_human_init.jsonl"
T2T3 = ROOT / "results/reports/p1_t2t3_dev10.json"
VLM_REPORTS = [
    ("Qwen2.5-VL-3B", "results/reports/p1_vlm_dev10.json"),
    ("Qwen3-VL-4B", "results/reports/p1_vlm_dev10_qwen3vl4b.json"),
    ("Qwen3-VL-8B", "results/reports/p1_vlm_dev10_qwen3vl8b.json"),
]
OUT_MD = ROOT / "results/reports/p1_multilabel_v2_eval.md"
OUT_JSON = ROOT / "results/reports/p1_multilabel_v2_eval.json"

CORE_LABELS = ["subject_drift", "semantic_mismatch", "flicker", "low_quality", "text_error"]


def auc(pos: list[float], neg: list[float], *, lower_is_positive: bool) -> float | None:
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if lower_is_positive:
                wins += 1.0 if p < n else (0.5 if p == n else 0.0)
            else:
                wins += 1.0 if p > n else (0.5 if p == n else 0.0)
    return round(wins / (len(pos) * len(neg)), 3)


def prf(preds: dict[str, set[str]], truths: dict[str, set[str]], label: str) -> dict:
    cids = sorted(truths)
    tp = sum(1 for c in cids if label in preds.get(c, set()) and label in truths[c])
    fp = sum(1 for c in cids if label in preds.get(c, set()) and label not in truths[c])
    fn = sum(1 for c in cids if label not in preds.get(c, set()) and label in truths[c])
    prec = round(tp / (tp + fp), 3) if (tp + fp) else None
    rec = round(tp / (tp + fn), 3) if (tp + fn) else None
    f1 = round(2 * prec * rec / (prec + rec), 3) if (prec is not None and rec is not None and (prec + rec)) else (0.0 if (tp + fp + fn) else None)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1}


def confusion_from_pred(pred: set[str], truth: set[str]) -> dict:
    tp = len(pred & truth)
    fp = len(pred - truth)
    fn = len(truth - pred)
    tn = 10 - tp - fp - fn
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main() -> None:
    ann_rows = [json.loads(l) for l in ANN.read_text(encoding="utf-8").splitlines() if l.strip()]
    ann = {r["clip_id"]: r for r in ann_rows if "clip_id" in r}
    cids = sorted(ann)
    assert len(cids) == 10, len(cids)

    truth_primary = {c: set(ann[c].get("primary_labels") or []) for c in cids}
    truth_union = {c: truth_primary[c] | set(ann[c].get("secondary_labels") or []) for c in cids}
    usable = [c for c in cids if ann[c]["verdict"] == "usable"]

    # ---------- CLIP T2 / T3 ----------
    t2t3 = json.loads(T2T3.read_text(encoding="utf-8"))
    by_cid = {c["clip_id"]: c for c in t2t3["clips"]}
    t2_scores = {c: float(by_cid[c]["T2.1_frame_frame_similarity"]["raw"]) for c in cids}
    t3_scores = {c: float(by_cid[c]["T3.1_clip_i"]["raw"]) for c in cids}

    subj_pos_union = {c for c in cids if "subject_drift" in truth_union[c]}
    subj_pos_primary = {c for c in cids if "subject_drift" in truth_primary[c]}
    sem_pos_union = {c for c in cids if "semantic_mismatch" in truth_union[c]}
    sem_pos_primary = {c for c in cids if "semantic_mismatch" in truth_primary[c]}

    def clip_auc_and_flag(scores: dict[str, float], pos: set[str], neg_pool: set[str], thr: float | None = None) -> dict:
        pos_vals = [scores[c] for c in sorted(pos)]
        neg_vals = [scores[c] for c in sorted(neg_pool - pos)]
        d = {"pos": pos_vals, "neg": neg_vals, "auc_lower": auc(pos_vals, neg_vals, lower_is_positive=True)}
        if thr is not None:
            pred = {c for c in cids if scores[c] < thr}
            d[f"confusion_thr_{thr}"] = confusion_from_pred(pred, pos)
        return d

    t2_eval = {
        "positives_union": sorted(subj_pos_union),
        "negatives_all": sorted(set(cids) - subj_pos_union),
        "vs_all_union": clip_auc_and_flag(t2_scores, subj_pos_union, set(cids), thr=0.97),
        "vs_usable": clip_auc_and_flag(t2_scores, subj_pos_union, set(usable)),
        "vs_all_primary": clip_auc_and_flag(t2_scores, subj_pos_primary, set(cids)),
        "candidate_threshold_0.976": {
            "thr": 0.976,
            "confusion_union": confusion_from_pred(
                {c for c in cids if t2_scores[c] < 0.976}, subj_pos_union
            ),
        },
        "raw_by_clip": {c: t2_scores[c] for c in cids},
    }

    t3_eval = {
        "union": {
            "positives": sorted(sem_pos_union),
            "negatives": sorted(set(cids) - sem_pos_union),
            "auc_lower": auc(
                [t3_scores[c] for c in sorted(sem_pos_union)],
                [t3_scores[c] for c in sorted(set(cids) - sem_pos_union)],
                lower_is_positive=True,
            ),
            "raw_pos": [t3_scores[c] for c in sorted(sem_pos_union)],
            "raw_neg": [t3_scores[c] for c in sorted(set(cids) - sem_pos_union)],
        },
        "primary_only": {
            "positives": sorted(sem_pos_primary),
            "negatives": sorted(set(cids) - sem_pos_primary),
            "auc_lower": auc(
                [t3_scores[c] for c in sorted(sem_pos_primary)],
                [t3_scores[c] for c in sorted(set(cids) - sem_pos_primary)],
                lower_is_positive=True,
            ),
            "raw_pos": [t3_scores[c] for c in sorted(sem_pos_primary)],
            "raw_neg": [t3_scores[c] for c in sorted(set(cids) - sem_pos_primary)],
        },
        "raw_by_clip": {c: t3_scores[c] for c in cids},
    }

    # ---------- VLM ----------
    vlm_results = {}
    for mlabel, rel in VLM_REPORTS:
        rep = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        rby = {c["clip_id"]: c for c in rep["clips"]}
        scores = {c: rby[c]["vlm"].get("scores", {}) for c in cids}
        preds_union = {c: set(rby[c]["vlm"].get("failure_labels") or []) for c in cids}
        labels_union = {}
        labels_primary = {}
        for lab in CORE_LABELS:
            labels_union[lab] = prf(preds_union, truth_union, lab)
            labels_primary[lab] = prf(preds_union, truth_primary, lab)

        def score_auc(dim: str, lab: str, *, lower_is_positive: bool) -> dict:
            posv = [float(scores[c][dim]) for c in cids if lab in truth_union[c] and scores[c].get(dim) is not None]
            negv = [float(scores[c][dim]) for c in cids if lab not in truth_union[c] and scores[c].get(dim) is not None]
            return {
                "auc": auc(posv, negv, lower_is_positive=lower_is_positive),
                "pos": posv,
                "neg": negv,
            }

        score_aucs = {
            "subject_consistency": score_auc("subject_consistency", "subject_drift", lower_is_positive=True),
            "prompt_alignment": score_auc("prompt_alignment", "semantic_mismatch", lower_is_positive=True),
            "temporal_quality": score_auc("temporal_quality", "flicker", lower_is_positive=True),
            "artifact_level": score_auc("artifact_level", "low_quality", lower_is_positive=False),
        }

        exact = 0
        jaccards = []
        for c in cids:
            p = preds_union[c] & set(CORE_LABELS)
            t = truth_union[c] & set(CORE_LABELS)
            if p == t:
                exact += 1
            jaccards.append(1.0 if not p and not t else len(p & t) / len(p | t))
        vlm_results[mlabel] = {
            "report": rel,
            "model": rep.get("models", {}).get("vlm") or rby[cids[0]]["vlm"].get("model"),
            "labels_union": labels_union,
            "labels_primary_only": labels_primary,
            "score_aucs": score_aucs,
            "label_set_exact_match": exact,
            "label_set_mean_jaccard": round(sum(jaccards) / len(jaccards), 3),
            "predicted_labels": {c: sorted(preds_union[c]) for c in cids},
            "scores": {c: scores[c] for c in cids},
        }

    # 人类 rubric 分作上界参考
    human_aucs = {}
    for dim, lab, lower in [
        ("subject_consistency", "subject_drift", True),
        ("prompt_alignment", "semantic_mismatch", True),
        ("temporal_quality", "flicker", True),
        ("artifact_level", "low_quality", False),
    ]:
        posv = [float(ann[c]["rubric_scores"][dim]) for c in cids if lab in truth_union[c] and ann[c]["rubric_scores"].get(dim) is not None]
        negv = [float(ann[c]["rubric_scores"][dim]) for c in cids if lab not in truth_union[c] and ann[c]["rubric_scores"].get(dim) is not None]
        human_aucs[dim] = {"auc": auc(posv, negv, lower_is_positive=lower), "pos": posv, "neg": negv}

    payload = {
        "schema": "multilabel_v2_dev10",
        "n_clips": len(cids),
        "label_rule": "union = primary_labels ∪ secondary_labels (candidate excluded)",
        "label_counts_union": dict(Counter(l for c in cids for l in truth_union[c])),
        "verdict_counts": dict(Counter(ann[c]["verdict"] for c in cids)),
        "confirmed_clips": sorted(c for c in cids if ann[c].get("human_confirmed")),
        "clips": {
            c: {
                "verdict": ann[c]["verdict"],
                "primary": sorted(truth_primary[c]),
                "secondary": sorted(ann[c].get("secondary_labels") or []),
                "union": sorted(truth_union[c]),
                "candidate": ann[c].get("candidate_labels") or [],
                "rubric_scores": ann[c].get("rubric_scores"),
                "T2.1": t2_scores[c],
                "T3.1": t3_scores[c],
            }
            for c in cids
        },
        "clip_T2T3": {"T2.1": t2_eval, "T3.1": t3_eval},
        "vlm": vlm_results,
        "human_rubric_auc_upper_ref": human_aucs,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ---------- Markdown ----------
    L = []
    L.append("# dev10 多标签口径（v2）指标重算")
    L.append("")
    L.append("> 真值：`data/processed/p0_human_init.jsonl` v2 标注；多标签集合 = **primary ∪ secondary**（`candidate` 不计入）。")
    L.append("> 已确认：`2000623=usable`、`6004924/4000159=bad`、`0000037=usable`；v2 复评由 `assistant_frame_review` 完成、其余 6 条待人工确认/二标，n=10 仅作方向验证。")
    L.append(f"> 标签分布（union）：`{payload['label_counts_union']}`；verdict：`{payload['verdict_counts']}`。")
    L.append("")
    L.append("## 1. 每条 clip 的 v2 真值与分数")
    L.append("")
    L.append("| clip | verdict | primary | secondary | union | candidate | rubric pa/sc/tq/art | T2.1 raw | T3.1 raw |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for c in cids:
        r = ann[c]
        rs = r.get("rubric_scores") or {}
        L.append(
            f"| {c.replace('vf_test_', '')} | {r['verdict']} | {sorted(truth_primary[c])} | "
            f"{sorted(r.get('secondary_labels') or [])} | {sorted(truth_union[c])} | {r.get('candidate_labels') or []} | "
            f"{rs.get('prompt_alignment')}/{rs.get('subject_consistency')}/{rs.get('temporal_quality')}/{rs.get('artifact_level')} | "
            f"{t2_scores[c]:.4f} | {t3_scores[c]:.4f} |"
        )

    L.append("")
    L.append("## 2. CLIP 指标（T2.1 / T3.1）")
    L.append("")
    L.append("### T2.1 `frame_frame_similarity`（越低越像 subject_drift）")
    L.append("")
    L.append("| 评估口径 | 正样本 | 负样本 | AUC(lower) | 阈值 0.97 混淆 (TP/FP/FN/TN) |")
    L.append("|---|---|---|---|---|")
    v = t2_eval["vs_all_union"]
    c97 = v["confusion_thr_0.97"]
    L.append(f"| **union vs 全部负样本** | {len(subj_pos_union)} ({sorted(x.replace('vf_test_','') for x in subj_pos_union)}) | {len(set(cids)-subj_pos_union)} | **{v['auc_lower']}** | {c97['tp']}/{c97['fp']}/{c97['fn']}/{c97['tn']} |")
    u = t2_eval["vs_usable"]
    # 阈值在 pos ∪ usable 子集上的混淆：FP 只统计 usable 被误标的数量
    usable_pred = {c for c in usable if t2_scores[c] < 0.97}
    pos_pred = {c for c in subj_pos_union if t2_scores[c] < 0.97}
    cu = {
        "tp": len(pos_pred & subj_pos_union),
        "fp": len(usable_pred),
        "fn": len(subj_pos_union - pos_pred),
        "tn": len(set(usable) - usable_pred),
    }
    L.append(f"| union vs usable | {len(subj_pos_union)} | {len(usable)} | **{u['auc_lower']}** | {cu['tp']}/{cu['fp']}/{cu['fn']}/{cu['tn']} |")
    pr = t2_eval["vs_all_primary"]
    L.append(f"| primary-only vs 全部（旧口径对照） | {len(subj_pos_primary)} | {10-len(subj_pos_primary)} | {pr['auc_lower']} | — |")
    c976 = t2_eval["candidate_threshold_0.976"]["confusion_union"]
    L.append("")
    L.append(
        f"- 正样本 raw：`{[round(t2_scores[c],4) for c in sorted(subj_pos_union)]}`；负样本 raw 最小 `{min(t2_scores[c] for c in cids if c not in subj_pos_union):.4f}` → **v2 下完全分离（AUC=1.0）**。"
    )
    L.append(
        f"- 现配置阈值 `0.97`：TP {c97['tp']}/4（漏 `4000159` raw 0.9721）；若暂用候选阈值 `0.976`：`TP/FP/FN/TN={c976['tp']}/{c976['fp']}/{c976['fn']}/{c976['tn']}`（n=10 过拟合风险，仅建议）。"
    )

    L.append("")
    L.append("### T3.1 `clip_i`（更低 → semantic_mismatch）")
    L.append("")
    L.append("| 评估口径 | 正样本 | 负样本 | AUC(lower) | 正样本 raw | 负样本 raw |")
    L.append("|---|---|---|---|---|---|")
    for key, name in [("union", "**union**"), ("primary_only", "primary-only（旧口径）")]:
        e = t3_eval[key]
        L.append(
            f"| {name} | {len(e['positives'])} ({[x.replace('vf_test_','') for x in e['positives']]}) | {len(e['negatives'])} | "
            f"**{e['auc_lower']}** | {[round(x,4) for x in e['raw_pos']]} | {[round(x,4) for x in e['raw_neg']]} |"
        )
    L.append("")
    L.append("- T3.1 在 union 口径下仍无法分离（`0000037` 为 usable+secondary semantic_mismatch，CLIP-I 未识别身份/动作语义；`4000159` raw 0.3248 高于部分负样本）。")

    L.append("")
    L.append("## 3. VLM 标签级指标（union 口径）")
    L.append("")
    for lab in ["semantic_mismatch", "subject_drift", "flicker", "low_quality", "text_error"]:
        L.append(f"### {lab}（union 正样本 {payload['label_counts_union'].get(lab, 0)} 条）")
        L.append("")
        L.append("| 模型 | TP | FP | FN | Precision | Recall | F1 |")
        L.append("|---|---|---|---|---|---|---|")
        for mlabel in vlm_results:
            r = vlm_results[mlabel]["labels_union"][lab]
            L.append(f"| {mlabel} | {r['tp']} | {r['fp']} | {r['fn']} | {r['precision']} | {r['recall']} | {r['f1']} |")
        L.append("")

    L.append("### 旧口径（primary-only）对照：semantic_mismatch")
    L.append("")
    L.append("| 模型 | TP | FP | FN | Precision | Recall | F1 |")
    L.append("|---|---|---|---|---|---|---|")
    for mlabel in vlm_results:
        r = vlm_results[mlabel]["labels_primary_only"]["semantic_mismatch"]
        L.append(f"| {mlabel} | {r['tp']} | {r['fp']} | {r['fn']} | {r['precision']} | {r['recall']} | {r['f1']} |")
    L.append("")

    L.append("### 标签集合一致性（union，5 类核心标签）")
    L.append("")
    L.append("| 模型 | exact match (条/10) | mean Jaccard |")
    L.append("|---|---|---|")
    for mlabel in vlm_results:
        r = vlm_results[mlabel]
        L.append(f"| {mlabel} | {r['label_set_exact_match']}/10 | {r['label_set_mean_jaccard']} |")
    L.append("")

    L.append("## 4. VLM 分数 AUC（union 口径）")
    L.append("")
    L.append("| 模型 | subject_consistency → subject_drift (lower) | prompt_alignment → semantic_mismatch (lower) | temporal_quality → flicker (lower) | artifact_level → low_quality (higher) |")
    L.append("|---|---|---|---|---|")
    for mlabel in vlm_results:
        a = vlm_results[mlabel]["score_aucs"]
        L.append(
            f"| {mlabel} | {a['subject_consistency']['auc']} | {a['prompt_alignment']['auc']} | "
            f"{a['temporal_quality']['auc']} | {a['artifact_level']['auc']} |"
        )
    ha = human_aucs
    L.append(
        f"| *人工 v2 rubric 分（上界参考）* | {ha['subject_consistency']['auc']} | {ha['prompt_alignment']['auc']} | "
        f"{ha['temporal_quality']['auc']} | {ha['artifact_level']['auc']} |"
    )
    L.append("")

    L.append("## 5. 关键结论")
    L.append("")
    L.append("1. **subject_drift：T2.1 CLIP 帧间相似度在 v2 多标签口径下完美分离**（AUC=1.0；4 条正样本 raw 0.8427–0.9721 vs 6 条负样本 0.9793–0.9965；vs usable 5 条同样 1.0）。旧口径 AUC 0.875 的主因是把 `2000623` 当正样本（实际复核为 usable）、把 `4000159` 当负样本；v2 修正后标签与 CLIP 信号一致。现阈值 0.97 漏 `4000159`（raw 0.9721），候选阈值 0.976 可达 TP4/FP0。")
    L.append("2. **semantic_mismatch：多标签口径把 6 条都算正样本（含 usable `0000037` 的次要问题）后，Qwen3-VL-8B 标签级 P/R=1.0（6/6 且 0 FP）**；Qwen3-VL-4B P=1.0/R=0.833（漏 `0000037`）；Qwen2.5-VL-3B P=1.0/R=0.5（漏 `1002899/8000234/5000831`）。旧 primary-only 口径下 4B 的 3 条（8B 的 4 条）FP 实际都是 union 正样本，说明此前“语义对齐只能当特征”的判断偏保守；Qwen3-8B 的语义标签已可直接做 dev10 分类，但 n=10 仍需扩标复核。")
    L.append("3. **subject_drift 仍是 VLM 短板**：分数 AUC 最高为 Qwen3-VL-4B 0.750（Qwen2.5 3B 0.646、Qwen3 8B 0.625）；标签 F1 最高为 Qwen2.5 3B（TP2/FP1/FN2，F1 0.571），8B 0/4 召回。与上一轮结论一致：主体漂移交给 T2.1，VLM 不用来当主体门禁。")
    L.append("4. **flicker / low_quality**：flicker 的 temporal_quality 分数 AUC：Qwen3 4B/8B = 1.0、Qwen2.5 3B = 0.563；标签级 8B TP1/FP0/FN1（漏 `1002899`，其 tq=4）。low_quality：4B 全标（TP3/FP7/F1 0.462）、8B 只标 `6004924`（TP1/FP0/FN2）。`text_error` 真值 0 条，4B/8B 都在 `6004924` 误报（图库水印）→ 需在 VLM prompt 中明确水印不计。")
    L.append("5. **口径提醒**：`candidate` 不计入任何指标；n=10 且 6 条 v2 复评待人工确认/二标，AUC 与阈值仅作方向；`p1_vlm_dev10*.{md,json}` 等历史报告仍为 v1 标签口径，后续引用以本报告为准。")
    L.append("")

    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", OUT_MD, OUT_JSON)
    print("label counts union", payload["label_counts_union"])
    print("T2 union vs all AUC", v["auc_lower"], "vs usable", u["auc_lower"], "thr0.97", c97, "thr0.976", c976)
    print("T3 union AUC", t3_eval["union"]["auc_lower"], "primary", t3_eval["primary_only"]["auc_lower"])
    for m in vlm_results:
        r = vlm_results[m]
        print(m, "sem", r["labels_union"]["semantic_mismatch"], "| subj", r["labels_union"]["subject_drift"], "| aucs", {k: x["auc"] for k, x in r["score_aucs"].items()})


if __name__ == "__main__":
    main()
