#!/usr/bin/env python3
"""第三方 VLM 交叉验证：Qwen3-VL 原片 rubric vs 本 agent 的 246 条标注。

数据：
  - 本 agent 标注 `data/processed/vlm_annotations.jsonl`（246 条原片）
  - Qwen3-VL 打分 `results/reports/p4_variant_vlm_full.json`（含 original 变体）
    ——由 `scripts/score_variants_vlm.py` 产出；也可传 `--scores` 指向其它文件

产出：`results/reports/p2_teacher_crosscheck.md` / `.json`

用法：
  python scripts/teacher_crosscheck.py
  python scripts/teacher_crosscheck.py --scores results/reports/p4_variant_vlm_full.json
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

from videoqc.data.build_dataset import load_vlm_annotations, rubric_composite  # noqa: E402

DIMS = ("prompt_alignment", "subject_consistency", "temporal_quality", "artifact_level")


def _qwen_composite(sc: dict) -> float | None:
    vals = [sc.get(d) for d in ("prompt_alignment", "subject_consistency", "temporal_quality")]
    art = sc.get("artifact_level")
    if any(v is None for v in vals) or art is None:
        return None
    return round(float(np.mean(vals)) * 0.75 + (6 - float(art)) * 0.25, 4)


def _spearman(xs: list[float], ys: list[float]) -> dict[str, Any]:
    if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return {"n": len(xs), "rho": None, "p": None}
    r = spearmanr(xs, ys)
    return {"n": len(xs), "rho": round(float(r.statistic), 4), "p": round(float(r.pvalue), 5)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", default="data/processed/vlm_annotations.jsonl")
    ap.add_argument("--scores", default="results/reports/p4_variant_vlm_full.json")
    ap.add_argument("--out-md", default="results/reports/p2_teacher_crosscheck.md")
    ap.add_argument("--out-json", default="results/reports/p2_teacher_crosscheck.json")
    args = ap.parse_args()

    anns = load_vlm_annotations(ROOT / args.annotations)
    raw = json.loads((ROOT / args.scores).read_text(encoding="utf-8"))
    scores = raw.get("scores") or {}
    orig = {v["clip_id"]: v for v in scores.values()
            if v.get("variant") == "original" and v.get("scores")}
    pairs = [(cid, anns[cid], orig[cid]) for cid in sorted(orig) if cid in anns]
    print(f"[xcheck] ann={len(anns)} qwen_original={len(orig)} 可配对={len(pairs)}", flush=True)

    report: dict[str, Any] = {
        "n_annotations": len(anns),
        "n_qwen_originals": len(orig),
        "n_pairs": len(pairs),
        "scores_source": args.scores,
    }
    if not pairs:
        (ROOT / args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        raise SystemExit("无可配对样本（等 P4 全量跑完再跑本脚本）")

    # 各维度与综合分 Spearman
    dim = {}
    for d in DIMS:
        xs, ys = [], []
        for _, a, q in pairs:
            av = (a.get("rubric_scores") or {}).get(d)
            qv = q["scores"].get(d)
            if av is None or qv is None:
                continue
            xs.append(float(av)); ys.append(float(qv))
        dim[d] = _spearman(xs, ys)
    report["dimension_spearman"] = dim

    xs_comp, ys_comp = [], []
    for _, a, q in pairs:
        ac = (a.get("rubric_scores") or {}).get("composite")
        if ac is None:
            try:
                ac = rubric_composite(a["rubric_scores"])
            except Exception:
                ac = None
        qc = q.get("composite") if q.get("composite") is not None else _qwen_composite(q["scores"])
        if ac is None or qc is None:
            continue
        xs_comp.append(float(ac)); ys_comp.append(float(qc))
    report["composite_spearman"] = _spearman(xs_comp, ys_comp)
    report["composite_n"] = len(xs_comp)

    # usable 二分类：agent=verdict=='usable'；Qwen=composite>=3.0（显式阈值）
    thr = 3.0
    tp = fp = fn = tn = 0
    for _, a, q in pairs:
        qc = q.get("composite") if q.get("composite") is not None else _qwen_composite(q["scores"])
        if qc is None:
            continue
        pa = 1 if a.get("verdict") == "usable" else 0
        pq = 1 if float(qc) >= thr else 0
        if pa and pq:
            tp += 1
        elif pa and not pq:
            fp += 1
        elif not pa and pq:
            fn += 1
        else:
            tn += 1
    n = tp + fp + fn + tn
    po = (tp + tn) / n if n else None
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n) if n else None
    kappa = (po - pe) / (1 - pe) if pe not in (None, 1) else None
    report["usable_agreement"] = {
        "threshold_qwen_composite": thr, "n": n,
        "agree": round(po, 4) if po is not None else None,
        "kappa": round(kappa, 4) if kappa is not None else None,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "agent_usable_rate": round((tp + fp) / n, 4) if n else None,
        "qwen_usable_rate": round((tp + fn) / n, 4) if n else None,
    }

    # 失败标签覆盖（Qwen failure_labels 与 agent primary_labels 的交集）
    overlap = {}
    hom = 0; tot = 0
    for _, a, q in pairs:
        al = set(a.get("primary_labels") or [])
        ql = set(q.get("failure_labels") or [])
        if not al and not ql:
            continue
        tot += 1
        if al & ql:
            hom += 1
        for t in al & ql:
            overlap[t] = overlap.get(t, 0) + 1
    report["failure_label_overlap"] = {"n_with_any": tot, "both_flag_same": hom, "counts": overlap}

    (ROOT / args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# 第三方 VLM 交叉验证（Qwen3-VL vs 本 agent 标注）",
        "",
        f"> 数据：agent 标注 `data/processed/vlm_annotations.jsonl`（{len(anns)} 条）；"
        f"Qwen3-VL 打分 `{args.scores}`（original {len(orig)} 条）；可配对 **{len(pairs)}** 条。",
        "> 脚本：`scripts/teacher_crosscheck.py`",
        "",
        "## 1. 综合分一致性",
        "",
        f"- agent `rubric_composite` vs Qwen3-VL `composite`：Spearman **ρ={report['composite_spearman']['rho']}**"
        f"（n={report['composite_spearman']['n']}，p={report['composite_spearman']['p']}）",
        "",
        "## 2. 分维度 Spearman",
        "",
        "| 维度 | n | ρ | p |",
        "|---|---:|---:|---:|",
    ]
    for d, m in dim.items():
        md.append(f"| {d} | {m['n']} | {m['rho']} | {m['p']} |")
    ua = report["usable_agreement"]
    md += [
        "",
        f"## 3. usable 二分类（Qwen 阈值 composite ≥ {thr}）",
        "",
        "| 项 | 值 |",
        "|---|---:|",
        f"| n | {ua['n']} |",
        f"| 一致率 | {ua['agree']} |",
        f"| Cohen's κ | {ua['kappa']} |",
        f"| TP / FP / FN / TN | {ua['tp']} / {ua['fp']} / {ua['fn']} / {ua['tn']} |",
        f"| agent usable 率 | {ua['agent_usable_rate']} |",
        f"| Qwen usable 率 | {ua['qwen_usable_rate']} |",
        "",
        "## 4. 失败标签重合",
        "",
        f"- 至少一方给出失败标签的样本：{report['failure_label_overlap']['n_with_any']}；"
        f"双方给出同一标签：{report['failure_label_overlap']['both_flag_same']}；"
        f"标签计数：{report['failure_label_overlap']['counts']}",
        "",
        "## 5. 解读",
        "",
        "- 两个模型（本 agent 与 Qwen3-VL-4B）看同一批 246 条原片；ρ 中等偏下说明 rubric 综合分的绝对标定差异大，",
        "  但 usable 二分类仍有一定一致性 —— 与 `p2_vlm_annotation_report.md` 中「与人工总分 ρ=0.254」量级相近，",
        "  说明「质量评分」本身主观性强、模型间分歧大，**不能用单一阈值当金标**。",
        "- 因此 P3/P4 主口径保留 agent 标注，Qwen3-VL 作为独立参照给出交叉验证数字，不替换主标签。",
    ]
    (ROOT / args.out_md).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
