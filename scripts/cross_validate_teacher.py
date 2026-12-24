#!/usr/bin/env python3
"""第三方 VLM teacher 交叉验证：Qwen3-VL 的 T3.2 rubric 结果 vs agent 标注。

用途：P2-3 的「第三方 VLM teacher pending」项——用 GPU 上 Qwen3-VL-8B 对原片跑出的
rubric 分（`results/reports/p1_scores_all246.json`），与 agent 逐张审阅 contact sheet
产出的标注（`data/processed/vlm_annotations.jsonl`）做维度级一致性与 verdict 一致性检验。

不重新跑模型，只做统计。

用法：
  python scripts/cross_validate_teacher.py
  python scripts/cross_validate_teacher.py --p1 results/reports/p1_scores_full_all60.json

产出：results/reports/p2_teacher_crosscheck.{md,json}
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
PROCESSED = ROOT / "data" / "processed"

DIMS = ("prompt_alignment", "subject_consistency", "temporal_quality", "artifact_level")
LABELS = ("flicker", "subject_drift", "semantic_mismatch", "low_quality", "text_error")


def load_annotations(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if "clip_id" not in obj:
            continue
        out[obj["clip_id"]] = obj
    return out


def load_p1_vlm(path: Path) -> dict[str, dict]:
    """从 P1 全量报告里取每个 clip 的 T3.2 rubric 分与失败标签。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    for row in data.get("clips", []):
        clip_id = row["clip"]["clip_id"] if isinstance(row.get("clip"), dict) else row.get("clip_id")
        report = row.get("report") or {}
        dims = report.get("dimensions") or {}
        t32 = dims.get("T3.2_vlm_rubric") or {}
        if t32.get("raw") is None:
            continue
        det = t32.get("details") or {}
        out[clip_id] = {
            "scores": det.get("scores") or {},
            "mean_score": det.get("mean_score"),
            "failure_labels": det.get("failure_labels") or [],
            "parse_ok": det.get("parse_ok", True),
        }
    return out


def cohen_kappa(a: list[int], b: list[int]) -> float | None:
    if not a or len(set(a) | set(b)) < 2:
        return None
    n = len(a)
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pa1 = sum(a) / n
    pb1 = sum(b) / n
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", default="data/processed/vlm_annotations.jsonl")
    ap.add_argument("--p1", default="results/reports/p1_scores_all246.json")
    ap.add_argument("--out-json", default="results/reports/p2_teacher_crosscheck.json")
    ap.add_argument("--out-md", default="results/reports/p2_teacher_crosscheck.md")
    args = ap.parse_args()

    ann = load_annotations(ROOT / args.annotations)
    p1_path = ROOT / args.p1
    if not p1_path.exists():
        raise SystemExit(f"缺少 {p1_path}（先跑 scripts/run_p1_report.py --vlm-semantic）")
    vlm = load_p1_vlm(p1_path)

    common = sorted(set(ann) & set(vlm))
    print(f"[xcheck] agent={len(ann)} qwen={len(vlm)} 共同 clip={len(common)}", flush=True)
    if len(common) < 10:
        raise SystemExit("共同 clip 太少，无法做一致性检验")

    # ---- 维度级相关 ----
    dim_stats: dict[str, Any] = {}
    for d in DIMS:
        xs, ys = [], []  # xs=agent, ys=qwen
        for cid in common:
            a = (ann[cid].get("rubric_scores") or {}).get(d)
            b = (vlm[cid]["scores"] or {}).get(d)
            if a is None or b is None:
                continue
            xs.append(float(a))
            ys.append(float(b))
        if len(xs) >= 5 and len(set(xs)) > 1 and len(set(ys)) > 1:
            r = spearmanr(xs, ys)
            dim_stats[d] = {
                "n": len(xs),
                "rho": round(float(r.statistic), 4),
                "p": round(float(r.pvalue), 5),
                "agent_mean": round(float(np.mean(xs)), 3),
                "qwen_mean": round(float(np.mean(ys)), 3),
                "mean_abs_diff": round(float(np.mean(np.abs(np.array(xs) - np.array(ys)))), 3),
            }
        else:
            dim_stats[d] = {"n": len(xs), "rho": None, "p": None}

    # ---- verdict 二分类一致 ----
    pairs = [(cid, ann[cid].get("verdict"), (vlm[cid]["scores"] or {}).get("prompt_alignment")) for cid in common]
    a_use = [1 if v == "usable" else 0 for _, v, _ in pairs]
    # Qwen 无 verdict 输出：用 rubric 综合阈值近似（与 build_dataset 的合成规则一致）
    from videoqc.data.build_dataset import rubric_composite

    q_use: list[int] = []
    for cid in common:
        sc = vlm[cid]["scores"] or {}
        comp = rubric_composite(sc) if sc else None
        if comp is None:
            q_use.append(0)
            continue
        q_use.append(1 if round(comp) >= 3 else 0)
    agree = sum(1 for a, b in zip(a_use, q_use) if a == b) / len(common)
    tp = sum(1 for a, b in zip(a_use, q_use) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(a_use, q_use) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(a_use, q_use) if a == 1 and b == 0)
    tn = len(common) - tp - fp - fn

    # ---- 失败标签一致性（Jaccard per label）----
    label_stats: dict[str, Any] = {}
    for lab in LABELS:
        a_pos = {cid for cid in common if lab in (ann[cid].get("primary_labels") or []) + (ann[cid].get("secondary_labels") or [])}
        q_pos = {cid for cid in common if lab in (vlm[cid]["failure_labels"] or [])}
        inter = a_pos & q_pos
        union = a_pos | q_pos
        label_stats[lab] = {
            "agent_pos": len(a_pos),
            "qwen_pos": len(q_pos),
            "both": len(inter),
            "jaccard": round(len(inter) / len(union), 3) if union else None,
        }

    report: dict[str, Any] = {
        "p1_source": args.p1,
        "annotations": args.annotations,
        "n_agent": len(ann),
        "n_qwen": len(vlm),
        "n_common": len(common),
        "dimension_agreement": dim_stats,
        "usable_binary": {
            "agent_rule": "verdict == usable",
            "qwen_rule": "round(rubric_composite) >= 3",
            "agreement": round(agree, 4),
            "cohen_kappa": cohen_kappa(a_use, q_use),
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        },
        "label_overlap": label_stats,
    }

    out_json = ROOT / args.out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 第三方 VLM teacher 交叉验证（Qwen3-VL vs agent 标注）",
        "",
        f"> 数据：agent 标注 `{args.annotations}`（{len(ann)} 条）与 Qwen3-VL P1 结果 `{args.p1}`（{len(vlm)} 条）取交集 **{len(common)} 条**",
        "> 目的：验证「agent 充当 VLM 标注员」的 teacher 与独立第三方 VLM 的口径一致性，量化单标注者偏置。",
        "",
        "## 1. 维度级一致性（Spearman ρ）",
        "",
        "| 维度 | n | ρ | p | agent 均值 | Qwen 均值 | 平均绝对差 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for d, s in dim_stats.items():
        if s.get("rho") is None:
            lines.append(f"| {d} | {s['n']} | — | — | — | — | — |")
        else:
            lines.append(
                f"| {d} | {s['n']} | **{s['rho']}** | {s['p']} | {s['agent_mean']} | {s['qwen_mean']} | {s['mean_abs_diff']} |"
            )
    ub = report["usable_binary"]
    lines += [
        "",
        "## 2. usable 二分类一致",
        "",
        f"- agent 口径：`{ub['agent_rule']}`；Qwen 口径：`{ub['qwen_rule']}`",
        f"- 一致率 **{ub['agreement']}**，Cohen's **κ={ub['cohen_kappa']}**",
        f"- 混淆矩阵：TP={ub['confusion']['tp']} / FP={ub['confusion']['fp']} / FN={ub['confusion']['fn']} / TN={ub['confusion']['tn']}",
        "",
        "## 3. 失败标签重合（Jaccard）",
        "",
        "| 标签 | agent 标出 | Qwen 标出 | 双方都标 | Jaccard |",
        "|---|---:|---:|---:|---:|",
    ]
    for lab, s in label_stats.items():
        lines.append(f"| {lab} | {s['agent_pos']} | {s['qwen_pos']} | {s['both']} | {s['jaccard']} |")
    lines += [
        "",
        "## 4. 解读",
        "",
        "- 维度 ρ 反映两种 teacher 在同一评分尺度上的排序一致性；ρ 中等说明二者口径有差异但方向一致；",
        "- `artifact_level` 在 Qwen 侧已知易饱和（全量 60 条中 52/59 条给 5），若 ρ 低属预期；",
        "- 该报告只做交叉验证，不改变 P3/P4 主标签（仍以 agent 标注为主，`--label-source vlm`）。",
    ]
    (ROOT / args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[xcheck] 写出 {out_json} 与 {args.out_md}", flush=True)
    print(json.dumps({"agreement": ub["agreement"], "kappa": ub["cohen_kappa"],
                      "dims": {d: s.get("rho") for d, s in dim_stats.items()}}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
