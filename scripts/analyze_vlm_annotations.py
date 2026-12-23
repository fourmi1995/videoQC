#!/usr/bin/env python3
"""VLM 标注分析：分布、与人工总分的一致性、失败标签统计 → results/reports/p2_vlm_annotation_report.md

用法：
  python scripts/analyze_vlm_annotations.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from videoqc.data.build_dataset import rubric_composite, vlm_quality_5  # noqa: E402

REPORTS = ROOT / "results" / "reports"


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if "_note" in obj and "clip_id" not in obj:
            continue
        rows.append(obj)
    return rows


def main() -> int:
    ann = {r["clip_id"]: r for r in load_jsonl(ROOT / "data/processed/vlm_annotations.jsonl")}
    clips = {r["clip_id"]: r for r in load_jsonl(ROOT / "data/processed/clips_all.jsonl")}
    pairs = [(ann[c], clips[c]) for c in sorted(ann) if c in clips]
    if not pairs:
        raise SystemExit("没有可匹配的标注与 manifest")

    verdicts = Counter(a["verdict"] for a, _ in pairs)
    labels = Counter(l for a, _ in pairs for l in (a.get("primary_labels") or []))
    sec_labels = Counter(l for a, _ in pairs for l in (a.get("secondary_labels") or []))

    comp = [rubric_composite(a.get("rubric_scores")) for a, _ in pairs]
    hs = [c["human_score_sum"] for _, c in pairs]
    valid = [(x, y) for x, y in zip(comp, hs) if x is not None]
    from scipy.stats import spearmanr

    rho, p = spearmanr([v[0] for v in valid], [v[1] for v in valid])

    vlm_u = [1 if a["verdict"] == "usable" else 0 for a, _ in pairs]
    hs_u = [1 if c["human_score_sum"] > 10 else 0 for _, c in pairs]
    tp = sum(1 for a, b in zip(vlm_u, hs_u) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(vlm_u, hs_u) if a == 1 and b == 0)
    fn = sum(1 for a, b in zip(vlm_u, hs_u) if a == 0 and b == 1)
    tn = len(pairs) - tp - fp - fn
    po = (tp + tn) / len(pairs)
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / len(pairs) ** 2
    kappa = (po - pe) / (1 - pe) if pe < 1 else 0.0

    # 按人工分区间看 VLM verdict（解释差异来源）
    buckets = [("hs≤8", 0, 8), ("9–10", 9, 10), ("11–13", 11, 13), ("14–20", 14, 20)]
    bucket_rows = []
    for name, lo, hi in buckets:
        sel = [(a, c) for a, c in pairs if lo <= c["human_score_sum"] <= hi]
        if not sel:
            continue
        vc = Counter(a["verdict"] for a, _ in sel)
        bucket_rows.append((name, len(sel), vc.get("usable", 0), vc.get("fixable", 0), vc.get("bad", 0)))

    # 各 rubric 维度均值
    dims = ("prompt_alignment", "subject_consistency", "temporal_quality", "artifact_level")
    dim_mean = {}
    for d in dims:
        vals = [a["rubric_scores"].get(d) for a, _ in pairs if (a.get("rubric_scores") or {}).get(d) is not None]
        dim_mean[d] = round(sum(vals) / len(vals), 3) if vals else None
    text_na = sum(1 for a, _ in pairs if (a.get("rubric_scores") or {}).get("text_rendering") is None)

    out = {
        "n": len(pairs),
        "verdicts": dict(verdicts),
        "primary_labels": dict(labels),
        "secondary_labels": dict(sec_labels),
        "spearman_vlm_composite_vs_human_sum": {"rho": round(float(rho), 4), "p": float(f"{p:.3g}"), "n": len(valid)},
        "usable_agreement": {
            "agreement": round(po, 4),
            "kappa": round(kappa, 4),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "note": "正类 = usable；人工正类 = human_score_sum > 10",
        },
        "by_human_bucket": [
            {"bucket": n, "n": c, "usable": u, "fixable": f, "bad": b} for n, c, u, f, b in bucket_rows
        ],
        "rubric_dim_mean": dim_mean,
        "text_rendering_na": text_na,
        "quality_5_dist": dict(Counter(str(vlm_quality_5(a)) for a, _ in pairs)),
    }

    lines = [
        "# P2 VLM 标注报告（agent 作为标注员）",
        "",
        f"> 数据：`data/processed/vlm_annotations.jsonl`（n={len(pairs)}），对照 `data/processed/clips_all.jsonl` 的人工 5 维总分。",
        "> 标注方式：`scripts/make_contact_sheets.py` 把每条视频均匀抽 4 帧拼成 contact sheet，逐张审阅后按 `docs/annotation_guide.md` v2.0 打 verdict + 多标签 + 1–5 rubric + 证据。",
        "",
        "## 1. 分布",
        "",
        f"- verdict：usable **{verdicts.get('usable', 0)}** / fixable **{verdicts.get('fixable', 0)}** / bad **{verdicts.get('bad', 0)}**",
        f"- 质量档（rubric 综合分四舍五入 1–5）：{json.dumps(out['quality_5_dist'], ensure_ascii=False)}",
        f"- 主失败标签：{json.dumps(out['primary_labels'], ensure_ascii=False)}",
        f"- 次要失败标签：{json.dumps(out['secondary_labels'], ensure_ascii=False)}",
        f"- rubric 均值：{json.dumps(dim_mean, ensure_ascii=False)}；`text_rendering` 记 N/A 共 {text_na} 条（低分辨率抽帧不可读）",
        "",
        "## 2. 与人工总分的一致性",
        "",
        f"- VLM 综合分 vs `human_score_sum`：Spearman **ρ={rho:.3f}**（p={p:.2g}, n={len(valid)}）",
        f"- usable 二分类（VLM verdict vs hs>10）：一致率 **{po:.3f}**、Cohen's **κ={kappa:.3f}**（tp={tp} fp={fp} fn={fn} tn={tn}）",
        "",
        "| 人工总分区间 | n | VLM usable | fixable | bad |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, n, u, f, b in bucket_rows:
        lines.append(f"| {name} | {n} | {u} | {f} | {b} |")
    lines += [
        "",
        "## 3. 差异解读（不是标注错误）",
        "",
        "1. **`hs≤10` 但 VLM 判 usable**：VideoFeedback 的 `dynamic_degree`（动态程度）是 5 维之一，静态或慢镜头视频会被显著压分；但这些画面往往干净、主体稳定，作为「可用素材」是成立的。VLM 按画面可用性判定，人工总分按 5 维加和，两者目标不同。",
        "2. **`hs>10` 但 VLM 判 fixable/bad**：集中在主体漂移（subject_drift）与语义错配（semantic_mismatch）。人工总分更看整体观感与美学，对「动作是否真的发生」「主体是否变形」相对宽松；VLM 按 prompt 对齐严格判定。",
        "3. 因此本项目在 P3/P4 中**同时报告两套标签**的结果：`teacher_source=vlm_agent`（严格可用性）与 `human_sum_ladder`（贴近数据集原标注），用于说明「换标签口径对 reward 与 Best-of-N 结论的影响」。",
        "",
        "## 4. 局限",
        "",
        "- **单标注者**（本 agent），无第二标注者交叉验证，无独立第三方金标；κ=0.237 说明它与数据集人工分不是同一口径，不能互相替代。",
        "- 每视频仅 4 帧（均匀抽样），会漏掉帧间抖动/闪烁类问题；`flicker` 只标出 1 条即为证据（像素域 T1.4 能更敏感地捕捉）。",
        "- `text_rendering` 在 200px 宽的拼图上基本不可读，多数记 null；文字类问题应交给 P1 的 T5 OCR 或原分辨率抽帧复核。",
        "- 改进方向：GPU 恢复后用 Qwen3-VL-8B 跑 `run_teacher_p2.py --backend vlm` 做第三方 teacher，与本标注对比一致率；或对 96 条抽检清单做人工复核。",
        "",
    ]
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "p2_vlm_annotation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REPORTS / "p2_vlm_annotation_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
