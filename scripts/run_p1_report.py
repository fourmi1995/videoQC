#!/usr/bin/env python3
"""对 manifest 中的 P1 视频批量打分，生成 JSON + Markdown 报告。

用法：
  python scripts/run_p1_report.py
  python scripts/run_p1_report.py --manifest data/processed/clips.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from videoqc.pipeline import score_video  # noqa: E402

KEY_METRICS = [
    ("T1.1_frame_ssim", "ssim"),
    ("T1.2_flow_warp_error", "flow_err"),
    ("T1.3_temporal_jitter", "jitter"),
    ("T1.4_flicker", "flicker"),
    ("T4.1_sharpness", "sharp"),
    ("T4.2_frozen_ratio", "frozen"),
    ("T4.3_exposure", "luma"),
    ("T3.2_vlm_rubric", "vlm_pa"),
]


def load_manifest(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if "_note" in obj:
            continue
        rows.append(obj)
    return rows


def _summ(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "min": None, "max": None, "n": 0}
    return {
        "mean": round(sum(values) / len(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "n": len(values),
    }


def spearman(xs: list[float], ys: list[float]):
    try:
        from scipy.stats import spearmanr

        rho, p = spearmanr(xs, ys)
        return {"rho": None if rho != rho else round(float(rho), 3), "p": round(float(p), 3)}
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/clips.jsonl")
    ap.add_argument("--out-json", default="results/reports/p1_scores.json")
    ap.add_argument("--out-md", default="results/reports/p1_report.md")
    ap.add_argument("--config", default="configs/metrics.yaml")
    ap.add_argument(
        "--vlm-semantic",
        action="store_true",
        help="启用 T3.2 Qwen3-VL-8B 语义/rubric 检测（12 帧 + 3 采样 + evidence-first；prompt_alignment≤2→semantic_mismatch；需 GPU/权重）",
    )
    args = ap.parse_args()

    manifest_path = ROOT / args.manifest
    clips = load_manifest(manifest_path)
    if not clips:
        raise SystemExit(f"manifest 为空: {manifest_path}")

    results: list[dict] = []
    t0 = time.time()
    for i, clip in enumerate(clips, 1):
        video = ROOT / clip["video"]
        t1 = time.time()
        report = score_video(
            video,
            prompt=clip.get("prompt"),
            config_path=args.config,
            vlm=True if args.vlm_semantic else None,
        )
        d = report.to_dict()
        results.append({"clip": clip, "report": d})
        print(f"[{i}/{len(clips)}] {clip['clip_id']}  {time.time() - t1:.1f}s  "
              f"frames={d['meta']['frames_used']}")

    # aggregate
    summary: dict[str, dict] = {}
    for dim_name, _ in KEY_METRICS:
        vals = [
            r["report"]["dimensions"][dim_name]["raw"]
            for r in results
            if dim_name in r["report"]["dimensions"]
            and r["report"]["dimensions"][dim_name]["raw"] is not None
            and r["report"]["dimensions"][dim_name]["flag"] != "unavailable"
        ]
        summary[dim_name] = _summ(vals)

    flag_counts: dict[str, int] = {}
    vlm_flags: dict[str, int] = {}
    vlm_labels_count: dict[str, int] = {}
    vlm_model = None
    for r in results:
        for d in r["report"]["dimensions"].values():
            f = d.get("flag")
            if f and f != "unavailable":
                flag_counts[f] = flag_counts.get(f, 0) + 1
        t32 = r["report"]["dimensions"].get("T3.2_vlm_rubric") or {}
        if t32.get("raw") is not None:
            if t32.get("flag") and t32["flag"] != "unavailable":
                vlm_flags[t32["flag"]] = vlm_flags.get(t32["flag"], 0) + 1
            for lab in (t32.get("details") or {}).get("failure_labels") or []:
                vlm_labels_count[lab] = vlm_labels_count.get(lab, 0) + 1
            vlm_model = vlm_model or r["report"]["meta"].get("models", {}).get("vlm")
    vlm_enabled = vlm_model is not None or args.vlm_semantic

    # exploratory sanity: human temporal_consistency vs temporal metrics; visual_quality vs sharpness
    human_tc = [float(r["clip"]["human_scores"].get("temporal_consistency", 0)) for r in results]
    human_vq = [float(r["clip"]["human_scores"].get("visual_quality", 0)) for r in results]
    human_dd = [float(r["clip"]["human_scores"].get("dynamic_degree", 0)) for r in results]
    correlations: dict[str, dict | None] = {}
    for dim_name in ["T1.1_frame_ssim", "T1.2_flow_warp_error", "T1.3_temporal_jitter", "T1.4_flicker"]:
        xs = [r["report"]["dimensions"][dim_name]["raw"] for r in results]
        if all(v is not None for v in xs):
            correlations[f"human_temporal_consistency_vs_{dim_name}"] = spearman(human_tc, [float(v) for v in xs])
    for dim_name in ["T4.1_sharpness", "T4.2_frozen_ratio"]:
        xs = [r["report"]["dimensions"][dim_name]["raw"] for r in results]
        if all(v is not None for v in xs):
            correlations[f"human_visual_quality_vs_{dim_name}"] = spearman(human_vq, [float(v) for v in xs])
    for dim_name in ["T1.3_temporal_jitter", "T4.2_frozen_ratio"]:
        xs = [r["report"]["dimensions"][dim_name]["raw"] for r in results]
        if all(v is not None for v in xs):
            correlations[f"human_dynamic_degree_vs_{dim_name}"] = spearman(human_dd, [float(v) for v in xs])

    out_json = ROOT / args.out_json
    out_md = ROOT / args.out_md
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    if vlm_enabled:
        pipeline_note = (
            "P1 主评估：T1/T4/T6 像素域指标 + T3.2 Qwen3-VL-8B 语义/rubric 检测"
            "（12 帧 + 3 采样 + evidence-first；prompt_alignment≤2 → semantic_mismatch）；T2/T3.1/T5 视依赖可用"
        )
    else:
        pipeline_note = (
            "P1 主评估：T1/T4/T6 像素域指标；T2/T3.1 需 CLIP 权重；"
            "T3.2 语义检测未启用（加 --vlm-semantic 或配置 vlm_judge.enabled=true）；T5 待 OCR"
        )
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "manifest": args.manifest,
        "n_clips": len(results),
        "elapsed_s": round(time.time() - t0, 2),
        "pipeline_note": pipeline_note,
        "vlm_semantic": {
            "enabled": vlm_enabled,
            "model": vlm_model,
            "flagged": vlm_flags,
            "labels_count": vlm_labels_count,
        },
        "summary": summary,
        "flag_counts": flag_counts,
        "correlations_exploratory": correlations,
        "clips": results,
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # markdown
    lines: list[str] = []
    lines.append("# VideoQC P1 主评估报告")
    lines.append("")
    lines.append(f"> 生成时间：{payload['generated_at']}　|　manifest：`{args.manifest}`　|　n={len(results)}　|　耗时 {payload['elapsed_s']}s")
    lines.append(f"> 说明：{payload['pipeline_note']}。数据来自 TIGER-Lab/VideoFeedback（Apache-2.0），人工分为 1–4 维度评分。")
    if vlm_enabled:
        lines.append(
            f"> T3.2 语义：模型 `{vlm_model or '未成功加载'}`；按标签计数 {vlm_labels_count or '{}'}；"
            f"flag {vlm_flags or '{}'}（阈值 `prompt_alignment ≤ 2`，见 configs/metrics.yaml v0.5）。"
        )
    lines.append("")
    lines.append("## 1. 逐条结果")
    lines.append("")
    lines.append("| clip | model | 人工 vq/tc/align | 和 | ssim | flow_err | jitter | flicker | sharp | frozen | luma | vlm_pa | vlm_labels | flags |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in results:
        c = r["clip"]
        hs = c.get("human_scores", {})
        dims = r["report"]["dimensions"]
        vals = []
        for name, _ in KEY_METRICS:
            v = dims[name]["raw"]
            vals.append("-" if v is None else (f"{v:.4g}" if isinstance(v, float) else str(v)))
        vlm_labels = (dims.get("T3.2_vlm_rubric", {}).get("details") or {}).get("failure_labels") or []
        flags = sorted({d["flag"] for d in dims.values() if d.get("flag") and d["flag"] != "unavailable"})
        lines.append(
            f"| {c['clip_id']} | {c.get('source_model', '?')} | "
            f"{hs.get('visual_quality', '-')}/{hs.get('temporal_consistency', '-')}/{hs.get('text_to_video_alignment', '-')} | "
            f"{c.get('human_score_sum', '-')} | " + " | ".join(vals)
            + f" | {', '.join(vlm_labels) or '-'} | {', '.join(flags) or '-'} |"
        )
    lines.append("")
    lines.append("## 2. 指标分布")
    lines.append("")
    lines.append("| 指标 | n | mean | min | max |")
    lines.append("|---|---|---|---|---|")
    for dim_name, _ in KEY_METRICS:
        s = summary[dim_name]
        lines.append(f"| {dim_name} | {s['n']} | {s['mean']} | {s['min']} | {s['max']} |")
    lines.append("")
    if flag_counts:
        lines.append("**flag 计数**：" + "，".join(f"`{k}`={v}" for k, v in sorted(flag_counts.items())))
        lines.append("")
    lines.append("## 3. 探索性相关性（样本量小，仅作 sanity check）")
    lines.append("")
    lines.append("| 对比 | Spearman ρ | p |")
    lines.append("|---|---|---|")
    for k, v in correlations.items():
        if v:
            lines.append(f"| {k} | {v['rho']} | {v['p']} |")
    lines.append("")
    lines.append(
        f"> 注意：n={len(results)} 的相关系数只用于检查方向是否合理"
        "（如 flow_err 应与人工 temporal_consistency 负相关），不能直接作为最终结论。"
    )
    lines.append("")
    lines.append("## 4. 原始产物")
    lines.append("")
    lines.append(f"- 逐条 JSON：`{args.out_json}`")
    lines.append(f"- 视频：`data/raw/videofeedback/videos/`（已 gitignore，不入库）")
    lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")

    print(f"[done] {len(results)} clips -> {args.out_json} , {args.out_md}")
    for dim_name, _ in KEY_METRICS:
        s = summary[dim_name]
        print(f"  {dim_name:<24} mean={s['mean']}  min={s['min']} max={s['max']} n={s['n']}")
    if flag_counts:
        print("  flags:", flag_counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
