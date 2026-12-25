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
from collections import Counter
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
    ("T5.1_ocr_cer", "ocr_cer"),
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


def spearman_valid(pairs: list[tuple]) -> dict | None:
    vals = [(float(a), float(b)) for a, b in pairs if a is not None and b is not None]
    if len(vals) < 3:
        return None
    return spearman([a for a, _ in vals], [b for _, b in vals])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/clips.jsonl")
    ap.add_argument("--out-json", default="results/reports/p1_scores.json")
    ap.add_argument("--out-md", default="results/reports/p1_report.md")
    ap.add_argument("--config", default="configs/metrics.yaml")
    ap.add_argument(
        "--vlm-semantic",
        action="store_true",
        help="启用 T3.2 VLM 语义/rubric 检测（模型/帧数/采样数由 configs/metrics.yaml 的 vlm_judge 决定，默认 8 帧 + 1 采样 + evidence-first；prompt_alignment≤2→semantic_mismatch；需 GPU/权重）",
    )
    ap.add_argument(
        "--videoscore",
        action="store_true",
        help="启用 VideoScore-v1.1（Mantis-Idefics2 4-bit nf4 + 48 帧；meta.videoscore_mean → v0.8 decision fallback gate；需 GPU/权重）",
    )
    ap.add_argument(
        "--reanalyze-only",
        action="store_true",
        help="不重新打分，仅读取已有 out-json 重算相关性/分析并重写 md/json（用于补全报告，不耗时）",
    )
    ap.add_argument(
        "--cache-dir",
        default=None,
        help="单条结果缓存目录（配合 --resume）；默认 <out-json 所在目录>/p1_cache",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="跳过 cache-dir 中已有结果的 clip（长跑/GPU 批量必备）",
    )
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir) if args.cache_dir else (ROOT / args.out_json).parent / "p1_cache"
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir

    if args.reanalyze_only:
        prev = json.loads((ROOT / args.out_json).read_text(encoding="utf-8"))
        results = prev["clips"]
        t0 = time.time() - float(prev.get("elapsed_s", 0))
        vlm_force_enabled = bool((prev.get("vlm_semantic") or {}).get("enabled"))
        vs_force_enabled = bool((prev.get("videoscore") or {}).get("enabled"))
    else:
        manifest_path = ROOT / args.manifest
        clips = load_manifest(manifest_path)
        if not clips:
            raise SystemExit(f"manifest 为空: {manifest_path}")
        if args.resume:
            cache_dir.mkdir(parents=True, exist_ok=True)
        results: list[dict] = []
        t0 = time.time()
        for i, clip in enumerate(clips, 1):
            cache_path = cache_dir / f"{clip['clip_id']}.json"
            if args.resume and cache_path.exists():
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                results.append(cached)
                print(f"[{i}/{len(clips)}] {clip['clip_id']}  cached  vs={cached['report']['meta'].get('videoscore_mean')}")
                continue
            video = ROOT / clip["video"]
            t1 = time.time()
            report = score_video(
                video,
                prompt=clip.get("prompt"),
                config_path=args.config,
                vlm=True if args.vlm_semantic else None,
                videoscore=True if args.videoscore else None,
            )
            d = report.to_dict()
            row = {"clip": clip, "report": d}
            results.append(row)
            if args.resume:
                cache_path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
            vs = d["meta"].get("videoscore_mean")
            print(f"[{i}/{len(clips)}] {clip['clip_id']}  {time.time() - t1:.1f}s  "
                  f"frames={d['meta']['frames_used']}  vs={vs}", flush=True)
        vlm_force_enabled = args.vlm_semantic
        vs_force_enabled = args.videoscore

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
    vlm_enabled = vlm_model is not None or vlm_force_enabled

    vs_means = [
        (r["report"]["meta"].get("videoscore_mean"), r["clip"].get("human_score_sum"))
        for r in results
    ]
    vs_valid = [(v, h) for v, h in vs_means if v is not None]
    vs_model = None
    for r in results:
        info = r["report"]["meta"].get("videoscore")
        if isinstance(info, dict) and info.get("model"):
            vs_model = info["model"]
            break
    vs_enabled = bool(vs_valid) or vs_force_enabled
    vs_analysis: dict = {}
    if vs_valid:
        vs_analysis = {
            "n_scored": len(vs_valid),
            "mean": round(sum(v for v, _ in vs_valid) / len(vs_valid), 4),
            "min": round(min(v for v, _ in vs_valid), 4),
            "max": round(max(v for v, _ in vs_valid), 4),
            "spearman_vs_human_sum": spearman_valid(vs_valid),
            "decision_from_gate": dict(
                sorted(Counter(r["report"]["decision"] for r in results).items())
            ),
            "gate_events": [
                {"clip_id": r["clip"]["clip_id"], "decision": r["report"]["decision"],
                 "vs_mean": r["report"]["meta"].get("videoscore_mean"),
                 "actions": [a for a in r["report"].get("suggested_actions") or [] if "VideoScore" in a]}
                for r in results
                if any("VideoScore" in a for a in r["report"].get("suggested_actions") or [])
            ],
        }

    # exploratory sanity: human temporal_consistency vs temporal metrics; visual_quality vs sharpness
    human_tc = [float(r["clip"]["human_scores"].get("temporal_consistency", 0)) for r in results]
    human_vq = [float(r["clip"]["human_scores"].get("visual_quality", 0)) for r in results]
    human_dd = [float(r["clip"]["human_scores"].get("dynamic_degree", 0)) for r in results]
    human_align = [r["clip"]["human_scores"].get("text_to_video_alignment") for r in results]
    human_sum = [r["clip"].get("human_score_sum") for r in results]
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

    # 额外：T2.1 / T3.2 与人工分的探索性相关（缺失值跳过）
    extra_pairs = {
        "human_t2v_alignment_vs_T3.2_vlm_prompt_alignment": (
            human_align,
            [(r["report"]["dimensions"].get("T3.2_vlm_rubric") or {}).get("raw") for r in results],
        ),
        "human_t2v_alignment_vs_T2.1_frame_frame_similarity": (
            human_align,
            [(r["report"]["dimensions"].get("T2.1_frame_frame_similarity") or {}).get("raw") for r in results],
        ),
        "human_temporal_consistency_vs_T2.1_frame_frame_similarity": (
            human_tc,
            [(r["report"]["dimensions"].get("T2.1_frame_frame_similarity") or {}).get("raw") for r in results],
        ),
        "human_visual_quality_vs_T2.1_frame_frame_similarity": (
            human_vq,
            [(r["report"]["dimensions"].get("T2.1_frame_frame_similarity") or {}).get("raw") for r in results],
        ),
        "human_score_sum_vs_T2.1_frame_frame_similarity": (
            human_sum,
            [(r["report"]["dimensions"].get("T2.1_frame_frame_similarity") or {}).get("raw") for r in results],
        ),
        "human_score_sum_vs_T3.2_vlm_prompt_alignment": (
            human_sum,
            [(r["report"]["dimensions"].get("T3.2_vlm_rubric") or {}).get("raw") for r in results],
        ),
    }
    for name, (xs, ys) in extra_pairs.items():
        c = spearman_valid(list(zip(xs, ys)))
        if c:
            correlations[name] = c

    # T3.2 / T2.1 全量分析
    def _t32_raw(r: dict):
        return (r["report"]["dimensions"].get("T3.2_vlm_rubric") or {}).get("raw")

    def _t32_flag(r: dict):
        return (r["report"]["dimensions"].get("T3.2_vlm_rubric") or {}).get("flag")

    def _t21_raw(r: dict):
        return (r["report"]["dimensions"].get("T2.1_frame_frame_similarity") or {}).get("raw")

    def _t21_flag(r: dict):
        return (r["report"]["dimensions"].get("T2.1_frame_frame_similarity") or {}).get("flag")

    vlm_analysis: dict = {}
    if any(_t32_raw(r) is not None for r in results):
        scored = [r for r in results if _t32_raw(r) is not None]
        missing = [
            {
                "clip_id": r["clip"]["clip_id"],
                "reason": ((r["report"]["dimensions"].get("T3.2_vlm_rubric") or {}).get("details") or {}).get("reason"),
            }
            for r in results
            if _t32_raw(r) is None
        ]
        pa_vals = [float(_t32_raw(r)) for r in scored]
        pa_dist = Counter(pa_vals)
        # 源数据无 prompt 的样本（如 hotshot 部分 clip）：只评画面三维，raw 取三维均值
        no_prompt = [
            r["clip"]["clip_id"]
            for r in scored
            if (((r["report"]["dimensions"].get("T3.2_vlm_rubric") or {}).get("details") or {}).get("has_prompt") is False)
        ]
        sem_pos = [r for r in scored if _t32_flag(r) == "semantic_mismatch"]
        sem_anchor = {
            "human_align_le_1": [float(_t32_raw(r)) for r in scored if (r["clip"]["human_scores"].get("text_to_video_alignment") or 0) and r["clip"]["human_scores"]["text_to_video_alignment"] <= 1],
            "human_align_le_2": [float(_t32_raw(r)) for r in scored if (r["clip"]["human_scores"].get("text_to_video_alignment") or 0) and r["clip"]["human_scores"]["text_to_video_alignment"] <= 2],
            "human_align_gt_2": [float(_t32_raw(r)) for r in scored if (r["clip"]["human_scores"].get("text_to_video_alignment") or 0) and r["clip"]["human_scores"]["text_to_video_alignment"] > 2],
        }
        sem_anchor_mean = {k: {"n": len(v), "mean_pa": round(sum(v) / len(v), 2) if v else None} for k, v in sem_anchor.items()}
        buckets = {}
        for cut in (10, 14):
            lo = [r for r in scored if (r["clip"].get("human_score_sum") or 0) <= cut]
            hi = [r for r in scored if (r["clip"].get("human_score_sum") or 0) > cut]
            buckets[f"sum_le_{cut}_vs_gt_{cut}"] = {
                "low_n": len(lo),
                "low_rate": round(sum(1 for r in lo if _t32_flag(r) == "semantic_mismatch") / len(lo), 3) if lo else None,
                "high_n": len(hi),
                "high_rate": round(sum(1 for r in hi if _t32_flag(r) == "semantic_mismatch") / len(hi), 3) if hi else None,
            }
        t21_scored = [r for r in results if _t21_raw(r) is not None]
        t21_pos = [r for r in t21_scored if _t21_flag(r) == "subject_drift"]
        t21_buckets = {}
        for cut in (10, 14):
            lo = [r for r in t21_scored if (r["clip"].get("human_score_sum") or 0) <= cut]
            hi = [r for r in t21_scored if (r["clip"].get("human_score_sum") or 0) > cut]
            t21_buckets[f"sum_le_{cut}_vs_gt_{cut}"] = {
                "low_n": len(lo),
                "low_rate": round(sum(1 for r in lo if _t21_flag(r) == "subject_drift") / len(lo), 3) if lo else None,
                "high_n": len(hi),
                "high_rate": round(sum(1 for r in hi if _t21_flag(r) == "subject_drift") / len(hi), 3) if hi else None,
            }
        vlm_analysis = {
            "n_scored": len(scored),
            "n_missing": len(missing),
            "missing": missing,
            "n_no_prompt": len(no_prompt),
            "no_prompt_clips": no_prompt,
            "pa_dist": {str(k): v for k, v in sorted(pa_dist.items())},
            "semantic_mismatch_count": len(sem_pos),
            "semantic_mismatch_rate": round(len(sem_pos) / len(scored), 3),
            "anchor_mean_pa": sem_anchor_mean,
            "flag_rate_by_human_sum": buckets,
            "disagreements": {
                "semantic_flag_and_human_align_ge_3": sum(
                    1 for r in sem_pos if (r["clip"]["human_scores"].get("text_to_video_alignment") or 0) >= 3
                ),
                "non_semantic_and_human_align_le_2": sum(
                    1
                    for r in scored
                    if _t32_flag(r) != "semantic_mismatch"
                    and (r["clip"]["human_scores"].get("text_to_video_alignment") or 3) <= 2
                ),
            },
            "label_counts": vlm_labels_count,
            "T2.1": {
                "n_scored": len(t21_scored),
                "flagged_subject_drift": len(t21_pos),
                "flag_rate": round(len(t21_pos) / len(t21_scored), 3) if t21_scored else None,
                "flag_rate_by_human_sum": t21_buckets,
            },
            "note": "n=60 且全量无人工单条标签（只有 1–4 维度分），flag 阳性率只说明触发频率，不等于准确率；T3.2 在 dev10 的 P/R/F1=1.0 属 n=10 过拟合，全量下与人工对齐分仅弱相关。",
        }

    # T5.1 OCR CER 分析（仅 prompt 能抽出期望文字的样本适用）
    ocr_analysis: dict = {}
    ocr_rows = []
    for r in results:
        t51 = r["report"]["dimensions"].get("T5.1_ocr_cer") or {}
        d = t51.get("details") or {}
        if d.get("expected_text"):
            ocr_rows.append(
                {
                    "clip_id": r["clip"]["clip_id"],
                    "expected_text": d["expected_text"],
                    "cer": t51.get("raw"),
                    "wer": d.get("wer"),
                    "text_missing": d.get("text_missing"),
                    "flag": t51.get("flag"),
                    "detected_frames": len(d.get("detected_frames") or []),
                    "pred_text": (d.get("pred_text") or "")[:120],
                }
            )
    if ocr_rows:
        ocr_analysis = {
            "n_applicable": len(ocr_rows),
            "n_text_missing": sum(1 for x in ocr_rows if x["text_missing"]),
            "n_text_error": sum(1 for x in ocr_rows if x["flag"] == "text_error"),
            "mean_cer": round(sum(x["cer"] for x in ocr_rows if x["cer"] is not None) / len(ocr_rows), 4),
            "rows": ocr_rows,
            "note": "T5.1 只在 prompt 能抽出期望文字时适用（引号文案 / letters: xxx）；本数据集仅少数样本，"
            "cer=1.0 且 text_missing=true 表示画面中未检出任何文字（模型未渲染出要求的文字）。",
        }

    out_json = ROOT / args.out_json
    out_md = ROOT / args.out_md
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    if vlm_enabled:
        # 帧数/采样数从实际结果回填（取众数），而不是写死「12 帧 + 3 采样」的旧默认值
        def _mode(key: str) -> str:
            cnt: Counter = Counter()
            for r in results:
                det = (r["report"]["dimensions"].get("T3.2_vlm_rubric") or {}).get("details") or {}
                if det.get(key):
                    cnt[int(det[key])] += 1
            return str(cnt.most_common(1)[0][0]) if cnt else "?"

        _nf = _mode("frames_used")
        _ns = _mode("n_samples")
        _model = (vlm_model or "").rstrip("/").split("/")[-1] or "VLM"
        pipeline_note = (
            f"P1 主评估：T1/T4/T6 像素域指标 + T3.2 {_model} 语义/rubric 检测"
            f"（{_nf} 帧 + {_ns} 采样 + evidence-first；prompt_alignment≤2 → semantic_mismatch）；"
            "T5.1 OCR CER 仅在 prompt 含期望文字时适用；T2/T3.1 视依赖可用"
        )
    else:
        pipeline_note = (
            "P1 主评估：T1/T4/T6 像素域指标；T2/T3.1 需 CLIP 权重；"
            "T3.2 语义检测未启用（加 --vlm-semantic 或配置 vlm_judge.enabled=true）；"
            "T5.1 OCR CER 仅在 prompt 含期望文字时适用"
        )
    if vs_enabled:
        pipeline_note += "；+ VideoScore-v1.1 fallback gate（meta.videoscore_mean，阈值 1.967/2.474）"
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
        "videoscore": {
            "enabled": vs_enabled,
            "model": vs_model,
            **vs_analysis,
        },
        "summary": summary,
        "flag_counts": flag_counts,
        "correlations_exploratory": correlations,
        "vlm_analysis": vlm_analysis,
        "ocr_analysis": ocr_analysis,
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
    if vs_enabled and vs_analysis:
        lines.append(
            f"> VideoScore：模型 `{vs_model or '未成功加载'}`；n={vs_analysis['n_scored']} "
            f"mean={vs_analysis['mean']} min={vs_analysis['min']} max={vs_analysis['max']}；"
            f"vs human_sum ρ={vs_analysis['spearman_vs_human_sum']['rho'] if vs_analysis['spearman_vs_human_sum'] else None}；"
            f"decision {vs_analysis['decision_from_gate']}；gate 触发 {len(vs_analysis['gate_events'])} 条。"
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
    if vlm_analysis:
        a = vlm_analysis
        lines.append("## 4. 全量 T3.2 语义检测与 T2.1 主体漂移 flag 分析")
        lines.append("")
        lines.append(
            f"- **T3.2 覆盖**：{a['n_scored']}/{len(results)} 条完成打分"
            f"（缺 {a['n_missing']} 条：{[m['clip_id'] for m in a['missing']]} "
            f"{(a['missing'][0].get('reason') if a['missing'] else '')}）；`prompt_alignment` 分布 {a['pa_dist']}。"
        )
        if a.get("n_no_prompt"):
            lines.append(
                f"- **T3.2 无 prompt 样本**：{a['n_no_prompt']} 条（{a['no_prompt_clips']}）源数据无 prompt，"
                "改为只评 `subject_consistency` / `temporal_quality` / `artifact_level` 三维并取均值，"
                "不评 `prompt_alignment`、不标 `semantic_mismatch`；"
                "口径缺陷：静止视频（帧间完全无变化）在无 prompt 时会被判 `temporal_quality=5`，属已知偏差。"
            )
        lines.append(
            f"- **T3.2 semantic_mismatch flag**：**{a['semantic_mismatch_count']}/{a['n_scored']}**"
            f"（{a['semantic_mismatch_rate'] * 100:.1f}%）；VLM 全部标签计数 {a['label_counts']}。"
        )
        am = a["anchor_mean_pa"]
        lines.append(
            f"- **按人工 text_to_video_alignment 分桶的均值 pa**："
            f"≤1 分 n={am['human_align_le_1']['n']} mean={am['human_align_le_1']['mean_pa']}；"
            f"≤2 分 n={am['human_align_le_2']['n']} mean={am['human_align_le_2']['mean_pa']}；"
            f">2 分 n={am['human_align_gt_2']['n']} mean={am['human_align_gt_2']['mean_pa']}；"
            f"Spearman ρ={correlations.get('human_t2v_alignment_vs_T3.2_vlm_prompt_alignment', {}).get('rho') if correlations.get('human_t2v_alignment_vs_T3.2_vlm_prompt_alignment') else None}。"
        )
        b = a["flag_rate_by_human_sum"]
        lines.append(
            "- **按人工总分分桶的 flag 阳性率**："
            + "；".join(
                f"总分≤{k.split('_')[2]} n={v['low_n']} {v['low_rate'] * 100:.0f}% / "
                f"> {k.split('_')[2]} n={v['high_n']} {v['high_rate'] * 100:.0f}%"
                for k, v in b.items()
            )
            + "。"
        )
        d = a["disagreements"]
        lines.append(
            f"- **分歧**：VLM 判 semantic_mismatch 但人工 align≥3 的有 **{d['semantic_flag_and_human_align_ge_3']}** 条；"
            f"VLM 未判 semantic_mismatch 但人工 align≤2 的有 **{d['non_semantic_and_human_align_le_2']}** 条。"
            "说明全量分布下 T3.2 语义检测与人工对齐分只有弱相关，**不能直接当硬门禁**；dev10 的 P/R/F1=1.0 是小样本过拟合。"
        )
        t21 = a["T2.1"]
        lines.append(
            f"- **T2.1 subject_drift flag**：**{t21['flagged_subject_drift']}/{t21['n_scored']}**"
            f"（{t21['flag_rate'] * 100:.1f}%）；按人工总分≤10 / >10 阳性率 "
            f"{t21['flag_rate_by_human_sum']['sum_le_10_vs_gt_10']['low_rate'] * 100:.0f}% / "
            f"{t21['flag_rate_by_human_sum']['sum_le_10_vs_gt_10']['high_rate'] * 100:.0f}%；"
            f"与人工 temporal_consistency ρ={correlations.get('human_temporal_consistency_vs_T2.1_frame_frame_similarity', {}).get('rho') if correlations.get('human_temporal_consistency_vs_T2.1_frame_frame_similarity') else None}、"
            f"与人工 alignment ρ={correlations.get('human_t2v_alignment_vs_T2.1_frame_frame_similarity', {}).get('rho') if correlations.get('human_t2v_alignment_vs_T2.1_frame_frame_similarity') else None}；"
            "阈值 0.976 来自 dev10（n=10），全量 60 条阳性率偏高，需扩标后重新校准（不建议未校准前当硬门禁）。"
        )
        lines.append(f"- **结论**：{a['note']}")
        lines.append("")
    if ocr_analysis:
        o = ocr_analysis
        lines.append("## 4.5 T5.1 文字渲染 OCR CER")
        lines.append("")
        lines.append(
            f"- 适用样本 **{o['n_applicable']}** 条（prompt 能抽出期望文字）；"
            f"其中 `text_missing`（画面未检出任何文字）**{o['n_text_missing']}** 条、"
            f"`text_error`（CER>0.05）**{o['n_text_error']}** 条；平均 CER **{o['mean_cer']}**。"
        )
        lines.append("")
        lines.append("| clip_id | 期望文字（截断） | CER | WER | 检出帧 | text_missing | flag |")
        lines.append("|---|---|---:|---:|---:|---|---|")
        for x in o["rows"]:
            exp = x["expected_text"].replace("|", "\\|")[:48]
            cer = "-" if x["cer"] is None else f"{x['cer']:.4f}"
            wer = "-" if x["wer"] is None else f"{x['wer']:.4f}"
            lines.append(
                f"| `{x['clip_id']}` | {exp} | {cer} | {wer} | {x['detected_frames']} | "
                f"{'是' if x['text_missing'] else '否'} | {x['flag'] or '-'} |"
            )
        lines.append("")
        lines.append(f"- 说明：{o['note']}")
        lines.append("")
    if vs_analysis:
        lines.append("## VideoScore fallback gate")
        lines.append("")
        lines.append(
            f"- 覆盖 {vs_analysis['n_scored']}/{len(results)} 条；mean={vs_analysis['mean']}"
            f"（{vs_analysis['min']}–{vs_analysis['max']}）；与人工总分 ρ="
            f"{vs_analysis['spearman_vs_human_sum']['rho'] if vs_analysis['spearman_vs_human_sum'] else None}。"
        )
        lines.append(f"- gate 后 decision：{vs_analysis['decision_from_gate']}。")
        if vs_analysis["gate_events"]:
            lines.append("- 触发改写：")
            for ev in vs_analysis["gate_events"]:
                lines.append(
                    f"  - `{ev['clip_id']}` VS={ev['vs_mean']} → {ev['decision']}（{'; '.join(ev['actions'])}）"
                )
        lines.append("")
    lines.append("## 5. 原始产物" if vlm_analysis else "## 4. 原始产物")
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
