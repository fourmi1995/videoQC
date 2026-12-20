#!/usr/bin/env python3
"""在 P0 已人工初判的 10 条 clips 上验证 T3.2（Qwen2.5-VL rubric），只跑 dev10。

用法（GPU 机器）：
  VIDEOQC_VLM_MODEL=/model/ModelScope/Qwen/Qwen2.5-VL-3B-Instruct \
      python scripts/run_vlm_dev.py --resume
输出：results/reports/p1_vlm_dev10.{json,md}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from videoqc.io import load_frames  # noqa: E402
from videoqc.judge.vlm_judge import score_frames  # noqa: E402

DIMS = ["prompt_alignment", "subject_consistency", "temporal_quality", "artifact_level"]
LABELS = ["flicker", "subject_drift", "semantic_mismatch", "low_quality", "frozen"]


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


def group_of(row: dict) -> str:
    labels = row.get("failure_labels") or []
    if row.get("verdict") == "usable":
        return "usable"
    if "subject_drift" in labels:
        return "subject_drift"
    if "semantic_mismatch" in labels:
        return "semantic_mismatch"
    if labels:
        return "/".join(labels)
    return "other"


def _stats(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "mean": None, "min": None, "max": None}
    return {
        "n": len(vals),
        "mean": round(sum(vals) / len(vals), 3),
        "min": round(min(vals), 3),
        "max": round(max(vals), 3),
    }


def auc_lower(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    wins = 0.0
    for a in pos:
        for b in neg:
            wins += 1.0 if a < b else (0.5 if a == b else 0.0)
    return round(wins / (len(pos) * len(neg)), 3)


def build_markdown(payload: dict, out_md_arg: str, out_json_arg: str) -> str:
    clips = payload["clips"]
    L: list[str] = []
    L.append("# VideoQC P1 T3.2 VLM rubric dev10 验证报告")
    L.append("")
    L.append(
        f"> 生成时间：{payload['generated_at']}　|　样本：`{payload['human']}`（n={payload['n_clips']}，仅已人工初判 10 条）　|　"
        f"耗时 {payload['elapsed_s']}s"
    )
    opts = payload.get("run_options") or {}
    L.append(
        f"> 模型：`{payload['models']['vlm']}`（4-bit nf4，GPU）　|　每条 {opts.get('frames', 8)} 帧（max_side 480）　|　"
        f"n_samples={opts.get('n_samples', 1)}（分数取中位数）　|　evidence_first={opts.get('evidence_first', False)}　|　"
        f"配置 `{payload['config']}` v{payload['config_version']}"
    )
    L.append(
        "> T3.2 raw = `prompt_alignment`（1–5），normalized = (raw-1)/4；`flag_below` 暂设 null（Qwen2.5-VL-3B dev10 上 ≤2 为 0 TP/3 FP）；"
        "failure_labels 由各维度分数按阈值推导（prompt_alignment≤2→semantic_mismatch，subject_consistency≤2→subject_drift，"
        "temporal_quality≤2→flicker，artifact_level≥4→low_quality）；模型自报原始标签保留在 JSON 的 `model_failure_labels`。"
    )
    L.append("")
    L.append("## 1. 逐条结果")
    L.append("")
    L.append("| # | clip_id | verdict | 人工 labels | pa | sc | tq | al | mean | VLM failure_labels | rationale |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for i, r in enumerate(clips, 1):
        sc = r["vlm"]["scores"]
        L.append(
            f"| {i} | `{r['clip_id']}` | {r['verdict']} | {', '.join(r['failure_labels']) or '-'} | "
            f"{sc.get('prompt_alignment', '-')} | {sc.get('subject_consistency', '-')} | "
            f"{sc.get('temporal_quality', '-')} | {sc.get('artifact_level', '-')} | "
            f"{r['vlm'].get('mean_score', '-')} | {', '.join(r['vlm']['failure_labels']) or '-'} | "
            f"{r['vlm'].get('rationale', '')[:60]} |"
        )
    L.append("")
    L.append("`pa`=prompt_alignment，`sc`=subject_consistency，`tq`=temporal_quality，`al`=artifact_level（1=无伪影，5=严重伪影；反向维度，分析时反向看）。")
    L.append("")
    L.append("## 2. 分组统计")
    L.append("")
    L.append("| 分组 | n | clips | prompt_alignment | subject_consistency | temporal_quality | mean_score |")
    L.append("|---|---|---|---|---|---|---|")
    for g, item in payload["summary_by_group"].items():
        def fmt(key: str) -> str:
            s = item[key]
            return "-" if not s["n"] else f"{s['mean']} / {s['min']}–{s['max']}"

        L.append(
            f"| {g} | {item['n']} | {', '.join(item['clips'])} | {fmt('prompt_alignment')} | "
            f"{fmt('subject_consistency')} | {fmt('temporal_quality')} | {fmt('mean_score')} |"
        )
    L.append("")
    L.append("## 3. 区分度与标签对照")
    L.append("")
    chk = payload["checks"]
    L.append(
        f"- **subject_consistency（越低越像 subject_drift）**：drift 均值 {chk['sc_drift_mean']} vs usable 均值 {chk['sc_usable_mean']}，"
        f"AUC(lower) = **{chk['sc_auc_lower']}**，drift 值 `{chk['sc_drift_values']}`，usable 值 `{chk['sc_usable_values']}`"
    )
    L.append(
        f"- **prompt_alignment**：semantic_mismatch `{chk['semantic_clips']}` = `{chk['semantic_pa']}`，"
        f"VLM labels = `{chk['semantic_labels']}`；usable 均值 {chk['pa_usable_mean']}"
    )
    L.append(
        f"- **temporal_quality**：flicker `{chk['flicker_clips']}` = `{chk['flicker_tq']}`，"
        f"VLM labels = `{chk['flicker_labels']}`；其余均值 {chk['tq_nonflicker_mean']}"
    )
    L.append("")
    if "align_pa_auc_lower" in chk:
        L.append(
            f"- **与数据集原始 `text_to_video_alignment` 分（1–4）对照**：≤2 分的 clips "
            f"`{chk['align_low_clips']}` 的 prompt_alignment = `{chk['align_low_human_pa']}`；"
            f"≥3 分的 clips `{chk['align_high_clips']}` = `{chk['align_high_human_pa']}`；"
            f"AUC(lower) = **{chk['align_pa_auc_lower']}**。"
            "（注：这是 VideoFeedback 的 5 维人工分之一，与下面 P0 单标签 failure_labels 不是同一口径；"
            "单标签只记录主导问题，VLM 可能同时检出真实的次要问题）"
        )
    L.append("")
    L.append("**标签级对照（预测 = VLM failure_labels，人工 = P0 单标签）**")
    L.append("")
    L.append("| 标签 | VLM 预测阳 | 人工阳 | TP | FP | FN | VLM 预测为阳的 clips |")
    L.append("|---|---|---|---|---|---|---|")
    for lab in LABELS:
        c = chk["label_table"][lab]
        L.append(
            f"| {lab} | {c['pred_pos']} | {c['human_pos']} | {c['tp']} | {c['fp']} | {c['fn']} | {', '.join(c['pred_clips']) or '-'} |"
        )
    L.append("")
    L.append("## 4. 口径与局限")
    L.append("")
    L.append(
        f"- n=10 仅作方向/工程验证；n_samples={opts.get('n_samples', 1)}（分数取中位数），"
        f"evidence_first={opts.get('evidence_first', False)}；"
        f"parse 失败样本数 {chk.get('parse_bad_samples', 0)}；无人工一致性/微调，结论需扩标复核。"
    )
    L.append("- artifact_level 为反向维度（1=干净，5=严重伪影），聚合时需反向；prompt_alignment 作 T3.2 raw 是当前临时约定。")
    L.append(f"- 与 T2.1/T3.1 同一 evaluator 口径：{opts.get('frames', 8)} 帧均匀抽帧、max_side 480。")
    L.append("")
    L.append("## 5. 原始产物")
    L.append("")
    L.append(f"- 逐条 JSON：`{out_json_arg}`")
    L.append(f"- 代码：`videoqc/judge/vlm_judge.py`、`scripts/run_vlm_dev.py`")
    L.append("")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", default="data/processed/p0_human_init.jsonl")
    ap.add_argument("--manifest", default="data/processed/clips.jsonl")
    ap.add_argument("--config", default="configs/metrics.yaml")
    ap.add_argument("--out-json", default="results/reports/p1_vlm_dev10.json")
    ap.add_argument("--out-md", default="results/reports/p1_vlm_dev10.md")
    ap.add_argument("--model", default=None, help="模型名/本地目录（默认走 env VIDEOQC_VLM_MODEL）")
    ap.add_argument("--n-samples", type=int, default=1, help="每条采样次数（>1 时温度 0.7，分数取中位数）")
    ap.add_argument("--frames", type=int, default=8, help="每条抽帧数（8–16）")
    ap.add_argument("--max-new-tokens", type=int, default=0, help="0=自动（evidence 模式 420，否则 256）")
    ap.add_argument("--evidence-first", action="store_true", help="先输出 evidence 证据再打分")
    ap.add_argument("--resume", action="store_true", help="读取已有 out-json 跳过已完成 clip")
    args = ap.parse_args()
    if args.max_new_tokens <= 0:
        args.max_new_tokens = 420 if args.evidence_first else 256
    run_options = {
        "model": args.model or os.environ.get("VIDEOQC_VLM_MODEL"),
        "n_samples": args.n_samples,
        "frames": args.frames,
        "evidence_first": bool(args.evidence_first),
        "max_new_tokens": args.max_new_tokens,
    }

    from videoqc.pipeline import load_config

    cfg = load_config(args.config)
    human_rows = [r for r in load_jsonl(ROOT / args.human) if r.get("verdict")]
    manifest = {r["clip_id"]: r for r in load_jsonl(ROOT / args.manifest)}
    out_json = ROOT / args.out_json
    out_md = ROOT / args.out_md
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    done: dict[str, dict] = {}
    if args.resume and out_json.exists():
        old = json.loads(out_json.read_text(encoding="utf-8"))
        for rec in old.get("clips", []):
            done[rec["clip_id"]] = rec
        print(f"[resume] loaded {len(done)} completed clips")

    results: list[dict] = []
    t0 = time.time()
    for i, row in enumerate(human_rows, 1):
        clip_id = row["clip_id"]
        clip = manifest.get(clip_id, {})
        prompt = clip.get("prompt") or row.get("prompt")
        video = ROOT / row["video"]
        if clip_id in done:
            rec = done[clip_id]
            results.append(rec)
            print(f"[{i}/{len(human_rows)}] {clip_id} cached")
            continue
        t1 = time.time()
        frames = load_frames(video, num_frames=args.frames, max_side=480)
        vres = score_frames(
            frames,
            prompt,
            model=args.model,
            n_samples=args.n_samples,
            max_frames=args.frames,
            max_new_tokens=args.max_new_tokens,
            evidence_first=args.evidence_first,
        )
        rec = {
            "clip_id": clip_id,
            "video": row["video"],
            "prompt": prompt,
            "verdict": row.get("verdict"),
            "failure_labels": row.get("failure_labels") or [],
            "human_scores": row.get("human_scores") or {},
            "group": group_of(row),
            "note": row.get("note") or "",
            "source_model": clip.get("source_model") or row.get("source_model"),
            "vlm": vres,
            "elapsed_s": round(time.time() - t1, 2),
        }
        results.append(rec)
        print(
            f"[{i}/{len(human_rows)}] {clip_id}  {rec['elapsed_s']:.1f}s  group={rec['group']}  "
            f"pa={vres['scores'].get('prompt_alignment')} sc={vres['scores'].get('subject_consistency')} "
            f"tq={vres['scores'].get('temporal_quality')} labels={vres['failure_labels']}",
            flush=True,
        )
        # 逐条落盘，SSH 断开后可 --resume
        partial = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "human": args.human,
            "config": args.config,
            "config_version": cfg.get("version"),
            "n_clips": len(results),
            "run_options": run_options,
            "models": {"vlm": vres.get("model")},
            "clips": results,
        }
        out_json.write_text(json.dumps(partial, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 汇总 ----
    groups = sorted({r["group"] for r in results})
    by_group: dict[str, dict] = {}
    for g in groups:
        rows = [r for r in results if r["group"] == g]
        item: dict = {"n": len(rows), "clips": [r["clip_id"] for r in rows]}
        for dim in DIMS + ["mean_score"]:
            vals = [
                (r["vlm"]["mean_score"] if dim == "mean_score" else r["vlm"]["scores"].get(dim))
                for r in rows
            ]
            item[dim] = _stats([float(v) for v in vals if v is not None])
        by_group[g] = item

    def group_vals(group: str, key: str) -> list[float]:
        out = []
        for r in results:
            if r["group"] != group:
                continue
            v = r["vlm"]["mean_score"] if key == "mean_score" else r["vlm"]["scores"].get(key)
            if v is not None:
                out.append(float(v))
        return out

    sc_drift = group_vals("subject_drift", "subject_consistency")
    sc_usable = group_vals("usable", "subject_consistency")
    pa_usable = group_vals("usable", "prompt_alignment")
    sem_rows = [r for r in results if r["group"] == "semantic_mismatch"]
    flick_rows = [r for r in results if r["group"] == "flicker"]
    tq_nonflicker = [
        float(r["vlm"]["scores"]["temporal_quality"])
        for r in results
        if r["group"] != "flicker" and "temporal_quality" in r["vlm"]["scores"]
    ]
    label_table: dict[str, dict] = {}
    for lab in LABELS:
        pred_clips = [r["clip_id"] for r in results if lab in r["vlm"]["failure_labels"]]
        human_clips = [r["clip_id"] for r in results if lab in r["failure_labels"]]
        tp = len(set(pred_clips) & set(human_clips))
        label_table[lab] = {
            "pred_pos": len(pred_clips),
            "human_pos": len(human_clips),
            "tp": tp,
            "fp": len(pred_clips) - tp,
            "fn": len(human_clips) - tp,
            "pred_clips": pred_clips,
        }
    align_pairs = []
    for r in results:
        a = (r.get("human_scores") or {}).get("text_to_video_alignment")
        pa = r["vlm"]["scores"].get("prompt_alignment")
        if a is not None and pa is not None:
            align_pairs.append((float(a), float(pa), r["clip_id"]))
    low_pa = [pa for a, pa, _ in align_pairs if a <= 2]
    high_pa = [pa for a, pa, _ in align_pairs if a >= 3]
    checks = {
        "align_low_clips": [cid for a, _, cid in align_pairs if a <= 2],
        "align_high_clips": [cid for a, _, cid in align_pairs if a >= 3],
        "align_low_human_pa": low_pa,
        "align_high_human_pa": high_pa,
        "align_pa_auc_lower": auc_lower(low_pa, high_pa),
        "parse_ok_clips": sum(1 for r in results if r["vlm"].get("parse_ok")),
        "parse_bad_samples": sum(
            1 for r in results for s in r["vlm"].get("samples", []) if not s.get("parse_ok")
        ),
        "sc_drift_values": sorted(sc_drift),
        "sc_usable_values": sorted(sc_usable),
        "sc_drift_mean": round(sum(sc_drift) / len(sc_drift), 3) if sc_drift else None,
        "sc_usable_mean": round(sum(sc_usable) / len(sc_usable), 3) if sc_usable else None,
        "sc_auc_lower": auc_lower(sc_drift, sc_usable),
        "semantic_clips": [r["clip_id"] for r in sem_rows],
        "semantic_pa": [r["vlm"]["scores"].get("prompt_alignment") for r in sem_rows],
        "semantic_labels": [r["vlm"]["failure_labels"] for r in sem_rows],
        "pa_usable_mean": round(sum(pa_usable) / len(pa_usable), 3) if pa_usable else None,
        "flicker_clips": [r["clip_id"] for r in flick_rows],
        "flicker_tq": [r["vlm"]["scores"].get("temporal_quality") for r in flick_rows],
        "flicker_labels": [r["vlm"]["failure_labels"] for r in flick_rows],
        "tq_nonflicker_mean": round(sum(tq_nonflicker) / len(tq_nonflicker), 3) if tq_nonflicker else None,
        "evidence_count": sum(1 for r in results if r["vlm"].get("evidence")),
        "label_table": label_table,
    }
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_clips": len(results),
        "elapsed_s": round(time.time() - t0, 2),
        "human": args.human,
        "config": args.config,
        "config_version": cfg.get("version"),
        "run_options": run_options,
        "models": {"vlm": results[0]["vlm"].get("model") if results else None},
        "note": "dev10：仅 P0 人工初判 10 条；n 小，仅用于方向/标签对照 sanity check",
        "summary_by_group": by_group,
        "checks": checks,
        "clips": results,
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(build_markdown(payload, args.out_md, args.out_json), encoding="utf-8")
    print(f"[done] {len(results)} clips -> {args.out_json} , {args.out_md}")
    print("checks:", json.dumps(checks, ensure_ascii=False)[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
