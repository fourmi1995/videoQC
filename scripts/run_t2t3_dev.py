#!/usr/bin/env python3
"""在 P0 已人工初判的 10 条 clips 上验证 T2.1（帧间 CLIP 相似度）与 T3.1（CLIP-I）。

只跑 dev10（不跑全 60），输出 results/reports/p1_t2t3_dev10.{json,md}。
用法：
  python scripts/run_t2t3_dev.py
  python scripts/run_t2t3_dev.py --config configs/metrics.yaml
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

from videoqc.pipeline import load_config, score_video  # noqa: E402

T21 = "T2.1_frame_frame_similarity"
T31 = "T3.1_clip_i"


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


def _stats(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    s = sorted(vals)
    n = len(s)
    med = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0
    return {
        "n": n,
        "mean": round(sum(s) / n, 4),
        "median": round(med, 4),
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
    }


def auc_lower(pos: list[float], neg: list[float]) -> float | None:
    """P(pos < neg)（含 0.5 平局）；用于「越低越像目标失败」的指标。"""
    if not pos or not neg:
        return None
    wins = 0.0
    for a in pos:
        for b in neg:
            wins += 1.0 if a < b else (0.5 if a == b else 0.0)
    return round(wins / (len(pos) * len(neg)), 3)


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", default="data/processed/p0_human_init.jsonl")
    ap.add_argument("--manifest", default="data/processed/clips.jsonl")
    ap.add_argument("--config", default="configs/metrics.yaml")
    ap.add_argument("--out-json", default="results/reports/p1_t2t3_dev10.json")
    ap.add_argument("--out-md", default="results/reports/p1_t2t3_dev10.md")
    args = ap.parse_args()

    human_rows = [r for r in load_jsonl(ROOT / args.human) if r.get("verdict")]
    manifest = {r["clip_id"]: r for r in load_jsonl(ROOT / args.manifest)}
    cfg = load_config(args.config)
    if not human_rows:
        raise SystemExit(f"没有已人工初判的样本: {args.human}")

    results: list[dict] = []
    t0 = time.time()
    for i, row in enumerate(human_rows, 1):
        clip_id = row["clip_id"]
        clip = manifest.get(clip_id, {})
        prompt = clip.get("prompt") or row.get("prompt")
        video = ROOT / row["video"]
        t1 = time.time()
        report = score_video(video, prompt=prompt, config_path=args.config)
        d = report.to_dict()
        dims = d["dimensions"]
        rec = {
            "clip_id": clip_id,
            "video": row["video"],
            "prompt": prompt,
            "verdict": row.get("verdict"),
            "failure_labels": row.get("failure_labels") or [],
            "group": group_of(row),
            "note": row.get("note") or "",
            "source_model": clip.get("source_model") or row.get("source_model"),
            "human_scores": clip.get("human_scores") or row.get("human_scores") or {},
            T21: dims.get(T21),
            T31: dims.get(T31),
            "flags": sorted(
                {
                    v["flag"]
                    for v in dims.values()
                    if v.get("flag") and v["flag"] not in ("unavailable", "not_applicable")
                }
            ),
            "elapsed_s": round(time.time() - t1, 2),
        }
        results.append(rec)
        t21_raw = (rec[T21] or {}).get("raw")
        t31_raw = (rec[T31] or {}).get("raw")
        print(
            f"[{i}/{len(human_rows)}] {clip_id}  {rec['elapsed_s']:.1f}s  "
            f"group={rec['group']}  T2.1={t21_raw}  T3.1={t31_raw}"
        )

    # ---- 汇总 ----
    groups = sorted({r["group"] for r in results})
    by_group: dict[str, dict] = {}
    for g in groups:
        rows = [r for r in results if r["group"] == g]
        by_group[g] = {
            "n": len(rows),
            "clips": [r["clip_id"] for r in rows],
            "T2.1_adj_mean": _stats([r[T21]["raw"] for r in rows if (r[T21] or {}).get("raw") is not None]),
            "T3.1_mean": _stats([r[T31]["raw"] for r in rows if (r[T31] or {}).get("raw") is not None]),
        }

    usable_t21 = [r[T21]["raw"] for r in results if r["group"] == "usable" and r[T21]["raw"] is not None]
    drift_t21 = [r[T21]["raw"] for r in results if r["group"] == "subject_drift" and r[T21]["raw"] is not None]
    usable_t31 = [r[T31]["raw"] for r in results if r["group"] == "usable" and r[T31]["raw"] is not None]
    sem_rows = [r for r in results if r["group"] == "semantic_mismatch"]
    sem_t31 = [r[T31]["raw"] for r in sem_rows if r[T31]["raw"] is not None]

    t31_sorted = sorted(
        [r for r in results if r[T31]["raw"] is not None], key=lambda r: r[T31]["raw"]
    )
    t31_rank = {r["clip_id"]: idx + 1 for idx, r in enumerate(t31_sorted)}

    checks = {
        "T2.1_subject_drift_vs_usable": {
            "auc_lower": auc_lower(drift_t21, usable_t21),
            "drift_values": sorted(drift_t21),
            "usable_values": sorted(usable_t21),
            "full_separation": bool(drift_t21 and usable_t21 and max(drift_t21) < min(usable_t21)),
            "drift_mean": round(sum(drift_t21) / len(drift_t21), 4) if drift_t21 else None,
            "usable_mean": round(sum(usable_t21) / len(usable_t21), 4) if usable_t21 else None,
        },
        "T3.1_semantic_mismatch_clip": {
            "clip_ids": [r["clip_id"] for r in sem_rows],
            "values": sem_t31,
            "ranks_ascending": [t31_rank.get(r["clip_id"]) for r in sem_rows],
            "n_total": len(t31_sorted),
            "usable_mean": round(sum(usable_t31) / len(usable_t31), 4) if usable_t31 else None,
        },
        "T3.1_ranks_ascending": [r["clip_id"] for r in t31_sorted],
        "T2.1_ranks_ascending": [
            r["clip_id"]
            for r in sorted([x for x in results if x[T21]["raw"] is not None], key=lambda x: x[T21]["raw"])
        ],
    }

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_clips": len(results),
        "elapsed_s": round(time.time() - t0, 2),
        "config": args.config,
        "config_version": cfg.get("version"),
        "models": {"clip": (results[0][T21] or {}).get("details", {}).get("model") if results else None},
        "frame_sampling": cfg.get("frame_sampling"),
        "note": "dev10：仅 P0 人工初判的 10 条；n 小，只用于方向/排序 sanity check，不用于定最终阈值",
        "summary_by_group": by_group,
        "checks": checks,
        "clips": results,
    }
    out_json = ROOT / args.out_json
    out_md = ROOT / args.out_md
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- Markdown ----
    L: list[str] = []
    L.append("# VideoQC P1 T2.1 / T3.1 dev10 验证报告")
    L.append("")
    L.append(
        f"> 生成时间：{payload['generated_at']}　|　样本：`{args.human}`（n={len(results)}，仅已人工初判的 10 条）　|　"
        f"耗时 {payload['elapsed_s']}s"
    )
    L.append(
        f"> 模型：CLIP `{payload['models']['clip']}`　|　抽帧：K={cfg.get('frame_sampling', {}).get('num_frames')}，"
        f"max_side={cfg.get('frame_sampling', {}).get('max_side')}　|　配置 `{args.config}` v{cfg.get('version')}"
    )
    L.append(
        "> 指标：T2.1 `frame_frame_similarity` 主值 = 相邻帧 CLIP 余弦均值 `adj_mean`（越低越可能 subject_drift）；"
        "T3.1 `clip_i` = 抽帧与 prompt 的 CLIP 余弦均值（越低越可能 semantic_mismatch）。"
    )
    L.append("")
    L.append("## 1. 逐条结果")
    L.append("")
    L.append("| # | clip_id | verdict | 人工 failure_labels | T2.1 adj_mean | adj_min | adj_std | all_min | T3.1 mean | min | first | flags | note |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for i, r in enumerate(results, 1):
        t21 = r[T21] or {}
        t31 = r[T31] or {}
        d21 = t21.get("details") or {}
        d31 = t31.get("details") or {}

        def f(x):
            return "-" if x is None else f"{x:.4f}"

        L.append(
            f"| {i} | `{r['clip_id']}` | {r['verdict']} | {', '.join(r['failure_labels']) or '-'} | "
            f"{f(t21.get('raw'))} | {f(d21.get('adj_min'))} | {f(d21.get('adj_std'))} | {f(d21.get('all_min'))} | "
            f"{f(t31.get('raw'))} | {f(d31.get('min'))} | {f(d31.get('first'))} | "
            f"{', '.join(r['flags']) or '-'} | {r['note'][:40]} |"
        )
    L.append("")
    L.append("## 2. 分组统计")
    L.append("")
    L.append("| 分组 | n | clips | T2.1 adj_mean（mean / median / min / max） | T3.1 mean（mean / median / min / max） |")
    L.append("|---|---|---|---|---|")
    for g in groups:
        s21 = by_group[g]["T2.1_adj_mean"]
        s31 = by_group[g]["T3.1_mean"]

        def fmt(s):
            if not s["n"]:
                return "-"
            return f"{s['mean']} / {s['median']} / {s['min']} / {s['max']}"

        L.append(
            f"| {g} | {by_group[g]['n']} | {', '.join(by_group[g]['clips'])} | {fmt(s21)} | {fmt(s31)} |"
        )
    L.append("")
    L.append("## 3. 区分度检查")
    L.append("")
    c21 = checks["T2.1_subject_drift_vs_usable"]
    L.append("### 3.1 T2.1：subject_drift vs usable")
    L.append("")
    L.append(f"- subject_drift（n={len(drift_t21)}）adj_mean：`{c21['drift_values']}`，均值 {c21['drift_mean']}")
    L.append(f"- usable（n={len(usable_t21)}）adj_mean：`{c21['usable_values']}`，均值 {c21['usable_mean']}")
    L.append(
        f"- AUC（越低越判为 drift，P(drift < usable)）= **{c21['auc_lower']}**；全分离（max drift < min usable）= **{c21['full_separation']}**"
    )
    L.append("")
    c31 = checks["T3.1_semantic_mismatch_clip"]
    L.append("### 3.2 T3.1：semantic_mismatch 单条 vs 全体")
    L.append("")
    L.append(
        f"- semantic_mismatch：`{c31['clip_ids']}`，CLIP-I = `{c31['values']}`，"
        f"升序排名 {c31['ranks_ascending']} / {c31['n_total']}；usable 均值 {c31['usable_mean']}"
    )
    L.append(f"- T3.1 升序（低→高）：`{checks['T3.1_ranks_ascending']}`")
    L.append(f"- T2.1 升序（低→高）：`{checks['T2.1_ranks_ascending']}`")
    L.append("")
    L.append("## 4. 口径与局限")
    L.append("")
    L.append(
        "- n=10 只用于验证指标方向、排序与工程链路，不能据此定最终阈值；"
        "T2.1/T3.1 的归一化区间与 `flag_below` 仍是 provisional，需扩标 25–30 条后再校准。"
    )
    L.append("- 低运动/纯风景视频 T2.1 天然偏高（需结合 T6.1 `flow_magnitude` 解读）；CLIP-I 对词袋/主体名不敏感，语义细粒度需 T3.2 VLM rubric 补足。")
    L.append("- 切换 CLIP 权重（如 `clip-vit-large-patch14`）即换口径，数值不可直接跨权重比较。")
    L.append("")
    L.append("## 5. 原始产物")
    L.append("")
    L.append(f"- 逐条 JSON：`{args.out_json}`")
    L.append("- 代码：`videoqc/metrics/encoders.py`、`videoqc/metrics/identity.py`、`videoqc/metrics/semantic.py`、`videoqc/pipeline.py`")
    L.append("")
    out_md.write_text("\n".join(L), encoding="utf-8")

    print(f"[done] {len(results)} clips -> {args.out_json} , {args.out_md}")
    print("groups:", {g: by_group[g]["n"] for g in groups})
    print("check T2.1:", json.dumps(c21, ensure_ascii=False))
    print("check T3.1:", json.dumps(c31, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
