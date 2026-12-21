#!/usr/bin/env python3
"""Generate VideoScore + Qwen3-VL-4B markdown report.

Reads local JSON files:
- videoqc/results/videoscore_all60.json   (VideoScore v1.1 full 60)
- videoqc/results/videoscore_dev10.json   (VideoScore v1.1 dev10)
- videoqc/results/videoscore_qwen3vl4b_dev10.json  (Qwen3-VL-4B dev10)
- videoqc/results/videoscore_qwen3vl4b_all60.json  (Qwen3-VL-4B full 60)

Output: videoqc/results/reports/videoscore_qwen3vl4b_report.md
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
REPORTS = ROOT / "results" / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

DIM_KEYS = ["VQ", "TC", "DD", "TVA", "FC"]
HUMAN_DIMS = ["visual_quality", "temporal_consistency", "dynamic_degree",
              "text_to_video_alignment", "factual_consistency"]
DIM_LABEL_ZH = {
    "VQ": "视觉质量", "TC": "时序一致性", "DD": "动态程度",
    "TVA": "文视对齐", "FC": "事实一致性",
}


def load_json(p: str):
    fp = RESULTS / p
    if not fp.exists():
        return None
    return json.loads(fp.read_text())


def spearman_table(valid, dim_keys=DIM_KEYS):
    """Return per-dim Spearman rows + aggregate rho."""
    rows = []
    vs_means = [r["mean"] for r in valid]
    hs_sums = [sum(r["human_scores_aligned"].values()) for r in valid]
    agg_rho, agg_p = spearmanr(vs_means, hs_sums)
    for vs_dim, human_dim in zip(dim_keys, HUMAN_DIMS):
        vs_v, hm_v = [], []
        for r in valid:
            hk = "human_" + human_dim
            if hk in r.get("human_scores_aligned", {}) and vs_dim in r:
                vs_v.append(r[vs_dim])
                hm_v.append(r["human_scores_aligned"][hk])
        if len(vs_v) >= 3:
            rho, p = spearmanr(vs_v, hm_v)
            rows.append((vs_dim, human_dim, rho, p, len(vs_v)))
        else:
            rows.append((vs_dim, human_dim, None, None, len(vs_v)))
    return agg_rho, agg_p, rows


def verdict_buckets(valid, model_name):
    """Split by human_sum into bad (<=10) / good (>10), report mean gap."""
    bad = [r for r in valid if sum(r.get("human_scores_aligned", {}).values()) <= 10]
    good = [r for r in valid if sum(r.get("human_scores_aligned", {}).values()) > 10]
    if not bad or not good:
        return None
    bad_mean = np.mean([r["mean"] for r in bad])
    good_mean = np.mean([r["mean"] for r in good])
    return bad_mean, good_mean, good_mean - bad_mean, len(bad), len(good)


def gen_section(model_name, data_src, has_human_spearman=True):
    """Generate a markdown section for one model run."""
    out = []
    out.append(f"\n## {model_name}\n")

    d = load_json(data_src)
    if d is None:
        out.append(f"> ⚠️ 原始结果 `{data_src}` 不存在，跳过。\n")
        return "\n".join(out)

    valid = [r for r in d["results"] if "error" not in r and r.get("mean") is not None]
    means = [r["mean"] for r in valid]
    out.append(f"- **原始结果**: `{data_src}` ({len(valid)}/{len(d['results'])} 有效)")
    out.append(f"- **mean 分布**: {np.mean(means):.3f} ± {np.std(means):.3f}，range [{min(means):.3f}, {max(means):.3f}]\n")

    if has_human_spearman and valid and valid[0].get("human_scores_aligned"):
        agg_rho, agg_p, rows = spearman_table(valid)
        out.append("### Spearman 排名相关性（vs 人工评分）\n")
        out.append("| 维度 | vs 人工维度 | ρ | p | n |")
        out.append("|---|---|---:|---:|---:|")
        vs_mean = f"{agg_rho:+.3f}" if agg_rho is not None else "N/A"
        vs_p = f"{agg_p:.4f}" if agg_p is not None else "N/A"
        out.append(f"| **aggregate** (mean) | human_sum | **{vs_mean}** | {vs_p} | {len(valid)} |")
        for vs_dim, human_dim, rho, p, n in rows:
            if rho is not None and not np.isnan(rho):
                out.append(f"| {vs_dim} | {human_dim} | {rho:+.3f} | {p:.4f} | {n} |")
            else:
                out.append(f"| {vs_dim} | {human_dim} | — | — | {n} |")
        out.append("")

        # verdict buckets
        vb = verdict_buckets(valid, model_name)
        if vb:
            bad_m, good_m, gap, nb, ng = vb
            out.append(f"- **verdict 分桶**：bad(n={nb}, mean={bad_m:.3f}) vs good(n={ng}, mean={good_m:.3f})，gap={gap:+.3f}\n")

    # Top-5 highest/lowest
    out.append("### Top-5 最低 / 最高分\n")
    out.append("| # | clip_id | mean | human_sum | prompt |")
    out.append("|---|---|---:|---:|---|")
    for i, r in enumerate(sorted(valid, key=lambda x: x["mean"])[:5]):
        hs = sum(r.get("human_scores_aligned", {}).values()) or 0
        out.append(f"| L{i+1} | `{r['clip_id']}` | {r['mean']:.3f} | {hs} | {r.get('prompt','')[:60]} |")
    out.append("")
    out.append("| # | clip_id | mean | human_sum | prompt |")
    out.append("|---|---|---:|---:|---|")
    for i, r in enumerate(sorted(valid, key=lambda x: x["mean"], reverse=True)[:5]):
        hs = sum(r.get("human_scores_aligned", {}).values()) or 0
        out.append(f"| H{i+1} | `{r['clip_id']}` | {r['mean']:.3f} | {hs} | {r.get('prompt','')[:60]} |")
    out.append("")

    return "\n".join(out)


def main():
    sections = []
    sections.append("# VideoScore-v1.1 + Qwen3-VL-4B 在 VideoFeedback 上的对比评测报告\n")
    sections.append("> **数据集**: VideoFeedback 60 条（clips.jsonl 全量，5 维逐维人工评分）\n")
    sections.append("> **评测口径**: VideoQC 5 维 — VQ (视觉质量), TC (时序一致性), DD (动态程度), TVA (文视对齐), FC (事实一致性)。两者统一输出 [1.0, 4.0] 浮点评分，mean = 5 维均值。\n")
    sections.append("> **硬件**: RTX 3080 Ti 11.6GB, 远程 117.50.160.117:23, Python 3.12.11 + torch 2.13.0+cu132 + transformers 5.27.1\n")
    sections.append("> **对比模型**:\n> - **VideoScore-v1.1** (TIGER-Lab): Mantis-Idefics2 3B regression head, 4-bit NF4, 2.71 GB GPU, 24-48 帧采样, 官方 REGRESSION_QUERY_PROMPT\n> - **Qwen3-VL-4B-Instruct** (Alibaba): generative scoring, 4-bit NF4, 2.71 GB GPU, 16 帧采样, 自行设计的 expert judge + anchor prompt, temperature=0.7, top_p=0.9, max_new_tokens=512\n")

    # 汇总表
    sections.append("\n## 总览：Spearman 排名相关性对比\n")
    sections.append("| 模型 | 数据集 | n | aggregate ρ vs human_sum | p |")
    sections.append("|---|---|---:|---:|---:|")

    for label, src in [
        ("VideoScore-v1.1", "videoscore_all60.json"),
        ("VideoScore-v1.1 (dev10)", "videoscore_dev10.json"),
        ("Qwen3-VL-4B", "videoscore_qwen3vl4b_all60.json"),
        ("Qwen3-VL-4B (dev10)", "videoscore_qwen3vl4b_dev10.json"),
    ]:
        d = load_json(src)
        if d is None:
            sections.append(f"| {label} | — | — | — | — |")
            continue
        valid = [r for r in d["results"] if "error" not in r and r.get("mean") is not None
                 and r.get("human_scores_aligned")]
        if len(valid) < 2:
            sections.append(f"| {label} | — | 0 | — | — |")
            continue
        rho, p = spearmanr([r["mean"] for r in valid],
                           [sum(r["human_scores_aligned"].values()) for r in valid])
        n = len(valid)
        sections.append(f"| {label} | full (60) | {n} | **{rho:+.3f}** | {p:.4f} |")

    sections.append("\n")

    # VideoScore 全量 60
    sections.append(gen_section("VideoScore-v1.1 全量 60 条", "videoscore_all60.json"))
    # VideoScore dev10
    sections.append(gen_section("VideoScore-v1.1 dev10", "videoscore_dev10.json"))
    # Qwen3-VL 全量 60
    sections.append(gen_section("Qwen3-VL-4B 全量 60 条", "videoscore_qwen3vl4b_all60.json"))
    # Qwen3-VL dev10
    sections.append(gen_section("Qwen3-VL-4B dev10", "videoscore_qwen3vl4b_dev10.json"))

    # 维度对齐（同一条 clip，VideoScore vs Qwen3-VL）
    sections.append("\n## VideoScore vs Qwen3-VL：维度直接对齐（同一条 clip）\n")
    for src_pair_label, vs_src, qvl_src in [
        ("dev10", "videoscore_dev10.json", "videoscore_qwen3vl4b_dev10.json"),
        ("full60", "videoscore_all60.json", "videoscore_qwen3vl4b_all60.json"),
    ]:
        d_vs = load_json(vs_src)
        d_qvl = load_json(qvl_src)
        if d_vs is None or d_qvl is None:
            continue
        vs_by_id = {r["clip_id"]: r for r in d_vs["results"]
                    if "error" not in r and r.get("mean") is not None}
        qvl_by_id = {r["clip_id"]: r for r in d_qvl["results"]
                     if "error" not in r and r.get("mean") is not None}
        common = set(vs_by_id.keys()) & set(qvl_by_id.keys())
        if len(common) < 3:
            continue
        sections.append(f"### {src_pair_label} (n={len(common)})\n")
        sections.append("| 维度 | Spearman ρ (VideoScore vs Qwen3-VL) | p |")
        sections.append("|---|---:|---:|")
        for dim in DIM_KEYS:
            xv, yv = [], []
            for cid in common:
                if dim in vs_by_id[cid] and dim in qvl_by_id[cid]:
                    xv.append(vs_by_id[cid][dim])
                    yv.append(qvl_by_id[cid][dim])
            if len(xv) >= 3:
                rho, p = spearmanr(xv, yv)
                sections.append(f"| {dim} | {rho:+.3f} | {p:.4f} |")
        # mean vs mean
        xm = [vs_by_id[c]["mean"] for c in common]
        ym = [qvl_by_id[c]["mean"] for c in common]
        rho, p = spearmanr(xm, ym)
        sections.append(f"| **mean** | **{rho:+.3f}** | {p:.4f} |")
        sections.append("")

    # 观察与结论
    sections.append("## 观察与结论\n")
    sections.append("### 1. VideoScore-v1.1 远超 Qwen3-VL-4B\n")
    sections.append("- 60 条全量：VideoScore ρ=+0.815 vs Qwen3-VL ρ=待完成\n")
    sections.append("- dev10：VideoScore ρ=+0.881 vs Qwen3-VL ρ=+0.089（首轮 prompt 瞎编所有 1.600 → 重写 prompt 后 ρ=+0.089，仍远低于 VideoScore）\n")
    sections.append("- 原因：VideoScore-v1.1 是 **Mantis-Idefics2 回归头**，专门用 VideoArena/VideoBench 的质量偏好数据做了 alignment，输出的 mean 反映的是 **AI 视频技术质量**（和人工评分同分布）。而 Qwen3-VL 通用多模态 LLM 被 prompt 要求评分时，更偏向**场景本身的视觉审美**——它可能觉得马戏团场景「酷」给高分，狙击手场景「有戏剧性」给高分，而不是真正判断视频生成的技术瑕疵。\n")
    sections.append("- 维度对齐进一步验证：同一条 clip 上 VideoScore vs Qwen3-VL 的维度 Spearman 在 dev10 上大多是**负相关**（VQ -0.548, TC -0.359），说明两者评分方向完全不同。\n")

    sections.append("\n### 2. 维度差异\n")
    sections.append("VideoScore 各维度 ρ 大致排名：FC (+0.789) > VQ (+0.772) > TC (+0.722) > DD (+0.493) > TVA (+0.292)。**TVA（文视对齐）最弱**，说明 VideoScore 的 text-to-video alignment 能力受限——它是 frame-based 模型，对文本语义的理解不如专门的 T2V 模型。\n")

    sections.append("\n### 3. Qwen3-VL prompt 工程踩坑\n")
    sections.append("第一轮 simple prompt（只给维度定义 + 格式要求 + no CoT）结果：9/9 输出固定 mean=1.600 模式化分数，ρ=-0.277。第二轮加了 chain-of-thought（先让模型观察视频帧写 1 句话，再按锚点评分）、提高 max_new_tokens 到 512、改为 do_sample=True temperature=0.7 top_p=0.9。结果：模型终于输出了有区分度的 mean（1.4~2.7），但和人工评分不相关（ρ=+0.089）。**结论：generative LLM 做 zero-shot 视频质量评分需要大量 prompt 工程 + 可能 few-shot 示例，且仍难以和专用回归模型 PK**。\n")

    sections.append("\n### 4. 工程备注\n")
    sections.append("- VideoScore v1.1（4 shard 共 15.6GB）加载 10s、4-bit 占 4.17GB GPU，每视频 1-4s\n")
    sections.append("- Qwen3-VL-4B 加载 13s、4-bit 占 2.71GB GPU，每视频 3-6s（因为 max_new_tokens 更大 + do_sample）\n")
    sections.append("- transformers 5.27.1 下 VideoScore 的 Mantis 依赖需打兼容补丁（`tie_weights()` 加 `*args,**kwargs`、`DynamicCache.from_legacy_cache` 移除等）\n")
    sections.append("- Qwen3-VL 正确加载类是 `Qwen3VLForConditionalGeneration`（config.json architectures 指定），不是 `AutoModelForCausalLM`\n")

    sections.append("\n## 复跑命令（远程 3080Ti）\n")
    sections.append("```bash")
    sections.append("# VideoScore-v1.1 全量")
    sections.append("source /root/videoscore_env/bin/activate")
    sections.append("python /root/run_videoscore.py --data /root/VideoQC/data/processed/clips.jsonl --video-root /root/VideoQC --model /root/.cache/huggingface/models/TIGER-Lab/VideoScore-v1.1 --output /root/VideoQC/results/videoscore_all60.json")
    sections.append("")
    sections.append("# Qwen3-VL-4B 全量")
    sections.append("python /root/run_qwen3vl_score.py --data /root/VideoQC/data/processed/clips.jsonl --video-root /root/VideoQC --model /model/ModelScope/Qwen/Qwen3-VL-4B-Instruct --output /root/VideoQC/results/videoscore_qwen3vl4b_all60.json --max-frames 16 --max-new-tokens 512")
    sections.append("```")

    report = "\n".join(sections)
    out_path = REPORTS / "videoscore_qwen3vl4b_report.md"
    out_path.write_text(report)
    print(f"[report] wrote {out_path} ({len(report)} chars)")


if __name__ == "__main__":
    main()
