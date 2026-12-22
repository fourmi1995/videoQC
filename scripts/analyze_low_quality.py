#!/usr/bin/env python3
"""分析全量 60 clips 中的低质量视频（纯 CPU，消费已落盘结果）。

输入：
  data/processed/clips.jsonl              — human_scores / human_score_sum / source_model / prompt
  results/videoscore_all60.json           — VideoScore-v1.1 5 维 + mean
  results/reports/p1_vlm_all60.json       — T3.2 Qwen3-VL-4B 4 维 + labels + rationale
  results/reports/p1_scores_v06.json      — P1 T1–T7 + decision/score
输出：
  results/reports/low_quality_analysis.md
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
HUMAN_DIMS = [
    "visual_quality",
    "temporal_consistency",
    "dynamic_degree",
    "text_to_video_alignment",
    "factual_consistency",
]
VS_DIMS = ["VQ", "TC", "DD", "TVA", "FC"]
VLM_DIMS = ["prompt_alignment", "subject_consistency", "temporal_quality", "artifact_level"]


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith('{"_note'):
            continue
        rows.append(json.loads(line))
    return rows


def main() -> int:
    clips = load_jsonl(ROOT / "data/processed/clips.jsonl")
    cmap = {c["clip_id"]: c for c in clips}

    vs = json.loads((ROOT / "results/videoscore_all60.json").read_text(encoding="utf-8"))
    vsmap = {r["clip_id"]: r for r in vs["results"]}

    vlm = json.loads((ROOT / "results/reports/p1_vlm_all60.json").read_text(encoding="utf-8"))
    vmap = {c["clip_id"]: c for c in vlm["clips"]}

    p1 = json.loads((ROOT / "results/reports/p1_scores_v06.json").read_text(encoding="utf-8"))
    p1map = {c["clip"]["clip_id"]: c["report"] for c in p1["clips"]}

    hs = {cid: cmap[cid]["human_score_sum"] for cid in cmap}
    # 口径与 calibration_pack_v1 一致：human_sum <= 10 为 bad
    bad_h = {cid for cid, v in hs.items() if v <= 10}
    good_h = set(hs) - bad_h
    # VideoScore 30 分位阈值 1.967（calibration_pack_v1）
    bad_v = {cid for cid, r in vsmap.items() if r["mean"] <= 1.967}
    good_v = set(vsmap) - bad_v

    L: list[str] = []
    L.append("# VideoQC 全量 60 clips 低质量视频分析")
    L.append("")
    L.append(
        "> 数据：`results/reports/p1_vlm_all60.json`(Qwen3-VL-4B 全量) + "
        "`results/videoscore_all60.json`(VideoScore-v1.1) + `results/reports/p1_scores_v06.json`(P1 T1–T7) "
        "+ `data/processed/clips.jsonl`(human_scores)。"
    )
    L.append("")
    L.append("## 1. 低质量口径（三份结果各有一套，先对齐）")
    L.append("")
    L.append("| 口径 | 定义 | 低质量 n | 说明 |")
    L.append("|---|---|---:|---|")
    L.append(
        f"| **human bad** | `human_score_sum ≤ 10`（5 维各 1–4，满分 20） | **{len(bad_h)}** | "
        "与 `calibration_pack_v1` 的 verdict 二分类口径一致 |"
    )
    L.append(
        f"| **VideoScore bad** | `mean ≤ 1.967`（全量 30 分位） | **{len(bad_v)}** | "
        "5 维均值 [1,4]，由 `calibration_pack_v1` 定阈 |"
    )
    dec = Counter(p1map[c].get("decision") for c in p1map)
    L.append(
        f"| **P1 decision** | v0.6 `score < 0.40` → reject；0.40–0.70 retry | "
        f"**reject {dec.get('reject', 0)} / retry {dec.get('retry', 0)} / accept {dec.get('accept', 0)}** | "
        "T1.2 主导权重 |"
    )
    lab_cnt = Counter(l for c in vmap.values() for l in (c["vlm"].get("failure_labels") or []))
    L.append(
        f"| **VLM low_quality** | `artifact_level ≥ 4`（1=干净，5=重伪影） | **{lab_cnt.get('low_quality', 0)}/60** | "
        "⚠️ 发射饱和 ≈ 无区分度，见 §5 |"
    )
    L.append("")
    L.append(
        f"- human bad ∩ VideoScore bad = **{len(bad_h & bad_v)}**；"
        f"仅 human bad = **{len(bad_h - bad_v)}**；仅 VideoScore bad = **{len(bad_v - bad_h)}**。"
        f"两者重合度 {len(bad_h & bad_v)}/{len(bad_h | bad_v)}。"
    )
    L.append("")

    # ---- 2. 24 bad_h 清单 ----
    L.append(f"## 2. human bad 清单（n={len(bad_h)}，按 human_score_sum 升序、同分按 VideoScore mean 升序）")
    L.append("")
    L.append(
        "| # | clip_id | source_model | h_sum | VS_mean | VS VQ/TC/DD/TVA/FC | VLM pa/sc/tq/al | VLM failure_labels | P1 decision (score) | prompt |"
    )
    L.append("|---|---|---|---:|---:|---|---|---|---|---|")
    rows = sorted(bad_h, key=lambda c: (hs[c], vsmap[c]["mean"]))
    for i, cid in enumerate(rows, 1):
        r = vsmap[cid]
        vm = vmap[cid]
        sc = vm["vlm"]["scores"]
        d = p1map[cid]
        vsd = "/".join(f"{r[k]:.2f}" for k in VS_DIMS)
        vd = "/".join(str(sc.get(k, "-")) for k in VLM_DIMS)
        prompt = (cmap[cid].get("prompt") or "").replace("|", "/")[:46]
        L.append(
            f"| {i} | `{cid}` | {cmap[cid].get('source_model')} | {hs[cid]} | {r['mean']:.2f} | {vsd} | "
            f"{vd} | {', '.join(vm['vlm'].get('failure_labels') or []) or '-'} | "
            f"{d.get('decision')} ({d.get('score', 0):.2f}) | {prompt} |"
        )
    L.append("")
    L.append("`pa`=prompt_alignment，`sc`=subject_consistency，`tq`=temporal_quality，`al`=artifact_level（越高越差）。")
    L.append("")

    # ---- 3. 失败模式 ----
    L.append("## 3. 失败模式：低质量到底差在哪一维")
    L.append("")
    L.append("### 3.1 人工 5 维（bad vs good）")
    L.append("")
    L.append("| 维度 | bad 均值 | good 均值 | gap | bad 中 =1 占比 |")
    L.append("|---|---:|---:|---:|---:|")
    dim_rows = []
    for d in HUMAN_DIMS:
        b = [cmap[c]["human_scores"][d] for c in bad_h]
        g = [cmap[c]["human_scores"][d] for c in good_h]
        gap = mean(g) - mean(b)
        frac1 = sum(1 for x in b if x == 1) / len(b)
        dim_rows.append((gap, d, mean(b), mean(g), frac1))
    for gap, d, bm, gm, frac1 in sorted(dim_rows, reverse=True):
        L.append(f"| {d} | {bm:.2f} | {gm:.2f} | **{gap:+.2f}** | {frac1:.0%} |")
    L.append("")
    L.append("### 3.2 VideoScore 5 维（VideoScore bad vs good）")
    L.append("")
    L.append("| 维度 | bad 均值 | good 均值 | gap |")
    L.append("|---|---:|---:|---:|")
    vdim_rows = []
    for d in VS_DIMS:
        b = [vsmap[c][d] for c in bad_v]
        g = [vsmap[c][d] for c in good_v]
        vdim_rows.append((mean(g) - mean(b), d, mean(b), mean(g)))
    for gap, d, bm, gm in sorted(vdim_rows, reverse=True):
        L.append(f"| {d} | {bm:.2f} | {gm:.2f} | **{gap:+.2f}** |")
    L.append("")
    L.append("### 3.3 解读")
    L.append("")
    L.append(
        "- **最强区分维度是 factual_consistency（人工 gap +1.40，19/24 条 =1）和画质（visual_quality +1.07，14/24 =1）**；"
        "VideoScore 侧对应 FC/VQ（各 +1.14）。低质量的主因是**物体/结构错误 + 画面崩坏**，不是「不好看」。"
    )
    L.append(
        "- **dynamic_degree / DD 不是判别维度**：人工 gap 仅 +0.06；VideoScore DD gap 甚至是 -0.19（bad 反而更「动」）。"
        "这解释了为什么 T1.2（运动类特征）做 decision 时对低质量召回弱。"
    )
    L.append(
        "- **temporal_consistency 排第二（+1.19）**，但 VideoScore TC gap 只有 +0.82，且 TVA gap 仅 +0.26——"
        "语义对齐维度在 60 条内区分度最低，与全量 Spearman 里 TVA 最弱（+0.29）一致。"
    )
    L.append("")

    # ---- 4. source model ----
    L.append("## 4. 按生成模型（source_model）看低质量集中度")
    L.append("")
    L.append("| source_model | n | human bad n | bad 率 | human_sum 均值 | VS mean 均值 |")
    L.append("|---|---:|---:|---:|---:|---:|")
    by_model: dict[str, list[str]] = defaultdict(list)
    for cid, c in cmap.items():
        by_model[c.get("source_model") or "?"].append(cid)
    model_rows = []
    for m, cids in by_model.items():
        bn = sum(1 for c in cids if c in bad_h)
        model_rows.append((bn / len(cids), m, len(cids), bn, mean(hs[c] for c in cids), mean(vsmap[c]["mean"] for c in cids)))
    for rate, m, n, bn, hm, vm_ in sorted(model_rows, reverse=True):
        L.append(f"| {m} | {n} | {bn} | {rate:.0%} | {hm:.2f} | {vm_:.2f} |")
    L.append("")
    L.append(
        "- 低质量高度集中在 **t2vz (6/6)、zs_576w (2/2)、lvdm (5/7)、ms (7/10)**；"
        "**vc2/pika 0/7、lavie_base 1/10、fastsvd 1/5、hotshot 1/5** 基本不产低质量。"
    )
    L.append("- 说明这批低质量是「生成模型代差」导致的系统性缺陷，而非随机样本噪声。")
    L.append("")

    # ---- 5. VLM ----
    L.append("## 5. VLM（Qwen3-VL-4B）对低质量视频的判定")
    L.append("")
    L.append("| 分组 | n | pa | sc | tq | al |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for name, grp in [("human bad", bad_h), ("human good", good_h)]:
        vals = {d: [vmap[c]["vlm"]["scores"].get(d) for c in grp] for d in VLM_DIMS}
        vals = {d: [x for x in v if x is not None] for d, v in vals.items()}
        L.append(
            f"| {name} | {len(grp)} | "
            + " | ".join(f"{mean(vals[d]):.2f}" if vals[d] else "-" for d in VLM_DIMS)
            + " |"
        )
    L.append("")
    L.append(
        "- ⚠️ **artifact_level 饱和**：60 条里 55 条 =5、4 条 =4、仅 1 条 =1 → `low_quality` 标签 59/60，"
        "几乎无区分度；bad vs good 的 artifact 均值 4.96 vs 4.81 也几乎一样。VLM 的「画质」维度 zero-shot 不可用。"
    )
    L.append(
        "- ✅ **prompt_alignment 是 VLM 唯一有信息的维度**（bad 2.79 vs good 3.14）；"
        f"human bad 中 **{sum(1 for c in bad_h if (vmap[c]['vlm']['scores'].get('prompt_alignment') or 5) <= 2)}/24** 条 pa≤2，"
        "语义不符的 clip 给了具体理由（见下）。"
    )
    L.append("")
    L.append("**VLM 抓到的语义不符例子（human bad 中 pa≤2 的片段）**")
    L.append("")
    L.append("| clip_id | prompt | VLM rationale（节选） |")
    L.append("|---|---|---|")
    for cid in rows:
        sc = vmap[cid]["vlm"]["scores"]
        pa = sc.get("prompt_alignment")
        if pa is not None and pa <= 2:
            prompt = (cmap[cid].get("prompt") or "").replace("|", "/")[:52]
            rat = (vmap[cid]["vlm"].get("rationale") or "").replace("\n", " ").replace("|", "/")[:100]
            L.append(f"| `{cid}` | {prompt} | {rat} |")
    L.append("")
    L.append(
        "- 反例（VLM 漏判 low quality）：`vf_test_1003660`（prompt: pretty woman running in the park high quality）"
        "VLM 给 pa=5/sc=5/tq=5，rationale「画面清晰，动作连贯，无伪影」；但 VideoScore mean=1.67，human_sum=9。"
        "**VLM 零样本 rubric 对真实画质/结构错误基本盲视**，与它全量 prompt_alignment ρ 只有 +0.307 吻合。"
    )
    L.append("")

    # ---- 6. P1 decision 一致性 ----
    L.append("## 6. P1 decision 对低质量的召回")
    L.append("")
    dec_bad = Counter(p1map[c].get("decision") for c in bad_h)
    dec_good = Counter(p1map[c].get("decision") for c in good_h)
    L.append("| | accept | retry | reject |")
    L.append("|---|---:|---:|---:|")
    L.append(
        f"| human bad (n={len(bad_h)}) | {dec_bad.get('accept',0)} | {dec_bad.get('retry',0)} | {dec_bad.get('reject',0)} |"
    )
    L.append(
        f"| human good (n={len(good_h)}) | {dec_good.get('accept',0)} | {dec_good.get('retry',0)} | {dec_good.get('reject',0)} |"
    )
    L.append("")
    L.append(
        f"- P1 score 均值：bad **{mean(p1map[c].get('score', 0) for c in bad_h):.2f}** vs good "
        f"**{mean(p1map[c].get('score', 0) for c in good_h):.2f}**——有方向但分不开。"
    )
    L.append(
        "- 4 条 reject 中 **3 条不是 human bad**（`4000066` hs=13、`4000393` hs=14、`6001115` hs=12），"
        "仅 `6004924`（hs=7）是真差 → 误杀率 75%。"
    )
    L.append(
        "- 典型漏判：`3003801`（Earth revolving as we see from the space，hs=7，VS=1.96）P1 decision=**accept 0.87**——"
        "近静态画面让 T1.2 warp error 极低，但内容是崩的（VLM pa=1, tq=1 flicker）。"
        "另一条 `3005701`（hs=7）同样 accept 0.86。"
    )
    L.append("")

    # ---- 7. 分歧 ----
    L.append("## 7. 两套 gold 的分歧样本")
    L.append("")
    L.append("| 分歧 | clip_id | h_sum | VS_mean | source | prompt |")
    L.append("|---|---|---:|---:|---|---|")
    for cid in sorted(bad_h - bad_v, key=lambda c: (hs[c], vsmap[c]["mean"])):
        L.append(
            f"| human bad / VS 不差 | `{cid}` | {hs[cid]} | {vsmap[cid]['mean']:.2f} | "
            f"{cmap[cid].get('source_model')} | {(cmap[cid].get('prompt') or '')[:46]} |"
        )
    for cid in sorted(bad_v - bad_h, key=lambda c: vsmap[c]["mean"]):
        L.append(
            f"| VS bad / human 不差 | `{cid}` | {hs[cid]} | {vsmap[cid]['mean']:.2f} | "
            f"{cmap[cid].get('source_model')} | {(cmap[cid].get('prompt') or '')[:46]} |"
        )
    L.append("")
    L.append(
        "- `human only` 9 条多为「内容/事实严重错但画质/纹理还行」——VideoScore 视觉回归头对「物体反常识」不敏感。"
    )
    L.append(
        "- `VS only` 3 条为 `3002539` / `6001069` / `6001115`：VS 认为画质/事实差，但 human 打 11–12；"
        "其中 `6001115` 同时被 P1 reject，属于跨模型一致的争议样本，值得人工复核。"
    )
    L.append("")

    # ---- 8. 结论 ----
    L.append("## 8. 结论")
    L.append("")
    L.append(
        "1. **低质量的主因是「事实/结构错误 + 画质崩坏 + 时序不一致」，不是动态不足**；"
        "人审与 VideoScore 的维度 gap 都指向 FC/VQ/TC，DD 无区分度。"
    )
    L.append(
        "2. **低质量集中在老模型**（t2vz 6/6、zs_576w 2/2、lvdm 5/7、ms 7/10），"
        "新模型（vc2/pika/lavie_base/fastsvd/hotshot）几乎不产 bad。"
    )
    L.append(
        "3. **P1 decision（T1.2 主导）只抓得到「运动崩坏」型低质量**，对静态但内容崩的 clip 会误 accept"
        "（`3003801`、`3005701` 是反例），且 4 条 reject 误杀 3 条 → 需要引入语义/事实特征或 VideoScore。"
    )
    L.append(
        "4. **VLM zero-shot 的 artifact/low_quality 饱和失效（59/60）**，唯一可用的是 prompt_alignment（能抓语义不符，"
        "如「无钢琴却 prompt 说钢琴」「non-futuristic」）；对真实画质盲视（`1003660` 反例）。"
    )
    L.append(
        "5. 若要做低质量自动拦截：**优先用 VideoScore mean（≤1.967）或 human-calibrated 阈值**；"
        "P1 自身可用 FC/VQ 类像素指标补充，不要只靠 T1.2。"
    )
    L.append("")
    L.append("## 9. 复跑")
    L.append("")
    L.append("```bash")
    L.append("cd videoqc && python3 scripts/analyze_low_quality.py")
    L.append("```")
    L.append("")

    out = ROOT / "results/reports/low_quality_analysis.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"[done] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
