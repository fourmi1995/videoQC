#!/usr/bin/env python3
"""合并 VBench dev10 official + proxy 结果为统一 JSON/Markdown 报告。"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "results" / "reports"
OFF = REP / "vbench_dev10_official.json"
PRO = REP / "vbench_dev10_proxy.json"
OUT_JSON = REP / "vbench_dev10.json"
OUT_MD = REP / "vbench_dev10.md"

# VBench 16 维标准顺序与中文名
DIMS = [
    ("subject_consistency", "主体一致性"),
    ("background_consistency", "背景一致性"),
    ("temporal_flickering", "时序闪烁"),
    ("motion_smoothness", "运动平滑"),
    ("dynamic_degree", "动态程度"),
    ("aesthetic_quality", "美学质量"),
    ("imaging_quality", "成像质量"),
    ("object_class", "物体类别"),
    ("multiple_objects", "多物体"),
    ("human_action", "人物动作"),
    ("color", "颜色"),
    ("spatial_relationship", "空间关系"),
    ("scene", "场景"),
    ("appearance_style", "外观风格"),
    ("temporal_style", "时序风格"),
    ("overall_consistency", "整体一致性"),
]
OFFICIAL_11 = ["subject_consistency", "background_consistency", "temporal_flickering",
               "motion_smoothness", "dynamic_degree", "aesthetic_quality", "imaging_quality",
               "human_action", "appearance_style", "temporal_style", "overall_consistency"]
PROXY_5 = ["object_class", "multiple_objects", "color", "scene", "spatial_relationship"]


def load_human():
    out = {}
    for line in (ROOT / "data" / "processed" / "p0_human_init.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if o.get("clip_id") and o.get("verdict"):
            out[o["clip_id"]] = {
                "verdict": o.get("verdict"),
                "failure_labels": o.get("failure_labels") or [],
            }
    return out


def main():
    off = json.loads(OFF.read_text())["dims"]
    pro_raw = json.loads(PRO.read_text())
    pro = pro_raw["dims"]
    human = load_human()
    clip_ids = list(human.keys())

    merged_dims = {}
    for dim, cn in DIMS:
        if dim in off:
            v = off[dim]
            merged_dims[dim] = {
                "name_cn": cn,
                "score": v.get("score"),
                "per_clip": v.get("per_clip", {}),
                "coverage": f"{len(v.get('per_clip', {}))}/{len(clip_ids)}",
                "source": v.get("source"),
                "seconds": v.get("seconds"),
            }
        elif dim in pro:
            v = pro[dim]
            merged_dims[dim] = {
                "name_cn": cn,
                "score": v.get("score"),
                "per_clip": v.get("per_clip", {}),
                "coverage": v.get("coverage"),
                "source": v.get("source"),
                "seconds": None,
            }

    per_clip = {}
    for cid in clip_ids:
        row = {"verdict": human[cid]["verdict"], "failure_labels": human[cid]["failure_labels"]}
        for dim, _ in DIMS:
            row[dim] = merged_dims[dim]["per_clip"].get(cid)
        per_clip[cid] = row

    meta = {
        "dataset": "VideoFeedback P1 子集 dev10（10 条已人工初判）",
        "gpu": "RTX 3080 Ti 11.6GB (remote 117.50.160.117)",
        "date": "2026-12-21",
        "vbench_official_code": "/root/VBench (Vchitect/VBench)",
        "official_seconds_sum": round(sum(v.get("seconds") or 0 for k, v in off.items()), 1),
        "proxy_model": pro_raw.get("model"),
        "proxy_frames": pro_raw.get("n_frames"),
        "notes": [
            "9 维直接调用 VBench 官方 compute 函数；dynamic_degree 用官方阈值/公式 + torchvision RAFT 权重（官方 Dropbox RAFT 不可达）；human_action 用官方 UMT 模型，但目标动作由 CLIP 把 prompt 映射到最接近的 Kinetics-400 类别（VideoFeedback prompt 非 K400 动作模板）。",
            "5 个 prompt 依赖语义维度用 Qwen2.5-VL-3B 4-bit 逐帧代理（GRiT/Tag2Text + detectron2 在 py3.12/torch2.13 下不可用），auxiliary_info 为 dev10 按 prompt 人工抽取；空间关系 dev10 无显式关系 → N/A（0/10 适用）。",
            "temporal_flickering 官方设计用于静态 prompt（frozen/still），对运动视频会把正常运动计入帧差，故数值只宜相对比较；appearance_style/temporal_style/overall_consistency 的 prompt 由 source prompt / style 短语构造，且 temporal_style 与 overall_consistency 官方实现相同，仅在 query 上不同。",
            "所有数值仅用于工程链路验证，样本 n=10 且非 VBench 标准 prompt 套件，不构成官方榜单分数。",
        ],
    }
    merged = {"meta": meta, "dims": merged_dims, "per_clip": per_clip}
    OUT_JSON.write_text(json.dumps(merged, ensure_ascii=False, indent=2))

    # ---------------- Markdown ----------------
    lines = []
    lines.append("# VBench 16 维指标在 dev10 上的测试报告（RTX 3080 Ti）\n")
    lines.append("> 数据：VideoFeedback P1 子集 dev10（10 条，5 usable / 5 bad，当前 `p0_human_init.jsonl`）")
    lines.append("> 环境：远程 RTX 3080 Ti 11.6GB · 官方 VBench 代码 + 隔离 venv（`/root/vbench_env`，timm 1.0.12）+ py312 Qwen2.5-VL-3B-Instruct 4-bit")
    lines.append("> 原始结果：[vbench_dev10_official.json](vbench_dev10_official.json)（11 维官方实现）、[vbench_dev10_proxy.json](vbench_dev10_proxy.json)（5 维 Qwen 代理，含逐帧布尔明细）")
    lines.append(f"> 用时：官方 11 维合计 {meta['official_seconds_sum']}s（模型权重已预先缓存；不含下载/环境准备），Qwen 代理约 90s + 模型加载")
    lines.append("")

    lines.append("## 1. 16 维汇总\n")
    lines.append("| 维度 | 中文 | dev10 均值 | 覆盖 | 最小–最大 | 实现/口径 |")
    lines.append("|---|---|---:|---:|---|---|")
    for dim, cn in DIMS:
        v = merged_dims[dim]
        vals = list(v["per_clip"].values())
        if v["score"] is None or not vals:
            lines.append(f"| `{dim}` | {cn} | **N/A** | {v['coverage']} | — | {v['source']}（无适用 prompt） |")
        else:
            prov = "VBench 官方" if v["source"] and "vbench_official" in v["source"] else (
                "VBench 公式 + torchvision RAFT" if "raft" in str(v["source"]) else (
                    "VBench UMT + CLIP 目标映射" if "umt" in str(v["source"]) else "Qwen2.5-VL-3B 代理"))
            lines.append(f"| `{dim}` | {cn} | {v['score']:.4f} | {v['coverage']} | {min(vals):.3f}–{max(vals):.3f} | {prov} |")
    lines.append("")

    lines.append("## 2. 逐条结果（官方实现 11 维）\n")
    lines.append("| clip_id | verdict | 人工标签 | subj | bg | flicker | motion | dynamic | aesthetic | imaging | human | appear | t_style | overall |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cid in clip_ids:
        r = per_clip[cid]
        def f(k): return "—" if r.get(k) is None else f"{r[k]:.3f}"
        lines.append(f"| `{cid}` | {r['verdict']} | {','.join(r['failure_labels']) or '-'} | {f('subject_consistency')} | {f('background_consistency')} | {f('temporal_flickering')} | {f('motion_smoothness')} | {f('dynamic_degree')} | {f('aesthetic_quality')} | {f('imaging_quality')} | {f('human_action')} | {f('appearance_style')} | {f('temporal_style')} | {f('overall_consistency')} |")
    lines.append("")
    lines.append("## 3. 逐条结果（语义代理 5 维，Qwen2.5-VL-3B）\n")
    lines.append("| clip_id | verdict | 人工标签 | object_class | multiple_objects | color | scene | spatial |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|")
    for cid in clip_ids:
        r = per_clip[cid]
        def f(k): return "—" if r.get(k) is None else f"{r[k]:.3f}"
        lines.append(f"| `{cid}` | {r['verdict']} | {','.join(r['failure_labels']) or '-'} | {f('object_class')} | {f('multiple_objects')} | {f('color')} | {f('scene')} | {f('spatial_relationship')} |")
    lines.append("")

    lines.append("## 4. 口径与偏差说明（必读）\n")
    lines.append("1. **官方实现 9 维**：`temporal_flickering`、`background_consistency`、`subject_consistency`、`aesthetic_quality`、`imaging_quality`、`motion_smoothness`、`appearance_style`、`temporal_style`、`overall_consistency` 直接调用 VBench 仓库函数；模型权重：DINO ViT-B/16、OpenAI CLIP ViT-B/32 & ViT-L/14、LAION aesthetic linear、MUSIQ-SPAQ、AMT-S、ViCLIP FLT。")
    lines.append("2. **`dynamic_degree`**：沿用官方 8fps 抽帧、flow 幅度 top-5% 均值阈值 `6*(scale/256)`、`count_num=round(4*n/16)` 规则；官方 Dropbox `raft-things.pth` 不可达，改用 torchvision `raft_large_C_T_SKHT_V2` 权重。")
    lines.append("3. **`human_action`**：官方 UMT ViT-L/16 + 16 帧 + sigmoid≥0.85 top-5。VBench 用文件名/prompt 里的 Kinetics-400 动作标签做精确匹配；VideoFeedback prompt 不是 K400 模板，故用 CLIP ViT-B/32 文本相似度为每条 clip 选最接近的 K400 类别作为目标，明细见附录。该维度对任意 prompt 不具可靠性（10 条中仅 `4000524` 命中，目标为 CLIP 映射的 `robot dancing`）。")
    lines.append("4. **5 个语义维度**：官方依赖 GRiT（object/multiple/color/spatial）与 Tag2Text（scene）且需要 VBench 专用 prompt 的 auxiliary_info；detectron2 在当前 py3.12/torch2.13 环境无法编译/安装，故用 Qwen2.5-VL-3B 4-bit 对 16 帧逐帧回答 true/false 代理（4 帧一批），按 VBench 的 frame success rate 汇总；color 按“目标物体出现帧中颜色正确比例”。`spatial_relationship` 在 dev10 prompt 中没有显式空间关系 → N/A（覆盖 0/10）。")
    lines.append("5. **`temporal_flickering` 非静态数据 caveat**：VBench 只在其静态 prompt（still/frozen）上使用该指标，帧间 MAE 反映“不动的程度”；对运动视频会把正常运动算成 flicker，因此这里 0.67–0.99 只宜做相对比较（`6004924` 最低 0.672，与人工 flicker 标签一致）。")
    lines.append("6. **`appearance_style` / `temporal_style` / `overall_consistency`**：不是 VBench 标准 prompt 套件；`appearance_style` 与 `temporal_style` 使用按 prompt 人工抽取的 style 短语作为 query，`overall_consistency` 用完整 prompt。VBench 官方 `temporal_style` 与 `overall_consistency` 代码相同（均 ViCLIP + 文本 query），在 VBench 中靠**不同 prompt 套件**区分；任意 prompt 下把 temporal_style query 换成 style 短语以作区分。ViCLIP/CLIP 相似度绝对值偏低（~0.15–0.24）是正常量纲。")
    lines.append("7. **`imaging_quality`**：官方 aggregate 除以 100，但 per-video 返回原始 0–100 MUSIQ；本报告 per-clip 统一除以 100，与 aggregate 口径一致。")
    lines.append("")

    lines.append("## 5. 观察（n=10，仅方向性）\n")
    lines.append("- **VBench 的时序/主体一致性对 `6004924`（人工：subject_drift + flicker）最敏感**：`subject_consistency=0.562`、`background_consistency=0.776`、`temporal_flickering=0.672`、`motion_smoothness=0.696`，四项均为 10 条最低；`8000234`（subject_drift）的 `subject_consistency=0.830` 为第二低。说明官方 DINO/CLIP 帧间一致性在我们的视频上方向正确。")
    lines.append("- **语义维度未被官方通用指标捕获**：`5000831`、`4000159`（人工 semantic_mismatch）在 subject/background/motion 等维度均接近 0.95–0.99，与 usable 无明显差异；与 T3.1 CLIP-I 的结论一致，语义错配需要 VLM rubric/人工，不是帧一致性指标能解决的。")
    lines.append("- **`dynamic_degree` 二值分布（7/10 动态）**：判为静态的 3 条为 `5000831`（大象在坑里缓慢挣扎）、`0000037`（两人对话近景）、`4003452`（宇宙缓慢运动），符合直观；它只说明“是否动”，不等于质量。")
    lines.append("- **`human_action` 0.10 不可用**：仅 `4000524` 命中，且 CLIP 映射目标是 `robot dancing`（并非 prompt 的真实动作）；VBench 动作维度需 prompt 本身就是 Kinetics-400 动作，不适合直接迁移到自由 prompt。")
    lines.append("- **代理维度覆盖低、噪声大**：object_class 覆盖 9/10、scene 6/10、multiple_objects 3/10、color 1/10、spatial 0/10；Qwen2.5-VL-3B 的逐帧布尔判定很粗糙（例如 `5000831` multiple=0、`9000025` multiple=0.25，可能低估共现/受镜头切换影响），只能作为链路验证，不能作为语义质量结论。")
    lines.append("- **整体看**：11 个官方实现维度在 3080Ti 上全部跑通，单条约 2–8s/维；16 维中 15 维有数值、1 维 N/A。可作为 VideoQC 的上游参考实现/弱特征，但正式结论仍应以 VideoQC 已有的 T1–T7 + 人工标注为主。")
    lines.append("")

    lines.append("## 附录：`human_action` 逐条 CLIP 目标动作与 UMT top-5\n")
    ha = off.get("human_action", {}).get("details", {})
    for cid in clip_ids:
        d = ha.get(cid, {})
        top = ", ".join([f"{t['label']}({t['prob']})" for t in d.get("top5", [])])
        lines.append(f"- `{cid}`：CLIP 目标=`{d.get('target_action')}`，命中={d.get('hit')}；UMT top5: {top}")
    lines.append("")
    lines.append("## 复跑命令（远程 3080Ti）\n")
    lines.append("```bash")
    lines.append("cd /root/VideoQC")
    lines.append("# 官方 11 维（需 /root/VBench 与 /root/.cache/vbench 权重）")
    lines.append("PYTHONPATH=/root/VBench /root/vbench_env/bin/python scripts/run_vbench_official.py --resume")
    lines.append("# Qwen2.5-VL-3B 代理 5 维")
    lines.append("VIDEOQC_VLM_MODEL=/model/ModelScope/Qwen/Qwen2.5-VL-3B-Instruct /usr/local/miniconda3/envs/py312/bin/python scripts/run_vbench_proxy.py --resume")
    lines.append("# 合并报告（本地或远程均可；路径相对仓库根）")
    lines.append("python3 scripts/merge_vbench_report.py")
    lines.append("```")
    OUT_MD.write_text("\n".join(lines))
    print("wrote", OUT_JSON, "and", OUT_MD)


if __name__ == "__main__":
    main()
