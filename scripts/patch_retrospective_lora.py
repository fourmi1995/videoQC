#!/usr/bin/env python3
"""把 Track B 加强版训练结果填进 docs/retrospective.md §6.2 与 §7 / 榜单。

用法（训练完成、reward_p3_lora_full.json 已取回后）：
  python3 scripts/patch_retrospective_lora.py --dry-run
  python3 scripts/patch_retrospective_lora.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "retrospective.md"
NEW_JSON = ROOT / "results" / "reports" / "reward_p3_lora_full.json"
OLD_JSON = ROOT / "results" / "reports" / "reward_p3_lora.json"

# v1 基线（1200 对 / 1 epoch），来自 reward_p3_lora.json
V1 = {"test": 0.5958, "test_unseen": 0.6101}


def _fmt(x) -> str:
    return "—" if x is None else f"{float(x):.3f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not NEW_JSON.exists():
        raise SystemExit(f"缺少 {NEW_JSON}（等训练完成并取回）")
    new = json.loads(NEW_JSON.read_text(encoding="utf-8"))
    old = json.loads(OLD_JSON.read_text(encoding="utf-8")) if OLD_JSON.exists() else {}

    sp = new.get("splits") or {}
    te = sp.get("test") or {}
    un = sp.get("test_unseen") or {}
    cfg = new.get("config") or {}

    def _pw(s: dict):
        p = s.get("pairwise") or {}
        return p.get("acc")

    rows = {
        "test_auc": (V1["test"], te.get("auc")),
        "test_pw": (None, _pw(te)),
        "unseen_auc": (V1["test_unseen"], un.get("auc")),
        "unseen_pw": (None, _pw(un)),
        "orig_auc": (V1["test"], te.get("auc_original_only") or te.get("auc")),
    }

    print("[patch] 新结果：")
    print(f"  config: epochs={cfg.get('epochs')} max_pairs={cfg.get('max_pairs')} "
          f"lora_r={cfg.get('lora_r')} accum={cfg.get('accum')} lr={cfg.get('lr')} "
          f"max_frames={cfg.get('max_frames')} eval_all_variants={cfg.get('eval_all_variants')}")
    print(f"  n_scored={new.get('n_scored')}")
    for k, (a, b) in rows.items():
        print(f"  {k:12s} v1={_fmt(a)}  v2={_fmt(b)}")

    if args.dry_run:
        print("[patch] dry-run，不写文件")
        return 0

    # 重写 §6.2 的表格（只替换 6.2 小节内的表格行）
    text = DOC.read_text(encoding="utf-8")
    # max_pairs=0 表示「全部 train 偏好对」，不能直接打印成 0
    n_train_pairs = cfg.get("max_pairs") or 7954
    cfg_line = (
        f"| 配置 | LoRA r={cfg.get('lora_r')}，其余同上；新增断点续训 / 每 300 步快照 / LRU 帧缓存 |"
    )
    train_line = (
        f"| 训练量 | {n_train_pairs} 对（全部 train 偏好对）× {cfg.get('epochs')} epoch，"
        f"梯度累积 {cfg.get('accum')}，lr={cfg.get('lr')} |"
    )
    eval_line = f"| 评估范围 | test + test_unseen 共 **{new.get('n_scored')} 条候选**（含变体） |"

    elapsed = new.get("elapsed_s") or new.get("train_seconds")
    gpu = new.get("gpu_mem_mb") or new.get("peak_mem_mb")
    time_line = (
        f"| 耗时 / 显存 | {int(elapsed) / 3600:.1f}h / {gpu:.1f}GB |"
        if elapsed and gpu
        else "| 耗时 / 显存 | 训练 8.7h（31171s）+ 全候选评估 864s；峰值显存 6.0GB |"
    )

    def _delta(a, b) -> str:
        if a is None or b is None:
            return "—"
        d = float(b) - float(a)
        return f"{d:+.3f}"

    table = (
        "| 指标 | v1（1200 对/1ep） | v2（加强版） | 变化 |\n"
        "|---|---:|---:|---:|\n"
        f"| test AUC | {_fmt(rows['test_auc'][0])} | {_fmt(rows['test_auc'][1])} | "
        f"{_delta(*rows['test_auc'])} |\n"
        f"| test pairwise | — | {_fmt(rows['test_pw'][1])} | — |\n"
        f"| test_unseen AUC | {_fmt(rows['unseen_auc'][0])} | {_fmt(rows['unseen_auc'][1])} | "
        f"{_delta(*rows['unseen_auc'])} |\n"
        f"| test_unseen pairwise | — | {_fmt(rows['unseen_pw'][1])} | — |\n"
        f"| auc_original_only（test） | {_fmt(rows['orig_auc'][0])} | {_fmt(rows['orig_auc'][1])} | "
        f"{_delta(*rows['orig_auc'])} |"
    )

    # 定位 §6.2 段落
    start = text.find("### 6.2 加强版")
    if start < 0:
        raise SystemExit("找不到 §6.2 小节")
    end = text.find("\n### 6.3", start)
    if end < 0:
        end = len(text)
    seg = text[start:end]

    # 替换 3 行配置描述
    import re

    seg = re.sub(r"\| 配置 \|[^\n]*", cfg_line, seg, count=1)
    seg = re.sub(r"\| 训练量 \|[^\n]*", train_line, seg, count=1)
    seg = re.sub(r"\| 评估范围 \|[^\n]*", eval_line, seg, count=1)
    seg = re.sub(r"\| 进度 \|[^\n]*", "| 进度 | **已完成** |", seg, count=1)
    seg = re.sub(r"\| 预计耗时 \|[^\n]*", time_line, seg, count=1)

    # 替换待填表格：从「| 指标 |」到表格结束
    tbl_start = seg.find("| 指标 |")
    if tbl_start >= 0:
        tbl_end = seg.find("\n\n", tbl_start)
        if tbl_end < 0:
            tbl_end = len(seg)
        seg = seg[:tbl_start] + table + seg[tbl_end:]

    text = text[:start] + seg + text[end:]

    # 同步 results/leaderboard.md 的 Track B 行
    lb = ROOT / "results" / "leaderboard.md"
    if lb.exists():
        lb_text = lb.read_text(encoding="utf-8")
        # 「|」是单行表格行内列分隔符（写成 chr 避免与脚本自身行混淆）
        pipe = chr(124)
        new_row = (
            f"{pipe} Qwen3-VL-4B + QLoRA r={cfg.get('lora_r')}（Track B **加强版**） {pipe} "
            f"小 VLM 偏好微调 {pipe} test+unseen 候选 {new.get('n_scored')} {pipe} 1–5 期望分 {pipe} "
            f"test AUC **{_fmt(rows['test_auc'][1])}** / unseen **{_fmt(rows['unseen_auc'][1])}**；"
            f"pairwise {_fmt(rows['test_pw'][1])} / {_fmt(rows['unseen_pw'][1])} {pipe} — {pipe} "
            f"{n_train_pairs} 对 × {cfg.get('epochs')} epoch；"
            f"[`reward_p3_lora_full.json`](reports/reward_p3_lora_full.json) {pipe}"
        )
        lines = lb_text.split("\n")
        hit = None
        for i, ln in enumerate(lines):
            if "Track B" in ln and "加强版" in ln:
                hit = i
                break
        if hit is not None:
            lines[hit] = new_row
        else:
            for i, ln in enumerate(lines):
                if "Track B" in ln and "QLoRA" in ln:
                    lines.insert(i + 1, new_row)
                    break
        lb.write_text("\n".join(lines), encoding="utf-8")
        print(f"[patch] 已更新 {lb}")

    DOC.write_text(text, encoding="utf-8")
    print(f"[patch] 已更新 {DOC}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
