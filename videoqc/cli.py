"""VideoQC 命令行入口。

当前处于 P0 骨架阶段：
  - `videoqc --version` / `python -m videoqc --version`
  - `videoqc --list-metrics`：列出 docs/metric_definitions.md 中的指标与实现状态
  - `videoqc score <video>`：P1 指标层实现后可用（当前返回 2 并提示 TODO）
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from . import __version__

# 与 docs/metric_definitions.md §2 的维度总览一一对应；status: todo / done
METRICS: list[tuple[str, str, str, str]] = [
    ("T1.1", "frame_ssim", "时序一致性：相邻帧 SSIM 均值", "todo"),
    ("T1.2", "flow_warp_error", "时序一致性：光流 warp 误差", "todo"),
    ("T1.3", "temporal_jitter", "时序一致性：相邻帧像素差均值", "done"),
    ("T1.4", "flicker", "时序一致性：亮度闪烁", "todo"),
    ("T2.1", "frame_frame_similarity", "主体一致性：帧间 CLIP/DINO 相似度", "todo"),
    ("T2.2", "reference_similarity", "主体一致性：与参考图相似度", "todo"),
    ("T3.1", "clip_i", "语义对齐：CLIP-I（帧 vs prompt）", "todo"),
    ("T4.1", "sharpness", "画质：清晰度（Laplacian 方差）", "todo"),
    ("T4.2", "frozen_ratio", "画质：冻结帧比例", "todo"),
    ("T4.3", "exposure", "画质：亮度/过曝欠曝", "todo"),
    ("T5.1", "ocr_cer", "文字渲染：OCR CER/WER（可选）", "todo"),
    ("T6.1", "flow_magnitude", "运动统计：光流模长（仅特征）", "todo"),
]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="videoqc",
        description="VideoQC: 视频生成质量评分与偏好奖励模型（本地、低 API）",
    )
    p.add_argument("--version", action="version", version=f"videoqc {__version__}")
    p.add_argument(
        "--list-metrics",
        action="store_true",
        help="列出指标定义与实现状态（对应 docs/metric_definitions.md）",
    )
    sub = p.add_subparsers(dest="command")

    score_p = sub.add_parser("score", help="给视频打分（P1 实现后可用）")
    score_p.add_argument("video", help="视频文件路径")
    score_p.add_argument("--prompt", default=None, help="对应的生成 prompt（可选）")
    score_p.add_argument("--config", default="configs/metrics.yaml", help="指标配置文件")
    score_p.add_argument("--json", dest="json_out", default=None, help="输出 JSON 路径")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_metrics:
        print(f"videoqc {__version__} — metrics ({len(METRICS)})")
        print(f"{'ID':<6} {'name':<24} {'status':<6} description")
        for mid, name, desc, status in METRICS:
            print(f"{mid:<6} {name:<24} {status:<6} {desc}")
        print("\n定义见 docs/metric_definitions.md；实现计划见 VideoQC_项目执行方案.md P1。")
        return 0

    if args.command == "score":
        print(
            f"[videoqc] 骨架阶段：P1 指标层尚未实现（输入: {args.video}）。\n"
            "          请先完成 P0（docs/metric_definitions.md）并迁移 EdgeDiff 指标。",
            file=sys.stderr,
        )
        return 2

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
