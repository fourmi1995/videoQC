"""VideoQC 命令行入口。

  - `videoqc --version` / `python -m videoqc --version`
  - `videoqc --list-metrics`：列出 docs/metric_definitions.md 中的指标与实现状态
  - `videoqc score <video> [--prompt ...] [--vlm] [--json ...]`：P1 打分（T2/T3 需 torch+transformers+CLIP；--vlm 启用 T3.2）
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from . import __version__

# 与 docs/metric_definitions.md §2 的维度总览一一对应；status: todo / done
METRICS: list[tuple[str, str, str, str]] = [
    ("T1.1", "frame_ssim", "时序一致性：相邻帧 SSIM 均值", "done"),
    ("T1.2", "flow_warp_error", "时序一致性：光流 warp 误差", "done"),
    ("T1.3", "temporal_jitter", "时序一致性：相邻帧像素差均值", "done"),
    ("T1.4", "flicker", "时序一致性：亮度闪烁", "done"),
    ("T2.1", "frame_frame_similarity", "主体一致性：帧间 CLIP/DINO 相似度", "done"),
    ("T2.2", "reference_similarity", "主体一致性：与参考图相似度（需 ref_image）", "done"),
    ("T3.1", "clip_i", "语义对齐：CLIP-I（帧 vs prompt）", "done"),
    ("T3.2", "vlm_rubric", "语义对齐：Qwen3-VL-8B rubric/语义检测（默认关闭，需 prompt，--vlm 启用）", "done"),
    ("T4.1", "sharpness", "画质：清晰度（Laplacian 方差）", "done"),
    ("T4.2", "frozen_ratio", "画质：冻结帧比例", "done"),
    ("T4.3", "exposure", "画质：亮度/过曝欠曝", "done"),
    ("T5.1", "ocr_cer", "文字渲染：OCR CER/WER（可选）", "todo"),
    ("T6.1", "flow_magnitude", "运动统计：光流模长（仅特征）", "done"),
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

    score_p = sub.add_parser("score", help="给视频打分")
    score_p.add_argument("video", help="视频文件路径")
    score_p.add_argument("--prompt", default=None, help="对应的生成 prompt（可选）")
    score_p.add_argument("--config", default="configs/metrics.yaml", help="指标配置文件")
    score_p.add_argument("--vlm", action="store_true", help="启用 T3.2 VLM 语义/rubric 打分（默认 Qwen3-VL-8B，需 GPU/权重）")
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
        import json
        from pathlib import Path

        from .pipeline import score_video

        video = Path(args.video)
        if not video.exists():
            print(f"[videoqc] 文件不存在: {video}", file=sys.stderr)
            return 1
        try:
            report = score_video(
                video,
                prompt=args.prompt,
                config_path=args.config,
                vlm=True if args.vlm else None,
            )
        except Exception as e:  # noqa: BLE001
            print(f"[videoqc] 打分失败: {type(e).__name__}: {e}", file=sys.stderr)
            return 1
        data = report.to_dict()
        if args.json_out:
            out = Path(args.json_out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        meta = data["meta"]
        print(f"[videoqc] {video}  frames={meta['frames_used']}  elapsed={meta['elapsed_s']}s")
        for name, d in data["dimensions"].items():
            raw_s = "-" if d["raw"] is None else f"{d['raw']:.4g}"
            nv_s = "-" if d["normalized"] is None else f"{d['normalized']:.3f}"
            flag = d["flag"] or ""
            print(f"  {name:<30} raw={raw_s:<10} norm={nv_s:<6} {flag}")
        if data["suggested_actions"]:
            print("  suggested: " + "；".join(data["suggested_actions"]))
        if args.json_out:
            print(f"  json -> {args.json_out}")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
