"""P1 打分管线：解码 → CPU 指标 → 归一化 / flag → ClipReport。

当前本机（无 torch/CLIP/OCR）可跑：
  T1.1 frame_ssim、T1.2 flow_warp_error、T1.3 temporal_jitter、T1.4 flicker、
  T4.1 sharpness、T4.2 frozen_ratio、T4.3 exposure、T6.1 flow_magnitude；
T2 / T3 / T5 标为 unavailable，待 3090 机器接入 CLIP/DINO/OCR/VLM。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import yaml

from .io import load_frames, probe_video
from .schema import ClipReport, DimensionScore, normalize

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "metrics.yaml"

FLAG_LABELS = {
    "T1.1_frame_ssim": "flicker",
    "T1.2_flow_warp_error": "flicker",
    "T1.3_temporal_jitter": "flicker",
    "T1.4_flicker": "flicker",
    "T2.1_frame_frame_similarity": "subject_drift",
    "T2.2_reference_similarity": "subject_drift",
    "T3.1_clip_i": "semantic_mismatch",
    "T3.2_vlm_rubric": "semantic_mismatch",
    "T4.1_sharpness": "low_quality",
    "T4.2_frozen_ratio": "frozen",
    "T4.3_exposure": "low_quality",
    "T5.1_ocr_cer": "text_error",
}

ACTIONS = {
    "flicker": "换 sampler / 提高步数 / 换模型重生成",
    "subject_drift": "锁定参考图、换 seed、prompt 补充主体描述",
    "semantic_mismatch": "重写 prompt、换模型",
    "text_error": "换文字能力更强的模型、重写 prompt",
    "low_quality": "换模型 / 重试 / 调采样参数",
    "frozen": "换模型 / 换 seed",
    "other": "人工复核",
}

UNAVAILABLE_REASON = (
    "P1 本机仅实现 CPU 像素域指标；T2/T3/T5 需 torch/CLIP/DINO/OCR/VLM（3090 机器上补齐）"
)


def resolve_config(config_path: str | Path | None = None) -> Path:
    if config_path is None:
        return DEFAULT_CONFIG
    p = Path(config_path)
    if p.exists():
        return p
    if (ROOT / p).exists():
        return ROOT / p
    raise FileNotFoundError(f"找不到指标配置文件: {config_path}")


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    cfg = yaml.safe_load(resolve_config(config_path).read_text(encoding="utf-8"))
    return cfg or {}


def _score_dim(
    name: str,
    raw: float | None,
    spec: dict[str, Any],
    *,
    flag: str | None = None,
    details: dict[str, Any] | None = None,
) -> DimensionScore:
    direction = spec.get("direction", "higher_is_better")
    nv = None
    norm = spec.get("norm")
    if raw is not None and norm:
        nv = normalize(float(raw), float(norm[0]), float(norm[1]), direction)
    if flag is None and raw is not None:
        fa, fb = spec.get("flag_above"), spec.get("flag_below")
        label = FLAG_LABELS.get(name, "other")
        if fa is not None and raw > float(fa):
            flag = label
        if fb is not None and raw < float(fb):
            flag = label
    return DimensionScore(
        name=name,
        raw=None if raw is None else round(float(raw), 5),
        normalized=nv,
        flag=flag,
        direction=direction,
        details=details or {},
    )


def score_video(
    video_path: str | Path,
    *,
    prompt: str | None = None,
    config_path: str | Path | None = None,
) -> ClipReport:
    """对单个视频打分，返回 ClipReport（P1：无总分，decision 保持 unknown）。"""
    t0 = time.time()
    cfg = load_config(config_path)
    fs = cfg.get("frame_sampling") or {}
    specs: dict[str, dict] = cfg.get("metrics") or {}
    num_frames = int(fs.get("num_frames", 16))
    max_side = int(fs.get("max_side", 480))
    flow_max_side = int(fs.get("flow_max_side", 240))
    flow_max_pairs = int(fs.get("flow_max_pairs", 8))

    path = Path(video_path)
    if not path.exists() and (ROOT / path).exists():
        path = ROOT / path

    info = probe_video(path)
    frames = load_frames(path, num_frames=num_frames, max_side=max_side)

    dims: dict[str, DimensionScore] = {}

    # ---- T1 时序一致性 ----
    if "T1.1_frame_ssim" in specs:
        from .metrics.temporal import frame_ssim

        dims["T1.1_frame_ssim"] = _score_dim(
            "T1.1_frame_ssim", frame_ssim(frames), specs["T1.1_frame_ssim"],
            details={"frames": int(frames.shape[0])},
        )
    if "T1.3_temporal_jitter" in specs:
        from .metrics.temporal import temporal_jitter

        dims["T1.3_temporal_jitter"] = _score_dim(
            "T1.3_temporal_jitter", temporal_jitter(frames), specs["T1.3_temporal_jitter"]
        )
    if "T1.4_flicker" in specs:
        from .metrics.temporal import flicker

        dims["T1.4_flicker"] = _score_dim("T1.4_flicker", flicker(frames), specs["T1.4_flicker"])

    # ---- 光流（T1.2 + T6.1 共用一次计算）----
    flow_res: dict[str, Any] | None = None
    need_flow = ("T1.2_flow_warp_error" in specs) or ("T6.1_flow_magnitude" in specs)
    if need_flow:
        from .metrics.temporal import flow_analysis

        flow_res = flow_analysis(frames, max_side=flow_max_side, max_pairs=flow_max_pairs)
        if "T1.2_flow_warp_error" in specs:
            dims["T1.2_flow_warp_error"] = _score_dim(
                "T1.2_flow_warp_error", flow_res["flow_warp_error"],
                specs["T1.2_flow_warp_error"], details=flow_res,
            )
        if "T6.1_flow_magnitude" in specs:
            dims["T6.1_flow_magnitude"] = _score_dim(
                "T6.1_flow_magnitude", flow_res["mag_mean"], specs["T6.1_flow_magnitude"],
                details=flow_res,
            )

    # ---- T4 画质 ----
    if "T4.1_sharpness" in specs:
        from .metrics.quality import sharpness

        dims["T4.1_sharpness"] = _score_dim(
            "T4.1_sharpness", sharpness(frames), specs["T4.1_sharpness"]
        )
    if "T4.2_frozen_ratio" in specs:
        from .metrics.quality import frozen_frame_ratio

        dims["T4.2_frozen_ratio"] = _score_dim(
            "T4.2_frozen_ratio", frozen_frame_ratio(frames), specs["T4.2_frozen_ratio"]
        )
    if "T4.3_exposure" in specs:
        from .metrics.quality import exposure_flag, exposure_stats

        ex = exposure_stats(frames)
        dims["T4.3_exposure"] = _score_dim(
            "T4.3_exposure", ex["mean_luma"], specs["T4.3_exposure"],
            flag=exposure_flag(ex), details=ex,
        )

    # ---- 其余维度：本机不可用 ----
    unavailable: dict[str, str] = {}
    for name, spec in specs.items():
        if name in dims:
            continue
        dims[name] = DimensionScore(
            name=name,
            raw=None,
            normalized=None,
            flag="unavailable",
            direction=spec.get("direction", "higher_is_better"),
            details={"reason": UNAVAILABLE_REASON},
        )
        unavailable[name] = UNAVAILABLE_REASON

    actions: list[str] = []
    for d in dims.values():
        act = ACTIONS.get(d.flag or "")
        if act and act not in actions:
            actions.append(act)

    meta: dict[str, Any] = {
        "elapsed_s": round(time.time() - t0, 3),
        "config_version": cfg.get("version"),
        "video": info,
        "frames_used": int(frames.shape[0]),
        "frame_size_hw": [int(frames.shape[1]), int(frames.shape[2])],
        "frame_sampling": {
            "num_frames": num_frames,
            "max_side": max_side,
            "flow_max_side": flow_max_side,
            "flow_max_pairs": flow_max_pairs,
        },
        "models": {"flow": "skimage.registration.optical_flow_tvl1"},
        "unavailable": unavailable,
    }

    return ClipReport(
        video_path=str(video_path),
        prompt=prompt,
        dimensions=dims,
        decision="unknown",
        score=None,
        suggested_actions=actions,
        meta=meta,
    )
