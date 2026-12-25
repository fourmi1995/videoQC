"""P1 打分管线：解码 → 指标 → 归一化 / flag → ClipReport。

CPU 像素域（无需 torch）：T1.1 frame_ssim、T1.2 flow_warp_error、T1.3 temporal_jitter、
  T1.4 flicker、T4.1 sharpness、T4.2 frozen_ratio、T4.3 exposure、T6.1 flow_magnitude；
CLIP（懒加载 torch/transformers；缺依赖或权重时自动降级 unavailable）：
  T2.1 frame_frame_similarity、T2.2 reference_similarity（需 ref_image）、T3.1 clip_i（需 prompt）；
VLM rubric（可选，默认关闭；vlm=True / VIDEOQC_ENABLE_VLM=1 / config vlm_judge.enabled）：
  T3.2 vlm_rubric（默认关闭；帧数/采样数取 configs/metrics.yaml 的 vlm_judge，
    当前默认 8 帧 + 1 采样 + evidence-first，模型默认 Qwen3-VL-8B-Instruct，需 prompt）；
T5.1 ocr_cer（系统 tesseract CLI；仅当 prompt 里能抽出要渲染的文字时适用）；
VideoScore-v1.1（可选，默认关闭；videoscore=True / VIDEOQC_ENABLE_VIDEOSCORE=1 / config videoscore.enabled）：
  meta.videoscore_mean（Mantis-Idefics2 4-bit nf4 + 48 帧）→ v0.8 decision fallback gate。
"""

from __future__ import annotations

import os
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
    "未实现或本机缺少依赖：T3.2 需 VLM、T5.1 需 tesseract、T2/T3.1 需 torch+transformers+CLIP 权重"
)
CLIP_DIMS = (
    "T2.1_frame_frame_similarity",
    "T2.2_reference_similarity",
    "T3.1_clip_i",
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
    ref_image: str | Path | Any | None = None,
    config_path: str | Path | None = None,
    vlm: bool | None = None,
    videoscore: bool | None = None,
    videoscore_mean: float | None = None,
    allow_no_prompt: bool = False,
) -> ClipReport:
    """对单个视频打分，返回 ClipReport（P1：无总分，decision 保持 unknown）。

    allow_no_prompt=True 时，prompt 为空也照跑 VLM（只评画面三维，prompt_alignment 留空）；
    用于 VideoFeedback 中 hotshot 等源数据本身缺 prompt 的样本。
    """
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

    # ---- T2 主体一致性 / T3 语义对齐（CLIP；T2.1 与 T3.1 共用一次图像前向）----
    need_clip = any(k in specs for k in CLIP_DIMS)
    clip_err: str | None = None
    clip_model: str | None = None
    frame_emb = None
    if need_clip:
        try:
            from .metrics import encoders

            frame_emb = encoders.embed_images(frames, feature="clip")
            clip_model = encoders.model_name("clip")
        except Exception as exc:  # noqa: BLE001 - 缺 torch/权重/网络时降级为 unavailable
            clip_err = f"CLIP 特征提取失败: {type(exc).__name__}: {exc}"

    if need_clip and clip_err is None:
        if "T2.1_frame_frame_similarity" in specs:
            from .metrics.identity import frame_frame_similarity

            ff = frame_frame_similarity(frames, feature="clip", embeddings=frame_emb)
            dims["T2.1_frame_frame_similarity"] = _score_dim(
                "T2.1_frame_frame_similarity",
                ff["adj_mean"],
                specs["T2.1_frame_frame_similarity"],
                details=ff,
            )
        if "T2.2_reference_similarity" in specs:
            from .metrics.identity import reference_similarity

            if ref_image is None:
                dims["T2.2_reference_similarity"] = _score_dim(
                    "T2.2_reference_similarity",
                    None,
                    specs["T2.2_reference_similarity"],
                    flag="not_applicable",
                    details={"reason": "未提供 ref_image", "model": clip_model},
                )
            else:
                ref = reference_similarity(frames, ref_image, feature="clip", embeddings=frame_emb)
                dims["T2.2_reference_similarity"] = _score_dim(
                    "T2.2_reference_similarity",
                    ref,
                    specs["T2.2_reference_similarity"],
                    details={"reference": str(ref_image), "model": clip_model},
                )
        if "T3.1_clip_i" in specs:
            from .metrics.semantic import clip_i_details

            if prompt and str(prompt).strip():
                ci = clip_i_details(frames, prompt, embeddings=frame_emb)
                dims["T3.1_clip_i"] = _score_dim(
                    "T3.1_clip_i", ci["mean"], specs["T3.1_clip_i"], details=ci
                )
            else:
                dims["T3.1_clip_i"] = _score_dim(
                    "T3.1_clip_i",
                    None,
                    specs["T3.1_clip_i"],
                    flag="not_applicable",
                    details={"reason": "未提供 prompt", "model": clip_model},
                )

    # ---- T3.2 VLM rubric（可选，默认关闭；避免 CPU 每次加载 8B 模型）----
    vlm_cfg = cfg.get("vlm_judge") or {}
    use_vlm = (
        bool(vlm)
        if vlm is not None
        else (os.environ.get("VIDEOQC_ENABLE_VLM") == "1" or bool(vlm_cfg.get("enabled")))
    )
    vlm_err: str | None = None
    vlm_model: str | None = None
    if "T3.2_vlm_rubric" in specs:
        if not use_vlm:
            vlm_err = (
                "VLM judge 未启用（vlm_judge.enabled=false；"
                "设 VIDEOQC_ENABLE_VLM=1 或 score_video(vlm=True) 开启）"
            )
        elif not (prompt and str(prompt).strip()) and not allow_no_prompt:
            dims["T3.2_vlm_rubric"] = _score_dim(
                "T3.2_vlm_rubric",
                None,
                specs["T3.2_vlm_rubric"],
                flag="not_applicable",
                details={"reason": "未提供 prompt"},
            )
        else:
            try:
                from .judge.vlm_judge import score_frames

                mnt = vlm_cfg.get("max_new_tokens")
                vres = score_frames(
                    frames,
                    str(prompt),
                    model=vlm_cfg.get("model"),
                    n_samples=int(vlm_cfg.get("n_samples", 3)),
                    max_frames=int(vlm_cfg.get("max_frames", 12)),
                    max_new_tokens=int(mnt) if mnt else None,
                    evidence_first=bool(vlm_cfg.get("evidence_first", True)),
                )
                vlm_model = vres.get("model")
                raw = (vres.get("scores") or {}).get("prompt_alignment")
                if raw is None:
                    raw = vres.get("mean_score")
                dims["T3.2_vlm_rubric"] = _score_dim(
                    "T3.2_vlm_rubric", raw, specs["T3.2_vlm_rubric"], details=vres
                )
            except Exception as exc:  # noqa: BLE001 - 缺依赖/显存不足时降级
                vlm_err = f"VLM judge 失败: {type(exc).__name__}: {exc}"

    # ---- T5.1 文字渲染 OCR CER（仅当 prompt 里能抽出期望文字时适用）----
    if "T5.1_ocr_cer" in specs:
        from .metrics.text import extract_expected_text, ocr_cer

        expected = extract_expected_text(prompt) if (prompt and str(prompt).strip()) else None
        if expected is None:
            dims["T5.1_ocr_cer"] = _score_dim(
                "T5.1_ocr_cer",
                None,
                specs["T5.1_ocr_cer"],
                flag="not_applicable",
                details={"reason": "prompt 中未给出要渲染的文字", "applicable_when": "prompt_contains_text"},
            )
        else:
            try:
                ocr_cfg = cfg.get("ocr") or {}
                ocr = ocr_cer(
                    frames,
                    expected,
                    lang=str(ocr_cfg.get("lang", "eng")),
                    psm=int(ocr_cfg.get("psm", 6)),
                    upscale=int(ocr_cfg.get("upscale", 2)),
                )
                dims["T5.1_ocr_cer"] = _score_dim(
                    "T5.1_ocr_cer", ocr["cer"], specs["T5.1_ocr_cer"], details=ocr
                )
            except Exception as exc:  # noqa: BLE001 - 缺 tesseract 等时降级
                dims["T5.1_ocr_cer"] = _score_dim(
                    "T5.1_ocr_cer",
                    None,
                    specs["T5.1_ocr_cer"],
                    flag="unavailable",
                    details={"reason": f"OCR 失败: {type(exc).__name__}: {exc}"},
                )

    # ---- VideoScore-v1.1（可选，默认关闭；需 CUDA GPU + mantis 权重）----
    # 只在调用方未显式传入 videoscore_mean 时现算；分数用于 v0.8 fallback gate。
    vs_cfg = cfg.get("videoscore") or {}
    use_vs = (
        bool(videoscore)
        if videoscore is not None
        else (os.environ.get("VIDEOQC_ENABLE_VIDEOSCORE") == "1" or bool(vs_cfg.get("enabled")))
    )
    vs_err: str | None = None
    vs_info: dict[str, Any] | None = None
    if use_vs and videoscore_mean is None:
        try:
            from .judge.videoscore import score_videoscore

            vs_info = score_videoscore(
                str(path),
                str(prompt or ""),
                model_dir=vs_cfg.get("model_dir"),
                max_frames=int(vs_cfg.get("max_frames", 48)),
            )
            videoscore_mean = vs_info.get("mean")
        except Exception as exc:  # noqa: BLE001 - 缺 GPU/依赖/权重时降级
            vs_err = f"VideoScore 失败: {type(exc).__name__}: {exc}"

    # ---- 其余维度：本机不可用 ----
    unavailable: dict[str, str] = {}
    for name, spec in specs.items():
        if name in dims:
            continue
        reason = clip_err if (clip_err and name in CLIP_DIMS) else UNAVAILABLE_REASON
        if name == "T3.2_vlm_rubric" and vlm_err:
            reason = vlm_err
        dims[name] = DimensionScore(
            name=name,
            raw=None,
            normalized=None,
            flag="unavailable",
            direction=spec.get("direction", "higher_is_better"),
            details={"reason": reason},
        )
        unavailable[name] = reason

    # ---- Decision / weighted score (v0.6, t12_profile 60 clips 校准) ----
    from .schema import weighted_total

    hw = cfg.get("heuristic_weights") or {}
    dec_cfg = cfg.get("decision") or {}
    accept_t = float(dec_cfg.get("accept_threshold") or 0.70)
    retry_t = float(dec_cfg.get("retry_threshold") or 0.40)

    score = weighted_total(dims, hw) if hw else None
    if score is None:
        decision = "unknown"
    elif score >= accept_t:
        decision = "accept"
    elif score >= retry_t:
        decision = "retry"
    else:
        decision = "reject"

    actions: list[str] = []
    for d in dims.values():
        act = ACTIONS.get(d.flag or "")
        if act and act not in actions:
            actions.append(act)

    # ---- v0.7: 语义短路规则 ----
    # T1.2 主导权重下, 静态稳定画面 + 语义崩 (T3.1_clip_i_norm 极低) 会被误 accept
    # 例: vf_test_3003801 hs=7 vs=1.96, T1.2=0.875 但 T3.1=0.000 → v0.6 accept 0.87
    sf_dim = dec_cfg.get("semantic_floor_dim")
    sf_thr = dec_cfg.get("semantic_floor_threshold")
    sf_dec = dec_cfg.get("semantic_floor_decision", "reject")
    if sf_dim and sf_thr is not None and score is not None:
        sf_d = dims.get(sf_dim)
        sf_norm = sf_d.normalized if sf_d else None
        if sf_norm is not None and sf_norm < float(sf_thr):
            decision = sf_dec
            actions.append(
                f"语义短路: {sf_dim} norm={sf_norm:.3f} < {sf_thr} → 强制 {sf_dec}"
            )

    meta: dict[str, Any] = {
        "elapsed_s": round(time.time() - t0, 3),
        "config_version": cfg.get("version"),
        "decision_thresholds": {"accept": accept_t, "retry": retry_t},
        "video": info,
        "frames_used": int(frames.shape[0]),
        "frame_size_hw": [int(frames.shape[1]), int(frames.shape[2])],
        "frame_sampling": {
            "num_frames": num_frames,
            "max_side": max_side,
            "flow_max_side": flow_max_side,
            "flow_max_pairs": flow_max_pairs,
        },
        "models": {
            "flow": "skimage.registration.optical_flow_tvl1",
            "clip": clip_model if clip_err is None else None,
            "vlm": vlm_model,
        },
        "videoscore_mean": videoscore_mean,
        "videoscore": vs_info if vs_info is not None else ({"error": vs_err} if vs_err else None),
        "unavailable": unavailable,
    }

    # ---- v0.8: VideoScore fallback gate ----
    # VideoScore ρ=+0.815 远高于 P1 任何单一指标, 用它纠正 P1 decision:
    #   P1 accept 但 VS mean ≤ 1.967 → 降级 retry (VS 判 bad 但 P1 放过)
    #   P1 reject 但 VS mean ≥ 2.474 → 升级 retry (VS 判 good 但 P1 误杀)
    # 阈值来自 calibration_pack_v1 (30/70 分位)。VS mean 由外部回填到 meta.videoscore_mean。
    vs_mean = meta.get("videoscore_mean")
    vs_bad = float(dec_cfg.get("videoscore_bad_threshold", 1.967))
    vs_good = float(dec_cfg.get("videoscore_good_threshold", 2.474))
    if vs_mean is not None:
        if decision == "accept" and vs_mean <= vs_bad:
            decision = "retry"
            actions.append(f"VideoScore fallback: VS={vs_mean:.2f} ≤ {vs_bad} → accept→retry")
        elif decision == "reject" and vs_mean >= vs_good:
            decision = "retry"
            actions.append(f"VideoScore fallback: VS={vs_mean:.2f} ≥ {vs_good} → reject→retry")

    return ClipReport(
        video_path=str(video_path),
        prompt=prompt,
        dimensions=dims,
        decision=decision,
        score=score,
        suggested_actions=actions,
        meta=meta,
    )
