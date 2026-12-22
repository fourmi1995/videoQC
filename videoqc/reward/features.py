"""从 ClipReport（或等价 dict）提取 reward 模型输入特征（P3-1）。

设计原则：
  - 只取 `normalized`（0–1，越大越好）、原始 `raw`、少量数值型 `details` 与 meta 统计；
  - 每条 clip 的 P1 报告在特征里用「维度短名」做前缀（如 `T1.2_norm`），便于消融按组筛选；
  - 缺失特征不填 0（由下游按训练集统计量填充/NaN 处理），避免「缺省=最好/最差」的隐式偏置；
  - prompt 特征只依赖文本，CPU 可算；视频元信息（时长/帧数/分辨率）来自 meta.video。

特征分组（用于 P3 消融）：
  - pixel：T1 时序 / T4 画质 / T6 运动 + 视频元信息 + prompt 特征
  - clip ：T2.1 帧间 CLIP 相似度 + T3.1 CLIP-I
  - vlm  ：T3.2 Qwen-VL rubric 各维分数（需 GPU，仅原片有）
  - vs   ：VideoScore-v1.1 5 维 + mean（需 GPU，仅原片有）
"""

from __future__ import annotations

from typing import Any, Iterable

# 维度短名（报告里的 key 以 `T1.2_...` 开头，取 `T1.2` 作为前缀）
_DIMS: dict[str, str] = {
    "T1.1_frame_ssim": "T1.1",
    "T1.2_flow_warp_error": "T1.2",
    "T1.3_temporal_jitter": "T1.3",
    "T1.4_flicker": "T1.4",
    "T2.1_frame_frame_similarity": "T2.1",
    "T2.2_reference_similarity": "T2.2",
    "T3.1_clip_i": "T3.1",
    "T3.2_vlm_rubric": "T3.2",
    "T4.1_sharpness": "T4.1",
    "T4.2_frozen_ratio": "T4.2",
    "T4.3_exposure": "T4.3",
    "T5.1_ocr_cer": "T5.1",
    "T6.1_flow_magnitude": "T6.1",
}

# 每个维度要摊平的 details 数值字段（白名单）
_DETAIL_KEYS: dict[str, tuple[str, ...]] = {
    "T1.2": ("mag_mean", "mag_std", "static_ratio"),
    "T2.1": ("adj_min", "adj_std", "all_min", "all_std"),
    "T3.1": ("min", "max", "std"),
    "T4.3": ("dark_ratio", "bright_ratio"),
    "T6.1": ("mag_mean", "mag_std", "static_ratio"),
}

# T3.2 VLM rubric 四维（text_rendering 多数为 null，不纳入）
_VLM_KEYS: tuple[str, ...] = (
    "prompt_alignment",
    "subject_consistency",
    "temporal_quality",
    "artifact_level",
)

_VS_KEYS: tuple[str, ...] = ("VQ", "TC", "DD", "TVA", "FC")

_PROMPT_TEXT_HINTS: tuple[str, ...] = (
    "text", "sign", "word", "letter", "title", "logo", "caption",
    "writing", "says", "quote", "slogan", "banner", "label",
)
_PROMPT_MOTION_HINTS: tuple[str, ...] = (
    "running", "walking", "moving", "flying", "dancing", "driving", "sailing",
    "rotating", "spinning", "jumping", "swimming", "exploding", "falling",
    "rising", "flowing", "revolving", "riding", "playing", "fighting",
    "singing", "cooking", "pouring", "raining", "snowing", "blowing", "turning",
    "shaking", "waving", "laughing", "eating", "cutting", "racing", "traveling",
    "changing", "sliding", "rolling",
)
_PROMPT_HUMAN_HINTS: tuple[str, ...] = (
    "man", "woman", "person", "people", "girl", "boy", "child", "children",
    "baby", "guy", "lady", "character", "model", "human", "soldier", "doctor",
    "chef", "dancer", "singer", "astronaut", "robot", "people's", "couple",
    "dog", "cat", "bird", "elephant", "horse", "animal",
)

# 分组 → 特征名前缀/键集合的映射在 `group_of` 中统一判定
_FEATURE_GROUPS: tuple[str, ...] = ("pixel", "clip", "vlm", "vs")


def _num(x: Any) -> float | None:
    try:
        if x is None:
            return None
        v = float(x)
        return v if v == v and abs(v) != float("inf") else None
    except (TypeError, ValueError):
        return None


def _prompt_features(prompt: str | None) -> dict[str, float]:
    text = str(prompt or "").strip()
    low = text.lower()
    tokens = low.split()
    words = ["".join(ch for ch in tok if ch.isalnum()) for tok in tokens]
    return {
        "prompt_len": float(len(text)),
        "prompt_words": float(len(words)),
        "prompt_avg_word_len": float(sum(len(w) for w in words) / len(words)) if words else 0.0,
        "prompt_has_digit": float(any(ch.isdigit() for ch in text)),
        "prompt_has_text_hint": float(any(h in low for h in _PROMPT_TEXT_HINTS)),
        "prompt_has_motion_hint": float(any(h in low for h in _PROMPT_MOTION_HINTS)),
        "prompt_has_human_hint": float(any(h in low for h in _PROMPT_HUMAN_HINTS)),
    }


def extract_features(report: dict[str, Any], prompt: str | None = None) -> dict[str, float]:
    """把 ClipReport（或等价 dict）摊平为 float 特征字典（缺失特征直接不出现在字典里）。

    参数：
      - report：`ClipReport.to_dict()` 或同结构 dict；
      - prompt：可选覆盖（默认取 report["prompt"]；报告里没有 prompt 时可传入）。
    """
    feats: dict[str, float] = {}
    dims = report.get("dimensions") or {}
    meta = report.get("meta") or {}

    for full_name, short in _DIMS.items():
        d = dims.get(full_name)
        if not isinstance(d, dict):
            continue
        raw = _num(d.get("raw"))
        norm = _num(d.get("normalized"))
        if raw is not None:
            feats[f"{short}_raw"] = raw
        if norm is not None:
            feats[f"{short}_norm"] = norm
        details = d.get("details") or {}
        for dk in _DETAIL_KEYS.get(short, ()):
            v = _num(details.get(dk))
            if v is not None:
                feats[f"{short}_{dk}"] = v
        if short == "T3.2":
            scores = details.get("scores") or {}
            for vk in _VLM_KEYS:
                v = _num(scores.get(vk))
                if v is not None:
                    feats[f"T3.2_{vk}"] = v

    # VideoScore-v1.1（meta.videoscore.scores 或 顶层 videoscore）
    vs = (meta.get("videoscore") or {}).get("scores") or report.get("videoscore_scores") or {}
    for vk in _VS_KEYS:
        v = _num(vs.get(vk))
        if v is not None:
            feats[f"VS_{vk}"] = v
    vs_mean = _num(meta.get("videoscore_mean"))
    if vs_mean is None:
        vs_mean = _num(report.get("videoscore_mean"))
    if vs_mean is not None:
        feats["VS_mean"] = vs_mean

    # 视频元信息（来自 probe_video，推理时可用）
    # 注意：width/height/frame_size_hw 不纳入——降质变体经 ffmpeg 重编码后分辨率会被 480 上限截断，
    # 该字段会泄漏「是否原片」；只保留与内容相关、且变体侧同样真实变化的时长/帧数/fps。
    video = meta.get("video") or {}
    for mk in ("fps", "duration_s", "nb_frames"):
        v = _num(video.get(mk))
        if v is not None:
            feats[f"vid_{mk}"] = v
    for mk in ("frames_used",):
        v = _num(meta.get(mk))
        if v is not None:
            feats[f"vid_{mk}"] = v

    # prompt 特征
    p = prompt if prompt is not None else report.get("prompt")
    feats.update(_prompt_features(p))
    return feats


def group_of(feature_name: str) -> str:
    """返回特征所属组：pixel / clip / vlm / vs。"""
    if feature_name.startswith(("T2.1_", "T3.1_", "T2.2_")):
        return "clip"
    if feature_name.startswith("T3.2_") or feature_name.startswith("vlm_"):
        return "vlm"
    if feature_name.startswith("VS_"):
        return "vs"
    return "pixel"


def select_features(features: dict[str, float], groups: Iterable[str]) -> dict[str, float]:
    """按分组筛选特征（保持原字典内容，仅保留 group ∈ groups 的键）。"""
    allow = set(groups)
    return {k: v for k, v in features.items() if group_of(k) in allow}


def canonical_feature_names(groups: Iterable[str] | None = None) -> list[str]:
    """固定顺序的候选特征名全集（训练/推理列对齐用；未出现的特征由下游填 NaN）。"""
    names: list[str] = []
    for short in sorted(_DIMS.values()):
        names += [f"{short}_raw", f"{short}_norm"]
        names += [f"{short}_{dk}" for dk in _DETAIL_KEYS.get(short, ())]
        if short == "T3.2":
            names += [f"T3.2_{vk}" for vk in _VLM_KEYS]
    names += [f"VS_{vk}" for vk in _VS_KEYS] + ["VS_mean"]
    names += ["vid_fps", "vid_duration_s", "vid_nb_frames", "vid_frames_used"]
    names += [
        "prompt_len", "prompt_words", "prompt_avg_word_len", "prompt_has_digit",
        "prompt_has_text_hint", "prompt_has_motion_hint", "prompt_has_human_hint",
    ]
    if groups is not None:
        allow = set(groups)
        names = [n for n in names if group_of(n) in allow]
    return names


__all__ = [
    "extract_features",
    "group_of",
    "select_features",
    "canonical_feature_names",
    "FEATURE_GROUPS",
]

# 供外部引用的分组元组（保持名字稳定）
FEATURE_GROUPS = _FEATURE_GROUPS
