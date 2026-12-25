"""本地 Qwen-VL judge（P1 T3.2 / P2 teacher 标注共用）。

本函数签名默认值（n_samples=3 / max_frames=12）是库层保守默认；
主评估脚本的实际口径由 `configs/metrics.yaml` 的 `vlm_judge` 覆盖（当前 8 帧 + 1 采样）。
模型：Qwen3-VL-8B-Instruct 4-bit（bitsandbytes nf4），可用 `VIDEOQC_VLM_MODEL` 覆盖；
语义检测口径：`prompt_alignment <= 2` → `semantic_mismatch`（dev10 union P/R/F1=1.0/1.0/1.0，n=10，待扩标复核）。
12GB 约束：4-bit nf4；仍兼容 Qwen2.5-VL-3B（显式传 model 或改配置）。
模型路径优先级：参数 `model` > 环境变量 `VIDEOQC_VLM_MODEL` > 默认 `Qwen/Qwen3-VL-8B-Instruct`。
返回 `{"scores": {...}, "mean_score", "failure_labels": [...], "rationale", "model", ...}`。
细节见 VideoQC_项目执行方案.md §0.5 与 docs/annotation_guide.md。
"""

from __future__ import annotations

import json
import os
import re
import statistics
import time
from collections import Counter
from typing import Any

from .rubric import FAILURE_LABELS, RUBRIC

DEFAULT_VLM_MODEL = "Qwen/Qwen3-VL-8B-Instruct"

_CACHE: dict[str, dict[str, Any]] = {}


def _model_name(model: str | None = None) -> str:
    return model or os.environ.get("VIDEOQC_VLM_MODEL") or DEFAULT_VLM_MODEL


def _load_model(model_name: str) -> dict[str, Any]:
    """懒加载 Qwen2.5-VL / Qwen3-VL；有 CUDA 时用 4-bit nf4 量化并缓存。"""
    if model_name in _CACHE:
        return _CACHE[model_name]

    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig

    model_type = ""
    cfg_path = os.path.join(model_name, "config.json")
    if os.path.isdir(model_name) and os.path.exists(cfg_path):
        try:
            with open(cfg_path, encoding="utf-8") as f:
                model_type = str(json.load(f).get("model_type", ""))
        except Exception:  # noqa: BLE001
            model_type = ""
    is_qwen3 = "qwen3" in model_type.lower() or "qwen3-vl" in model_name.lower()
    if is_qwen3:
        from transformers import Qwen3VLForConditionalGeneration as ModelCls
    else:
        from transformers import Qwen2_5_VLForConditionalGeneration as ModelCls

    use_cuda = torch.cuda.is_available()
    kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16 if use_cuda else torch.float32}
    if use_cuda:
        try:
            import bitsandbytes  # noqa: F401

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        except Exception:  # noqa: BLE001 - 无 bitsandbytes 时退回 bf16 全精度
            pass
    if use_cuda:
        kwargs["device_map"] = "auto"
    if is_qwen3 and not use_cuda:
        kwargs.pop("device_map", None)
    if is_qwen3:
        # transformers 5.x 默认会从 HF Hub 解析 kernels-community/activation（内网/离线会 SSL 失败）
        kwargs["use_kernels"] = False

    processor = AutoProcessor.from_pretrained(model_name)
    model = ModelCls.from_pretrained(model_name, **kwargs)
    model.eval()
    tok = {
        "model": model,
        "processor": processor,
        "device": next(model.parameters()).device,
        "name": model_name,
    }
    _CACHE[model_name] = tok
    return tok


def _to_pil(frame):
    from PIL import Image

    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    return Image.fromarray(frame).convert("RGB")


def _select_frames(frames, max_frames: int) -> list:
    """从抽帧序列里均匀选最多 max_frames 帧并转 PIL。"""
    arr = list(frames)
    n = len(arr)
    if n == 0:
        return []
    if max_frames <= 0 or n <= max_frames:
        picked = arr
    elif max_frames == 1:
        picked = [arr[0]]
    else:
        idx = sorted({round(j * (n - 1) / (max_frames - 1)) for j in range(max_frames)})
        picked = [arr[i] for i in idx]
    return [_to_pil(x) for x in picked]


def _rubric_text(rubric: dict[str, dict]) -> str:
    lines: list[str] = []
    for key, item in rubric.items():
        anchors = item.get("anchors") or {}
        anchor_s = "；".join(f"{k}={v}" for k, v in sorted(anchors.items()))
        lines.append(f"- {key}: {item.get('question', '')}（1-5 分；{anchor_s}）")
    return "\n".join(lines)


def build_prompt(
    prompt: str,
    n_frames: int,
    rubric: dict[str, dict] | None = None,
    *,
    evidence_first: bool = False,
) -> str:
    """拼出 rubric 打分指令（纯文本部分，便于单测）。

    prompt 为空时（如 VideoFeedback 中 hotshot 部分样本源数据即无 prompt），
    改为「只评画面质量」口径：去掉 prompt 对齐项与语义错配要求，其余维度照常打。
    """
    rubric = rubric or RUBRIC
    has_prompt = bool(prompt and str(prompt).strip())
    if not has_prompt:
        rubric = {k: v for k, v in rubric.items() if k != "prompt_alignment"}
    # 无 prompt 时无法判断语义错配，标签集合里也去掉 semantic_mismatch，避免诱导模型乱标
    labels = ", ".join(l for l in FAILURE_LABELS if has_prompt or l != "semantic_mismatch")
    # 输出格式示例按是否有 prompt 动态生成，避免无 prompt 时诱导模型给 prompt_alignment
    fmt_scores = (
        '"scores": {"prompt_alignment": 1, "subject_consistency": 1, "temporal_quality": 1, '
        '"text_rendering": null, "artifact_level": 1}'
        if has_prompt
        else '"scores": {"subject_consistency": 1, "temporal_quality": 1, '
        '"text_rendering": null, "artifact_level": 1}'
    )
    if has_prompt:
        head = (
            f"你是严谨的视频生成质量评审员。下面按时间顺序给出同一段视频均匀抽取的 {n_frames} 帧画面。\n"
            f"目标 prompt：「{prompt}」\n\n"
        )
    else:
        head = (
            f"你是严谨的视频生成质量评审员。下面按时间顺序给出同一段视频均匀抽取的 {n_frames} 帧画面。\n"
            "本样本**没有提供目标 prompt**，因此不评 prompt 对齐，只评画面自身质量。\n\n"
        )
    if evidence_first:
        prompt_line = (
            "   - prompt: 画面里出现了 prompt 中的哪些主体和动作？哪些明显缺失或做了别的动作？\n"
            if has_prompt
            else "   - prompt: （本样本无 prompt，此条写「不适用」）\n"
        )
        label_rule = (
            "   只有证据支持时才标；prompt 中要求的动作/主体缺失→semantic_mismatch；主体外观不一致/变形→subject_drift。\n"
            if has_prompt
            else "   只有证据支持时才标；主体外观不一致/变形→subject_drift。\n"
        )
        return (
            head
            + "请严格按「先证据、后打分」执行，不要凭整体印象直接给分：\n"
            "1) evidence 字段先写下你在画面中**实际看到**的具体证据（人物/物体/动作/场景/文字/帧间变化），"
            "每条不超过40字，不得写“符合/不符合/正常”这类空话：\n"
            + prompt_line
            + "   - subject: 首帧、中间帧、末帧的主体（人脸/身体/服装/物体结构）是否一致？具体哪里变了？\n"
            "   - temporal: 帧间是否闪烁、抖动、突然跳变或冻结？\n"
            "   - artifact: 是否有伪影、畸形、文字乱码？\n"
            "2) 对照 evidence 再给以下 rubric 逐项打 1–5 分（整数，可按证据给 2/3/4，不要默认全 1 或全 5）：\n"
            f"{_rubric_text(rubric)}\n\n"
            f"3) failure_labels 只能从以下集合中选择（可多选；没有明显问题为空数组）：{labels}。\n"
            + label_rule
            + "只输出一个 JSON 对象，不要 markdown 代码块或多余文字，格式：\n"
            '{"evidence": {"prompt": "...", "subject": "...", "temporal": "...", "artifact": "..."}, '
            + fmt_scores
            + ', "failure_labels": [], "rationale": "不超过80字中文理由"}'
        )
    prompt_check = (
        "特别核对 prompt 中的主体、动作、场景是否真的出现（若动作/主体缺失，prompt_alignment ≤2 并标 semantic_mismatch）；\n"
        if has_prompt
        else "本样本无 prompt，不评 prompt_alignment、不标 semantic_mismatch；\n"
    )
    return (
        head
        + "请对以下 rubric 逐项打 1–5 分（整数）：\n"
        f"{_rubric_text(rubric)}\n\n"
        f"失败标签只能从以下集合中选择（可多选；没有明显问题则为空数组）：{labels}。\n"
        "打分要求：各维度独立给 1–5 的整数，可按实际证据给 2/3/4，不要默认全 1 或全 5；\n"
        + prompt_check
        + "比较首帧、中间帧与末帧的主体外观是否一致（若变形/换脸/结构变化，subject_consistency ≤2 并标 subject_drift）；\n"
        "只输出一个 JSON 对象，不要 markdown 代码块或多余文字，格式：\n"
        "{"
        + fmt_scores
        + ', "failure_labels": [], "rationale": "不超过80字中文理由"}'
    )


def _normalize_payload(payload: dict, rubric: dict[str, dict]) -> dict:
    raw_scores = payload.get("scores") if isinstance(payload, dict) else None
    scores: dict[str, float] = {}
    if isinstance(raw_scores, dict):
        for key, val in raw_scores.items():
            if key not in rubric:
                continue
            if val is None:
                continue
            if isinstance(val, bool):
                continue
            try:
                num = float(val)
            except (TypeError, ValueError):
                continue
            if num != num:  # NaN
                continue
            scores[key] = round(min(5.0, max(1.0, num)), 2)
    raw_labels = payload.get("failure_labels") if isinstance(payload, dict) else None
    if isinstance(raw_labels, str):
        raw_labels = [x.strip() for x in re.split(r"[,，、\s]+", raw_labels) if x.strip()]
    labels: list[str] = []
    if isinstance(raw_labels, list):
        for x in raw_labels:
            s = str(x).strip().lower()
            if s in FAILURE_LABELS and s not in labels:
                labels.append(s)
    rationale = payload.get("rationale") if isinstance(payload, dict) else ""
    raw_evidence = payload.get("evidence") if isinstance(payload, dict) else None
    evidence: dict[str, str] = {}
    if isinstance(raw_evidence, dict):
        for k, v in raw_evidence.items():
            if isinstance(v, (str, int, float)):
                evidence[str(k)] = str(v).strip()[:240]
    elif isinstance(raw_evidence, str):
        evidence = {"text": raw_evidence.strip()[:500]}
    return {
        "scores": scores,
        "failure_labels": labels,
        "rationale": str(rationale or "").strip()[:300],
        "evidence": evidence,
    }


def parse_judge_output(text: str, rubric: dict[str, dict] | None = None) -> dict:
    """从模型输出中提取并校验 JSON；解析失败返回 parse_ok=False 与 raw_output。"""
    rubric = rubric or RUBRIC
    cleaned = re.sub(r"```(?:json)?", "", str(text or "")).strip()
    decoder = json.JSONDecoder()
    candidates: list[dict] = []
    pos = 0
    while pos < len(cleaned):
        start = cleaned.find("{", pos)
        if start < 0:
            break
        try:
            obj, end = decoder.raw_decode(cleaned[start:])
        except json.JSONDecodeError:
            pos = start + 1
            continue
        if isinstance(obj, dict):
            candidates.append(obj)
        pos = start + max(1, end)

    chosen: dict | None = None
    for obj in candidates:
        if "scores" in obj or "failure_labels" in obj or "rationale" in obj:
            chosen = obj
            break
    if chosen is None and candidates:
        chosen = candidates[0]
    if chosen is None:
        return {
            "scores": {},
            "failure_labels": [],
            "rationale": "",
            "evidence": {},
            "parse_ok": False,
            "raw_output": str(text or "")[:500],
        }
    out = _normalize_payload(chosen, rubric)
    out["parse_ok"] = True
    return out


def _aggregate_scores(sample_scores: list[dict[str, float]], rubric: dict[str, dict]) -> dict[str, float]:
    merged: dict[str, float] = {}
    for key in rubric:
        vals = [s[key] for s in sample_scores if key in s]
        if not vals:
            continue
        med = float(statistics.median(vals))
        merged[key] = int(med) if med.is_integer() else round(med, 2)
    return merged


def _aggregate_labels(sample_labels: list[list[str]], n_samples: int) -> list[str]:
    counts: Counter[str] = Counter()
    for labels in sample_labels:
        counts.update(set(labels))
    need = n_samples // 2 + 1  # 严格过半（n=1→1, n=2→2, n=3→2）
    return [lab for lab in FAILURE_LABELS if counts.get(lab, 0) >= need]


def derive_failure_labels(scores: dict[str, float]) -> list[str]:
    """按 rubric 分数阈值推导失败标签，避免模型自报标签与分数矛盾。"""
    labels: list[str] = []
    if scores.get("prompt_alignment") is not None and float(scores["prompt_alignment"]) <= 2:
        labels.append("semantic_mismatch")
    if scores.get("subject_consistency") is not None and float(scores["subject_consistency"]) <= 2:
        labels.append("subject_drift")
    if scores.get("temporal_quality") is not None and float(scores["temporal_quality"]) <= 2:
        labels.append("flicker")
    # artifact_level 不再推导 low_quality：全量 60 条 evidence-first 下 52/59 条 evidence 明确写
    # 「无伪影/无穿模」却仍给 artifact_level=5（dev10 v2 AUC=0.333 低于随机），不可作画质指标。
    # low_quality 交给像素域 T4.1/T4.3 或 VideoScore；artifact_level 仅保留在 scores 里作参考。
    if scores.get("text_rendering") is not None and float(scores["text_rendering"]) <= 2:
        labels.append("text_error")
    return labels


def score_frames(
    frames,
    prompt: str,
    *,
    model: str | None = None,
    rubric: dict | None = None,
    n_samples: int = 3,
    max_frames: int = 12,
    max_new_tokens: int | None = None,
    evidence_first: bool = True,
) -> dict[str, Any]:
    """对抽帧 + prompt 做 rubric 打分，返回各维度 1–5 分与失败标签。

    - 函数签名默认 n_samples=3 / max_frames=12（库层保守默认）；主评估实际口径由
      configs/metrics.yaml 的 vlm_judge 覆盖（当前 8 帧 + 1 采样 + evidence_first）；
    - 支持 Qwen2.5-VL / Qwen3-VL；有 CUDA 时默认 4-bit（nf4），模型加载后会缓存在进程内；
    - evidence_first=True：先输出 evidence（直接观察到的证据）再给 rubric 分数；
    - n_samples > 1 时用温度 0.7 多次采样：分数取中位数、失败标签取严格过半（> n/2）；
    - max_new_tokens=None/0 → 自动（evidence_first 时 420，否则 256）；
    - 返回 {"scores", "mean_score", "failure_labels", "semantic_mismatch", "rationale", "evidence", ...}。
    """
    t0 = time.time()
    rubric = rubric or RUBRIC
    has_prompt = bool(prompt and str(prompt).strip())
    if not has_prompt:
        # 无 prompt（源数据缺失）：只评画面三维，prompt_alignment 不参与
        rubric = {k: v for k, v in rubric.items() if k != "prompt_alignment"}
    model_name = _model_name(model)
    imgs = _select_frames(frames, max_frames)
    if not imgs:
        raise ValueError("VLM rubric 打分需要至少 1 帧")

    import torch

    tok = _load_model(model_name)
    mdl, processor, device = tok["model"], tok["processor"], tok["device"]
    text = build_prompt(str(prompt), len(imgs), rubric, evidence_first=evidence_first)
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": text}],
        }
    ]
    chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[chat_text], images=imgs, return_tensors="pt")
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    input_len = int(inputs["input_ids"].shape[1])

    if not max_new_tokens or int(max_new_tokens) <= 0:
        max_new_tokens = 420 if evidence_first else 256
    samples: list[dict[str, Any]] = []
    for _ in range(max(1, int(n_samples))):
        gen_kwargs: dict[str, Any] = {"max_new_tokens": int(max_new_tokens)}
        if n_samples > 1:
            gen_kwargs.update(do_sample=True, temperature=0.7, top_p=0.9)
        else:
            gen_kwargs["do_sample"] = False
        with torch.no_grad():
            out = mdl.generate(**inputs, **gen_kwargs)
        new_ids = out[0][input_len:]
        raw_text = processor.batch_decode([new_ids], skip_special_tokens=True)[0]
        parsed = parse_judge_output(raw_text, rubric)
        parsed["raw_output"] = raw_text
        samples.append(parsed)

    scores = _aggregate_scores([s["scores"] for s in samples], rubric)
    model_labels = _aggregate_labels([s["failure_labels"] for s in samples], len(samples))
    # 失败标签以分数推导为准（模型自报标签常与 rubric 分数矛盾）；无分数时退回自报
    labels = derive_failure_labels(scores) if scores else model_labels
    if len(samples) == 1:
        rationale = samples[0]["rationale"]
    else:
        rationale = " | ".join(s["rationale"] for s in samples if s["rationale"])[:400]
    mean_score = round(sum(scores.values()) / len(scores), 3) if scores else None
    return {
        "model": model_name,
        "scores": scores,
        "mean_score": mean_score,
        "has_prompt": has_prompt,
        "failure_labels": labels,
        "semantic_mismatch": "semantic_mismatch" in labels,
        "model_failure_labels": model_labels,
        "rationale": rationale,
        "evidence": samples[0].get("evidence", {}),
        "samples": samples,
        "parse_ok": all(s["parse_ok"] for s in samples),
        "frames_used": len(imgs),
        "n_samples": len(samples),
        "evidence_first": bool(evidence_first),
        "elapsed_s": round(time.time() - t0, 2),
    }
