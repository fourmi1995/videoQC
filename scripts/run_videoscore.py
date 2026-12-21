#!/usr/bin/env python3
"""Run VideoScore-v1.1 on VideoQC dev10 (or all 60) clips.

Usage:
    python scripts/run_videoscore.py \
        --data data/processed/p0_human_init.jsonl \
        --video-root /root/VideoQC \
        --output results/videoscore_dev10.json \
        --max-frames 48

Requires: /root/videoscore_env, VideoScore-v1.1 weights at HF cache, GPU.
"""

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import av
import numpy as np
import torch
from PIL import Image

QUERY_TEMPLATE = """Suppose you are an expert in judging and evaluating the quality of AI-generated videos,
please watch the following frames of a given video and see the text prompt for generating the video,
then give scores from 5 different dimensions:
(1) visual quality: the quality of the video in terms of clearness, resolution, brightness, and color
(2) temporal consistency, both the consistency of objects or humans and the smoothness of motion or movements
(3) dynamic degree, the degree of dynamic changes
(4) text-to-video alignment, the alignment between the text prompt and the video content
(5) factual consistency, the consistency of the video content with the common-sense and factual knowledge
for each dimension, output a float number from 1.0 to 4.0,
the higher the number is, the better the video performs in that sub-score, 
the lowest 1.0 means Bad, the highest 4.0 means Perfect/Real
Here is an output example:
visual quality: 3.2
temporal consistency: 2.7
dynamic degree: 4.0
text-to-video alignment: 2.3
factual consistency: 1.8
For this video, the text prompt is "{text_prompt}",
all the frames of video are as follows:
"""

VS_DIMS = ["VQ", "TC", "DD", "TVA", "FC"]  # VideoScore 输出顺序
HUMAN_DIMS = ["visual_quality", "temporal_consistency", "dynamic_degree", "text_to_video_alignment", "factual_consistency"]
DIM_MAP = dict(zip(VS_DIMS, HUMAN_DIMS))  # VQ→visual_quality ...


def load_model(model_dir: str, device: str = "cuda:0"):
    """Load VideoScore-v1.1 with 4-bit quantization for 3080Ti 12GB."""
    from transformers import AutoProcessor, BitsAndBytesConfig
    from mantis.models.idefics2 import Idefics2ForSequenceClassification

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    processor = AutoProcessor.from_pretrained(model_dir)
    model = Idefics2ForSequenceClassification.from_pretrained(
        model_dir, quantization_config=bnb_config, device_map="auto",
    )
    print(f"[model] loaded, GPU mem: {torch.cuda.memory_allocated()/1024**3:.2f} GB")
    return processor, model


def sample_frames(video_path: str, max_frames: int = 48):
    """Uniformly sample up to max_frames frames."""
    container = av.open(video_path)
    total = container.streams.video[0].frames
    if total <= 0:
        # fallback: count by decode
        total = 0
        for _ in container.decode(video=0):
            total += 1
        container.seek(0)

    if total > max_frames:
        indices = np.arange(0, total, total / max_frames).astype(int)
    else:
        indices = np.arange(total)

    frames = []
    for i, frame in enumerate(container.decode(video=0)):
        if i in indices:
            frames.append(Image.fromarray(frame.to_ndarray(format="rgb24")))
        if len(frames) >= len(indices):
            break
    container.close()
    return frames


def score_one(processor, model, video_path: str, prompt: str, max_frames: int = 48):
    """Run VideoScore on one video, return dict of 5 dim scores."""
    frames = sample_frames(video_path, max_frames)
    if not frames:
        return {"error": "no frames"}

    eval_prompt = QUERY_TEMPLATE.format(text_prompt=prompt) + "<image> " * len(frames)
    inputs = processor(text=eval_prompt, images=frames, return_tensors="pt")
    inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

    t0 = time.time()
    with torch.no_grad():
        outputs = model(**inputs)
    elapsed = time.time() - t0

    logits = outputs.logits[0].cpu().tolist()
    result = {}
    for vs_dim, score in zip(VS_DIMS, logits):
        result[vs_dim] = round(score, 4)
        result[DIM_MAP[vs_dim]] = round(score, 4)  # 同时用 human dim key

    result["mean"] = round(np.mean(logits), 4)
    result["num_frames"] = len(frames)
    result["elapsed_s"] = round(elapsed, 2)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="jsonl with clip_id/prompt/video")
    ap.add_argument("--video-root", required=True, help="path to VideoQC repo (for relative video paths)")
    ap.add_argument("--output", required=True, help="output JSON path")
    ap.add_argument("--model-dir", default="/root/.cache/huggingface/models/TIGER-Lab/VideoScore-v1.1")
    ap.add_argument("--max-frames", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0, help="only run first N clips")
    args = ap.parse_args()

    # 加载数据
    clips = []
    with open(args.data) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('{"_note"'):
                continue
            clips.append(json.loads(line))
    if args.limit > 0:
        clips = clips[: args.limit]
    print(f"[data] loaded {len(clips)} clips from {args.data}")

    # 加载模型
    processor, model = load_model(args.model_dir)

    # 逐 clip 评分
    results = []
    for i, clip in enumerate(clips):
        clip_id = clip.get("clip_id", clip.get("id", f"clip_{i}"))
        prompt = clip.get("prompt", "")
        rel_video = clip.get("video", "")

        # 处理 clip_id → video path: vf_test_6004924 → videos/6004924.mp4
        numeric_id = clip_id.replace("vf_test_", "")
        candidates = [
            Path(args.video_root) / rel_video,
            Path(args.video_root) / "data/raw/videofeedback/videos" / f"{numeric_id}.mp4",
            Path(rel_video),  # absolute or CWD-relative
        ]
        video_path = None
        for c in candidates:
            if c.exists():
                video_path = str(c)
                break

        if video_path is None:
            print(f"[{i+1}/{len(clips)}] {clip_id}: VIDEO NOT FOUND, skip")
            results.append({"clip_id": clip_id, "error": "video_not_found", "candidates": [str(c) for c in candidates]})
            continue

        print(f"[{i+1}/{len(clips)}] {clip_id} ({video_path})... ", end="", flush=True)
        try:
            r = score_one(processor, model, video_path, prompt, args.max_frames)
            r["clip_id"] = clip_id
            r["prompt"] = prompt
            r["video_path"] = video_path

            # 对齐人工评分（如果有）
            hs = clip.get("human_scores", {})
            if hs:
                aligned = {}
                for vs_dim, human_dim in DIM_MAP.items():
                    if human_dim in hs:
                        aligned[f"human_{human_dim}"] = hs[human_dim]
                r["human_scores_aligned"] = aligned

            results.append(r)
            print(f"done in {r.get('elapsed_s', '?')}s, mean={r.get('mean', '?'):.3f}")
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({"clip_id": clip_id, "error": str(e)})

    # 保存
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "model": "VideoScore-v1.1",
            "model_dir": args.model_dir,
            "max_frames": args.max_frames,
            "num_clips": len(results),
            "dim_map": DIM_MAP,
            "results": results,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n[done] saved {out_path}")

    # 简单汇总
    valid = [r for r in results if "error" not in r and "mean" in r]
    if valid:
        vs_means = [r["mean"] for r in valid]
        print(f"\n=== VideoScore 汇总 ({len(valid)}/{len(results)}) ===")
        print(f"  mean 均值: {np.mean(vs_means):.3f}")
        print(f"  mean std:  {np.std(vs_means):.3f}")
        print(f"  最低: {min(vs_means):.3f}  最高: {max(vs_means):.3f}")


if __name__ == "__main__":
    main()
