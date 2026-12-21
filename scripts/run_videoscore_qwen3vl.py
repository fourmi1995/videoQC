#!/usr/bin/env python3
"""Run VideoQC-style 5-dim scoring with Qwen3-VL-4B (4-bit) as backbone.

Unlike VideoScore-v1.1 (Mantis-Idefics2 with regression head), this script uses
generative parsing: ask Qwen3-VL to output scores + brief observation, then
extract floats from the last 5 lines. Same 5 dims, same VideoQC data.

Usage:
    python scripts/run_videoscore_qwen3vl.py \
      --data data/processed/p0_human_init.jsonl \
      --video-root /root/VideoQC \
      --model /model/ModelScope/Qwen/Qwen3-VL-4B-Instruct \
      --output results/videoscore_qwen3vl4b_dev10.json \
      --max-frames 16
"""

import argparse
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import av
import numpy as np
import torch
from PIL import Image

DIM_NAMES = ["visual quality", "temporal consistency", "dynamic degree",
             "text-to-video alignment", "factual consistency"]
DIM_KEYS = ["VQ", "TC", "DD", "TVA", "FC"]  # 对齐 VideoScore 输出
HUMAN_DIMS = ["visual_quality", "temporal_consistency", "dynamic_degree",
              "text_to_video_alignment", "factual_consistency"]
DIM_MAP = dict(zip(DIM_KEYS, HUMAN_DIMS))

# 重写 prompt: 先让模型观察视频，加明确评分锚点，CoT 结构
QUERY = """You are a strict, experienced video quality evaluator. Below are sampled frames from an AI-generated video. The text prompt that guided generation was: "{text_prompt}"

Carefully observe the frames, then evaluate the video on 5 dimensions, each scored 1.0 (bad) to 4.0 (perfect).

Scoring anchors for each dimension:
- visual quality (VQ): 4.0=sharp/clean/good lighting; 3.0=minor artifacts/noise; 2.0=blurry/color issues; 1.0=severe degradation
- temporal consistency (TC): 4.0=objects/humans look the same across frames, motion smooth; 3.0=minor drift; 2.0=noticeable changes in identity/shape; 1.0=severe flicker/morphing
- dynamic degree (DD): 4.0=lively scene, rich motion; 3.0=moderate activity; 2.0=slight motion; 1.0=mostly static
- text-to-video alignment (TVA): 4.0=every element of prompt is faithfully rendered; 3.0=mostly aligned; 2.0=some prompt elements missing/wrong; 1.0=barely related
- factual consistency (FC): 4.0=no common-sense violations; 3.0=trivial issues; 2.0=obvious impossible things (e.g., extra limbs, wrong physics); 1.0=completely surreal

First write ONE short sentence describing what you see in the frames. Then output EXACTLY these 5 lines (no extra text after):
visual quality: X.X
temporal consistency: X.X
dynamic degree: X.X
text-to-video alignment: X.X
factual consistency: X.X"""


def sample_frames(video_path: str, max_frames: int = 16):
    container = av.open(video_path)
    # count frames by decode seek
    total = container.streams.video[0].frames
    if not total or total <= 0:
        total = sum(1 for _ in container.decode(video=0))
        container.seek(0)
    if total > max_frames:
        indices = np.linspace(0, total - 1, max_frames, dtype=int)
    else:
        indices = np.arange(total)
    wanted = set(indices.tolist())
    frames = []
    for i, frame in enumerate(container.decode(video=0)):
        if i in wanted:
            frames.append(Image.fromarray(frame.to_ndarray(format="rgb24")))
        if len(frames) >= len(wanted):
            break
    container.close()
    return frames


def parse_scores(text: str):
    """Parse 'dim_name: X.X' lines from Qwen3-VL output.
    Fallback: last 5 floats in 1.0-4.0 range."""
    scores = {}
    text_lower = text.lower()
    patterns = [
        (r"visual\s+quality\s*[:：]\s*([1-4]\.[0-9]+|[1-4])", "visual_quality"),
        (r"temporal\s+consistency\s*[:：]\s*([1-4]\.[0-9]+|[1-4])", "temporal_consistency"),
        (r"dynamic\s+degree\s*[:：]\s*([1-4]\.[0-9]+|[1-4])", "dynamic_degree"),
        (r"text[- ]?to[- ]?video\s+alignment\s*[:：]\s*([1-4]\.[0-9]+|[1-4])", "text_to_video_alignment"),
        (r"factual\s+consistency\s*[:：]\s*([1-4]\.[0-9]+|[1-4])", "factual_consistency"),
    ]
    for pat, key in patterns:
        m = re.search(pat, text_lower)
        if m:
            scores[key] = float(m.group(1))
    # fallback: grab first 5 floats in [1.0, 4.0]
    if len(scores) < 5:
        all_floats = re.findall(r"\b([1-4]\.[0-9]+|[1-4])\b", text)
        for k in HUMAN_DIMS:
            if k not in scores:
                if all_floats:
                    scores[k] = float(all_floats.pop(0))
    # clamp to [1.0, 4.0]
    for k in list(scores.keys()):
        scores[k] = max(1.0, min(4.0, float(scores[k])))
    return scores


def load_qwen3vl(model_path: str):
    """Load Qwen3-VL-4B with 4-bit quantization."""
    from transformers import AutoTokenizer, BitsAndBytesConfig
    from transformers import Qwen3VLForConditionalGeneration

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        quantization_config=bnb,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        use_kernels=False,
    )
    model.eval()
    alloc = torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0
    print(f"[model] Qwen3-VL loaded, GPU mem: {alloc:.2f} GB")
    return tokenizer, model


def score_one_qwen3vl(tokenizer, model, video_path: str, prompt: str,
                      max_frames: int = 16, max_new_tokens: int = 512):
    """Run Qwen3-VL generative scoring, return parsed dict."""
    frames = sample_frames(video_path, max_frames)
    if not frames:
        return {"error": "no frames"}

    # Build chat-style content with images interleaved
    content = [{"type": "image", "image": f} for f in frames]
    content.append({"type": "text", "text": QUERY.format(text_prompt=prompt)})
    messages = [{"role": "user", "content": content}]

    t0 = time.time()
    with torch.no_grad():
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = tokenizer([text], return_tensors="pt").to(model.device)
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = tokenizer.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True,
        )[0]
    elapsed = time.time() - t0

    parsed = parse_scores(output_text)
    if len(parsed) < 5:
        return {
            "error": f"parse_fail ({len(parsed)}/5 keys)",
            "raw": output_text[:800],
            "elapsed_s": round(elapsed, 2),
        }

    result = {}
    for vs_key, human_key in zip(DIM_KEYS, HUMAN_DIMS):
        val = parsed.get(human_key, np.nan)
        result[vs_key] = round(val, 4) if not np.isnan(val) else None
        result[human_key] = result[vs_key]
    vals = [result[k] for k in DIM_KEYS if result[k] is not None]
    result["mean"] = round(float(np.mean(vals)), 4) if vals else None
    result["num_frames"] = len(frames)
    result["elapsed_s"] = round(elapsed, 2)
    result["raw"] = output_text[:500]
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--video-root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-frames", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args()

    clips = []
    with open(args.data) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                clips.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if args.limit > 0:
        clips = clips[:args.limit]
    print(f"[data] {len(clips)} clips")

    tokenizer, model = load_qwen3vl(args.model)

    results = []
    for i, clip in enumerate(clips):
        clip_id = clip.get("clip_id", f"clip_{i}")
        prompt = clip.get("prompt", "")
        numeric_id = clip_id.replace("vf_test_", "")
        rel_video = clip.get("video", "")
        candidates = [
            Path(args.video_root) / rel_video,
            Path(args.video_root) / "data/raw/videofeedback/videos" / f"{numeric_id}.mp4",
            Path(rel_video),
        ]
        video_path = None
        for c in candidates:
            if c.exists():
                video_path = str(c)
                break
        if video_path is None:
            print(f"[{i+1}/{len(clips)}] {clip_id}: NOT FOUND, skip")
            continue

        print(f"[{i+1}/{len(clips)}] {clip_id}... ", end="", flush=True)
        try:
            r = score_one_qwen3vl(
                tokenizer, model, video_path, prompt,
                args.max_frames, args.max_new_tokens,
            )
            r["clip_id"] = clip_id
            r["prompt"] = prompt
            r["video_path"] = video_path

            hs = clip.get("human_scores", {})
            if hs:
                aligned = {}
                for vs_dim, human_dim in DIM_MAP.items():
                    if human_dim in hs:
                        aligned[f"human_{human_dim}"] = hs[human_dim]
                r["human_scores_aligned"] = aligned

            results.append(r)
            mean_str = (
                f"mean={r.get('mean', '?'):.3f}"
                if r.get("mean") is not None
                else r.get("error", "?")
            )
            print(f"{r.get('elapsed_s','?')}s, {mean_str}")
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({"clip_id": clip_id, "error": str(e)})

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({
            "model": "Qwen3-VL-4B",
            "model_path": args.model,
            "max_frames": args.max_frames,
            "num_clips": len(results),
            "dim_map": DIM_MAP,
            "results": results,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n[done] saved {out}")

    valid = [r for r in results if "error" not in r and r.get("mean") is not None]
    if valid:
        means = [r["mean"] for r in valid]
        print(f"\n=== Qwen3-VL-4B 汇总 ({len(valid)}/{len(results)}) ===")
        print(f"  mean: {np.mean(means):.3f} +/- {np.std(means):.3f}")


if __name__ == "__main__":
    main()
