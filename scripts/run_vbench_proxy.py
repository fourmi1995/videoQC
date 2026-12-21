#!/usr/bin/env python3
"""VBench 16 维 dev10 评测（远程 3080Ti 实验脚本）——5 个 prompt 依赖语义维度代理实现。

VBench 官方这些维度依赖 GRiT（物体/多物体/颜色/空间）与 Tag2Text（场景）以及
VBench 专用 prompt 套件的 auxiliary_info；detectron2 无法在当前 torch 2.13/py3.12
环境编译。本脚本用 Qwen2.5-VL-3B-Instruct（4-bit）逐帧判断 prompt 目标是否满足，
按 VBench 的 frame success rate 口径汇总：
  object_class:        每帧目标物体出现比例
  multiple_objects:    每帧两个目标物体同时出现比例
  color:               目标物体出现帧中，颜色匹配帧占比（与 VBench color 相同口径）
  scene:               每帧场景匹配比例
  spatial_relationship: 每帧空间关系成立比例（dev10 prompt 无显式空间关系，N/A）

运行环境：py312（复用 /root/VideoQC 的 torch/transformers/bitsandbytes），与
run_vbench_official.py 分进程执行，避免 timm 版本/显存互相干扰。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_vbench_official import AUX, load_dev10  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from videoqc.io import load_frames  # noqa: E402
from videoqc.judge.vlm_judge import _load_model  # noqa: E402

OUT_PATH = ROOT / "results" / "reports" / "vbench_dev10_proxy.json"
MODEL_PATH = os.environ.get("VIDEOQC_VLM_MODEL", "/model/ModelScope/Qwen/Qwen2.5-VL-3B-Instruct")
N_FRAMES = 16
BATCH = 4
MAX_SIDE = 480


def build_checks(aux: dict):
    """返回 {key: 中文判定语句}；color 额外需要 color_object_present。"""
    checks = {}
    if aux.get("objects"):
        checks["object_class"] = f"画面中是否出现 {'、'.join(aux['objects'])}"
    if aux.get("multiple"):
        a, b = aux["multiple"][:2]
        checks["multiple_objects"] = f"画面中是否同时出现 {a} 和 {b}"
    if aux.get("color"):
        c = aux["color"]
        checks["color"] = f"画面中是否同时出现 {c['color']} 颜色的 {c['object']}"
        checks["color_object_present"] = f"画面中是否出现 {c['object']}（不论颜色）"
    if aux.get("scene"):
        checks["scene"] = f"画面场景是否为 {aux['scene']}"
    if aux.get("spatial"):
        sp = aux["spatial"]
        checks["spatial_relationship"] = (
            f"画面中 {sp.get('object_a')} 是否位于 {sp.get('object_b')} 的 {sp.get('relationship')}"
        )
    return checks


def _parse_arrays(raw: str, keys, n: int):
    """从模型输出中提取 {key: [bool]*n}；失败返回 None。"""
    out = {}
    for k in keys:
        m = re.search(rf'["\']{re.escape(k)}["\']\s*:\s*\[([^\]]*)\]', raw)
        if not m:
            return None
        vals = re.findall(r"true|false|True|False|1|0", m.group(1))
        vals = [v.lower() in ("true", "1") for v in vals]
        if len(vals) != n:
            return None
        out[k] = vals
    return out


def judge_chunk(model, processor, device, imgs, checks, max_new_tokens=160):
    """对一批（BATCH=4）帧做检查项 JSON 判定；失败时退化到单帧调用。"""
    keys = list(checks.keys())
    n = len(imgs)
    lines = [f"你是逐帧视频检查器。下面按时间顺序给出 {n} 帧，只根据画面回答："]
    for k in keys:
        lines.append(f"- {k}: {checks[k]}？")
    schema = ", ".join([f'"{k}": [true/false × {n}]' for k in keys])
    lines.append(f"只输出一个 JSON 对象，不要 markdown 或解释，每个数组恰好 {n} 个布尔值：{{{schema}}}")
    text = "\n".join(lines)
    msgs = [{"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": text}]}]
    chat = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = processor(text=[chat], images=imgs, return_tensors="pt")
    inp = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inp.items()}
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
    raw = processor.batch_decode([out[0][inp["input_ids"].shape[1]:]], skip_special_tokens=True)[0]
    parsed = _parse_arrays(raw, keys, n)
    if parsed is not None:
        return parsed, raw, "batch"
    # fallback: per-frame single-image calls
    per = {k: [] for k in keys}
    for im in imgs:
        text1 = "\n".join(
            ["你是逐帧视频检查器。根据这一帧画面回答："]
            + [f"- {k}: {checks[k]}？" for k in keys]
            + [f"只输出 JSON：{{{', '.join([f'\"{k}\": true/false' for k in keys])}}}"]
        )
        msgs1 = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text1}]}]
        chat1 = processor.apply_chat_template(msgs1, tokenize=False, add_generation_prompt=True)
        inp1 = processor(text=[chat1], images=[im], return_tensors="pt")
        inp1 = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inp1.items()}
        with torch.no_grad():
            o1 = model.generate(**inp1, max_new_tokens=64, do_sample=False)
        r1 = processor.batch_decode([o1[0][inp1["input_ids"].shape[1]:]], skip_special_tokens=True)[0]
        for k in keys:
            m = re.search(rf'["\']{re.escape(k)}["\']\s*:\s*(true|false|True|False|1|0)', r1)
            per[k].append(bool(m and m.group(1).lower() in ("true", "1")))
    return per, raw, "single_fallback"


def score_clip(parsed_by_key, n_frames):
    out = {}
    if "object_class" in parsed_by_key:
        out["object_class"] = float(np.mean(parsed_by_key["object_class"]))
    if "multiple_objects" in parsed_by_key:
        out["multiple_objects"] = float(np.mean(parsed_by_key["multiple_objects"]))
    if "color" in parsed_by_key:
        cc = np.array(parsed_by_key["color"], dtype=float)
        op = np.array(parsed_by_key["color_object_present"], dtype=float)
        out["color"] = float(cc.sum() / op.sum()) if op.sum() > 0 else 0.0
    if "scene" in parsed_by_key:
        out["scene"] = float(np.mean(parsed_by_key["scene"]))
    if "spatial_relationship" in parsed_by_key:
        out["spatial_relationship"] = float(np.mean(parsed_by_key["spatial_relationship"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    clips = load_dev10()
    cache = {"clips": {}, "n_frames": N_FRAMES, "model": MODEL_PATH}
    if args.resume and OUT_PATH.exists():
        cache = json.loads(OUT_PATH.read_text())
        cache.setdefault("clips", {})

    need = [c for c in clips if c["clip_id"] not in cache["clips"]]
    if need:
        tok = _load_model(MODEL_PATH)
        model, processor, device = tok["model"], tok["processor"], tok["device"]
    for c in need:
        cid = c["clip_id"]
        checks = build_checks(c["aux"] or {})
        if not checks:
            cache["clips"][cid] = {"raw": {}, "scores": {}, "applicable": []}
            continue
        t0 = time.time()
        try:
            frames = load_frames(c["video"], num_frames=N_FRAMES, max_side=MAX_SIDE)
            imgs = [Image.fromarray(f).convert("RGB") for f in frames]
            parsed = {k: [] for k in checks}
            modes = []
            for i in range(0, len(imgs), BATCH):
                chunk = imgs[i:i + BATCH]
                res, raw, mode = judge_chunk(model, processor, device, chunk, checks)
                modes.append(mode)
                for k in checks:
                    parsed[k].extend(res[k])
            scores = score_clip(parsed, len(imgs))
            cache["clips"][cid] = {
                "frames": len(imgs),
                "raw": parsed,
                "scores": scores,
                "applicable": list(scores.keys()),
                "modes": modes,
                "seconds": round(time.time() - t0, 1),
            }
            print(f"OK {cid} scores={ {k: round(v,3) for k,v in scores.items()} } "
                  f"modes={modes} time={time.time()-t0:.1f}s", flush=True)
        except Exception as e:
            traceback.print_exc()
            cache["clips"][cid] = {"error": f"{type(e).__name__}: {e}"}
            print(f"FAIL {cid}: {e}", flush=True)
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2))

    # aggregate
    dims = ["object_class", "multiple_objects", "color", "scene", "spatial_relationship"]
    agg = {}
    for dim in dims:
        vals = {cid: v["scores"][dim] for cid, v in cache["clips"].items()
                if isinstance(v, dict) and dim in v.get("scores", {})}
        agg[dim] = {
            "score": float(np.mean(list(vals.values()))) if vals else None,
            "per_clip": vals,
            "coverage": f"{len(vals)}/{len(clips)}",
            "source": "qwen2.5-vl-3b-4bit_frame_proxy",
        }
    cache["dims"] = agg
    OUT_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2))
    print("DONE", str(OUT_PATH), flush=True)
    for d, v in agg.items():
        print("AGG", d, v["score"], v["coverage"], flush=True)


if __name__ == "__main__":
    main()
