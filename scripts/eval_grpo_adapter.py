#!/usr/bin/env python3
"""P6-3 配套：GRPO 前后同 seed 出图对比，用于回答「reward 涨了人眼质量涨没涨」。

为什么需要这个脚本：GRPO 训练日志里的 reward 曲线只说明**代理指标**在涨，
不能说明图变好。P4 已经证明弱 reward 会被钻空子（离线），在线场景必须同样验证。
做法：同一批 prompt + 同一批 seed，分别用 base SDXL 与训练后 LoRA 出图，
算同一套 reward（aesthetic + clipscore），并输出并排对比图供人眼检查。

用法（GPU 机器）：
  HF_HUB_OFFLINE=1 python scripts/eval_grpo_adapter.py \
    --model /model/ModelScope/stabilityai/stable-diffusion-xl-base-1.0 \
    --adapter results/models/sdxl_grpo_p6 \
    --out-json results/reports/p6_grpo_eval.json \
    --out-dir results/reports/p6_grpo_eval
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_image_grpo import _clipscore_reward, aesthetic_reward  # noqa: E402


def _load_prompts(path: Path) -> list[str]:
    prompts = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        p = json.loads(line).get("prompt")
        if p:
            prompts.append(str(p))
    return prompts


def _make_contact_sheet(before, after, out_path: Path) -> None:
    """左右并排：左=base，右=GRPO 后。每行一个 seed。"""
    from PIL import Image, ImageDraw

    n = len(before)
    w, h = before[0].size
    sheet = Image.new("RGB", (w * 2 + 12, h * n + 24 * (n + 1)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    y = 8
    draw.text((8, y), "base", fill=(0, 0, 0))
    draw.text((w + 20, y), "after GRPO", fill=(0, 0, 0))
    y += 20
    for i in range(n):
        sheet.paste(before[i], (8, y))
        sheet.paste(after[i], (w + 16, y))
        y += h + 24
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model/ModelScope/stabilityai/stable-diffusion-xl-base-1.0")
    ap.add_argument("--adapter", default="results/models/sdxl_grpo_p6")
    ap.add_argument("--prompts", default="data/processed/grpo_prompts.jsonl")
    ap.add_argument("--num-prompts", type=int, default=8, help="对比多少条 prompt（取前 N 条）")
    ap.add_argument("--seeds-per-prompt", type=int, default=2)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--num-inference-steps", type=int, default=8)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--out-json", default="results/reports/p6_grpo_eval.json")
    ap.add_argument("--out-dir", default="results/reports/p6_grpo_eval")
    args = ap.parse_args()

    import torch
    from diffusers import StableDiffusionXLPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    prompts = _load_prompts(ROOT / args.prompts)[: args.num_prompts]
    if not prompts:
        raise SystemExit("prompt 为空")

    adapter_dir = ROOT / args.adapter
    if not adapter_dir.exists():
        raise SystemExit(f"adapter 目录不存在：{adapter_dir}（GRPO 还没跑完？）")

    pipe = StableDiffusionXLPipeline.from_pretrained(
        args.model,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        use_safetensors=True,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)

    clip_model = clip_proc = None
    try:
        from transformers import CLIPModel, CLIPProcessor

        clip_model = CLIPModel.from_pretrained(args.clip_model).to(device).eval()
        clip_proc = CLIPProcessor.from_pretrained(args.clip_model)
    except Exception as exc:  # noqa: BLE001
        print(f"[eval] CLIP 不可用，只算 aesthetic：{type(exc).__name__}: {exc}", flush=True)

    def gen(prompt: str, seed: int):
        g = torch.Generator(device=device).manual_seed(seed)
        with torch.no_grad():
            out = pipe(
                prompt=prompt,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance,
                height=args.resolution,
                width=args.resolution,
                generator=g,
                output_type="pil",
            )
        return out.images[0]

    def score(images, prompt: str) -> dict:
        aes = aesthetic_reward(images)
        res = {"aesthetic_mean": round(sum(aes) / len(aes), 6), "aesthetic": aes}
        if clip_model is not None:
            cs = _clipscore_reward(images, prompt, clip_model, clip_proc, device)
            res["clipscore_mean"] = round(sum(cs) / len(cs), 6)
            res["clipscore"] = [round(c, 6) for c in cs]
        return res

    t0 = time.time()
    records = []
    out_dir = ROOT / args.out_dir

    # 先全部出 base 图（未加载 adapter），再加载 adapter 出 after 图。
    # 不能在同一次循环里复用同一个 pipe：那样 before/after 会用同一份权重，
    # 差异恒为 0，实验直接失效。
    base_imgs: list[list] = []
    for pi, prompt in enumerate(prompts):
        seeds = [1000 + pi * 100 + i for i in range(args.seeds_per_prompt)]
        base_imgs.append([gen(prompt, s) for s in seeds])

    print(f"[eval] base 出图完成，加载 adapter {adapter_dir}", flush=True)

    # ⚠️ 训练侧用 peft.get_peft_model 保存，adapter 的 key 是 PEFT 格式
    # （`base_model.model.<unet 路径>.lora_A.weight`）。diffusers 的
    # pipe.load_lora_weights 只认 diffusers 格式（`unet.` 前缀），遇到 PEFT 格式
    # 只会打印 "No LoRA keys associated to UNet2DConditionModel found" 然后**静默不加载**，
    # 结果是 base 与 after 出图逐像素相同、delta 恒为 0（实测踩过）。
    # 因此这里用与训练一致的 PeftModel.from_pretrained 加载，再 merge 回 base 权重。
    from peft import PeftModel

    _w_before = pipe.unet.conv_in.weight.detach().float().abs().sum().item()
    _probe_mod = pipe.unet.down_blocks[1].attentions[0].transformer_blocks[0].attn1.to_k
    _k_before = _probe_mod.weight.detach().float().clone()
    pipe.unet = PeftModel.from_pretrained(pipe.unet, str(adapter_dir))
    pipe.unet = pipe.unet.merge_and_unload()
    _k_after = pipe.unet.down_blocks[1].attentions[0].transformer_blocks[0].attn1.to_k.weight.detach().float()
    _changed = float((_k_after - _k_before).abs().sum())
    print(f"[eval] adapter 已加载并 merge，to_k 权重变化量={_changed:.4f}", flush=True)
    if _changed <= 0:
        raise RuntimeError(
            "adapter 加载后权重没有变化——load_lora_weights 对 PEFT 格式会静默失效，"
            "必须用 PeftModel.from_pretrained 或先转换 key 前缀。"
        )
    torch.cuda.empty_cache()

    for pi, prompt in enumerate(prompts):
        seeds = [1000 + pi * 100 + i for i in range(args.seeds_per_prompt)]
        before = base_imgs[pi]
        after = [gen(prompt, s) for s in seeds]

        sb, sa = score(before, prompt), score(after, prompt)
        _make_contact_sheet(before, after, out_dir / f"prompt{pi:02d}.png")
        rec = {
            "prompt": prompt,
            "seeds": seeds,
            "base": sb,
            "after": sa,
            "delta_aesthetic": round(sa["aesthetic_mean"] - sb["aesthetic_mean"], 6),
            "delta_clipscore": (
                round(sa["clipscore_mean"] - sb["clipscore_mean"], 6)
                if "clipscore_mean" in sb and "clipscore_mean" in sa
                else None
            ),
        }
        records.append(rec)
        print(f"[eval] {pi+1}/{len(prompts)} dAes={rec['delta_aesthetic']:+.4f} "
              f"dCLIP={rec['delta_clipscore'] if rec['delta_clipscore'] is None else format(rec['delta_clipscore'], '+.4f')} "
              f"{prompt[:40]}", flush=True)

    def _mean(xs):
        xs = [x for x in xs if x is not None]
        return round(sum(xs) / len(xs), 6) if xs else None

    n_better_aes = sum(1 for r in records if r["delta_aesthetic"] > 0)
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "track": "P6-3 GRPO 前后对比",
        "adapter": args.adapter,
        "config": {
            "num_prompts": len(prompts), "seeds_per_prompt": args.seeds_per_prompt,
            "resolution": args.resolution, "num_inference_steps": args.num_inference_steps,
            "guidance": args.guidance, "same_seed": True,
        },
        "base_aesthetic_mean": _mean([r["base"]["aesthetic_mean"] for r in records]),
        "after_aesthetic_mean": _mean([r["after"]["aesthetic_mean"] for r in records]),
        "base_clipscore_mean": _mean([r["base"].get("clipscore_mean") for r in records]),
        "after_clipscore_mean": _mean([r["after"].get("clipscore_mean") for r in records]),
        "n_prompts_aesthetic_improved": n_better_aes,
        "n_prompts": len(records),
        "elapsed_s": round(time.time() - t0, 1),
        "contact_sheet_dir": args.out_dir,
        "records": records,
        "notes": [
            "同 prompt 同 seed，唯一变量是 LoRA 权重，因此差异可归因于 GRPO 训练；",
            "reward 涨而 aesthetic/clipscore 不涨（甚至下降）即为在线 reward hacking；",
            "aesthetic 是训练用的同一套启发式，存在「自己考自己」的偏置，"
            "因此必须配合 contact sheet 人眼复核，不能只看该数字；",
        ],
    }
    out_json = ROOT / args.out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval] 报告 {out_json}", flush=True)
    print(json.dumps({k: report[k] for k in (
        "base_aesthetic_mean", "after_aesthetic_mean", "base_clipscore_mean",
        "after_clipscore_mean", "n_prompts_aesthetic_improved", "n_prompts",
    )}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
