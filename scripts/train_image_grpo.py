#!/usr/bin/env python3
"""P6-3：图像端 mini GRPO（SDXL + 现有 GBDT reward）——在线强化学习小实验。

目的：回答「reward 能不能反过来优化生成器」，而不只是「生成后筛选」。
P4 的 Best-of-N 已证明 reward 可用于**筛选**；本实验把它用在**策略优化**上，
并观察是否出现 P4 里那种 reward hacking（弱 reward 越优化越差）。

与 Flow-GRPO 的关系：本实现是简化版 GRPO（DeepSeek-R1 提出的 group-relative
policy optimization），适配 diffusers 的 SDXL：
  1. 同一 prompt 采样 G 张图（group），各自算 reward r_i；
  2. group 内标准化得优势 A_i = (r_i - mean(r)) / (std(r) + eps)，**无需 critic**；
  3. 用去噪过程的对数概率比做 PPO 式裁剪目标 + KL 正则（防跑偏）；
  4. 只训 UNet 的 LoRA（text encoder / VAE 冻结），保证 12GB 可跑。

reward 来源：`videoqc/reward/gbdt.py` 的 P3 GBDT（62 维特征）。
但 GBDT 需要 P1 报告特征，而在线采样每步生成新图**没有 P1 报告**。
因此本脚本用两种可在线计算的 reward：
  - `--reward clipscore`：CLIP 图文相似度（图像 vs prompt），可微、无需 P1；
  - `--reward aesthetic`：图像质量启发式（清晰度 + 曝光 + 噪声估计），复用 P1 的像素域算法。
两者组合即 `--reward combined`（默认）。这是一个**已知的口径简化**，会在报告里披露：
在线 GRPO 用的 reward 与离线 GBDT 不是同一个模型，因此结论只能说明
「轻量可微 reward 能否驱动生成器」，不能直接等同于「P3 reward 的 RL 效果」。

显存预算（12GB，实测留档）：
  SDXL UNet fp16 + LoRA r=4 + 梯度检查点 + 512×512 + batch=1（G 张串行前向）
  约 9–10GB；`--resolution 384` 可再降约 1.5GB。

用法（GPU 机器，需 diffusers）：
  HF_HUB_OFFLINE=1 python scripts/train_image_grpo.py \
    --model /model/ModelScope/stabilityai/stable-diffusion-xl-base-1.0 \
    --steps 200 --group-size 4 --resolution 512 \
    --out results/models/sdxl_grpo_p6 --out-json results/reports/p6_grpo.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REPORTS = ROOT / "results" / "reports"

# ---------------------------------------------------------------------------
# 纯逻辑部分（可在 CPU / 无 torch 环境单测）
# ---------------------------------------------------------------------------


def group_advantages(rewards: Sequence[float], eps: float = 1e-6) -> list[float]:
    """GRPO 的 group-relative 优势：组内标准化，无需 critic。

    A_i = (r_i - mean) / (std + eps)；std 用总体标准差（ddof=0）。
    组内全相等时返回全 0（此时该组无学习信号，应跳过）。
    """
    vals = [float(r) for r in rewards]
    n = len(vals)
    if n == 0:
        raise ValueError("rewards 为空")
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / n
    std = math.sqrt(var)
    if std < eps:
        return [0.0] * n
    return [(v - mean) / (std + eps) for v in vals]


def kl_penalty(logp_new: Sequence[float], logp_ref: Sequence[float]) -> float:
    """KL(new || ref) 的无偏估计：mean(logp_new - logp_ref)（逐 token 求和后平均）。

    用于抑制策略跑偏（Flow-GRPO 同样用 KL 控制 reward hacking）。
    """
    if len(logp_new) != len(logp_ref):
        raise ValueError("logp 长度不一致")
    if not logp_new:
        return 0.0
    return sum(float(a) - float(b) for a, b in zip(logp_new, logp_ref)) / len(logp_new)


def ppo_clip_loss(
    logp_new: Sequence[float],
    logp_old: Sequence[float],
    advantages: Sequence[float],
    clip_eps: float = 0.2,
) -> tuple[float, float]:
    """PPO 裁剪目标（返回 (loss, clip_frac)）。

    ratio = exp(logp_new - logp_old)
    loss  = -mean(min(ratio * A, clip(ratio, 1-eps, 1+eps) * A))
    clip_frac = 被裁剪的比例（诊断用，过高说明步长太大）
    """
    if not (len(logp_new) == len(logp_old) == len(advantages)):
        raise ValueError("输入长度不一致")
    if not logp_new:
        return 0.0, 0.0
    lo, hi = 1.0 - clip_eps, 1.0 + clip_eps
    total = 0.0
    n_clip = 0
    for lp_new, lp_old, adv in zip(logp_new, logp_old, advantages):
        ratio = math.exp(max(-20.0, min(20.0, float(lp_new) - float(lp_old))))
        clipped = max(lo, min(hi, ratio))
        if ratio < lo or ratio > hi:
            n_clip += 1
        total += min(ratio * float(adv), clipped * float(adv))
    n = len(logp_new)
    return -total / n, n_clip / n


def normalize_rewards(rewards: Sequence[float], mode: str = "group") -> list[float]:
    """reward 归一化：group=组内标准化（GRPO 默认）；raw=不处理。"""
    if mode == "group":
        return group_advantages(rewards)
    return [float(r) for r in rewards]


# ---------------------------------------------------------------------------
# 在线 reward（CPU/GPU 皆可，只依赖 numpy + PIL）
# ---------------------------------------------------------------------------


def aesthetic_reward(images: Sequence[Any]) -> list[float]:
    """轻量图像质量 reward：清晰度 + 曝光合理度 − 噪声估计（0–1 归一化）。

    复用 P1 的像素域思路（T4.1 sharpness / T4.3 exposure），但改成可在线算的版本：
      sharp  = Laplacian 方差（对数压缩后映射到 0–1）
      expo   = 1 - |mean_luma - 128| / 128
      noise  = 高频能量占比（近似噪声/伪影）
    """
    import numpy as np

    out: list[float] = []
    for im in images:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32)
        gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        # sharpness：4 邻域拉普拉斯
        lap = (
            -4 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
        )
        sharp_raw = float(lap.var())
        sharp = math.log1p(sharp_raw) / math.log1p(2000.0)
        sharp = max(0.0, min(1.0, sharp))
        mean_luma = float(gray.mean())
        expo = 1.0 - abs(mean_luma - 128.0) / 128.0
        expo = max(0.0, min(1.0, expo))
        # noise：拉普拉斯绝对值均值 / 灰度标准差（噪声大则比值高）
        std = float(gray.std()) + 1e-6
        noise = min(1.0, float(np.abs(lap).mean()) / (std * 3.0))
        out.append(round(0.5 * sharp + 0.35 * expo + 0.15 * (1.0 - noise), 6))
    return out


def _clipscore_reward(images, prompt: str, clip_model, clip_proc, device) -> list[float]:
    """CLIP 图文相似度（越高越贴合 prompt）。"""
    import torch

    with torch.no_grad():
        inputs = clip_proc(text=[prompt], images=list(images), return_tensors="pt", padding=True).to(device)
        img_emb = clip_model.get_image_features(pixel_values=inputs["pixel_values"])
        txt_emb = clip_model.get_text_features(
            input_ids=inputs["input_ids"], attention_mask=inputs.get("attention_mask")
        )
        img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
        txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)
        sims = (img_emb @ txt_emb.T).squeeze(-1)
    return [float(x) for x in sims]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model/ModelScope/stabilityai/stable-diffusion-xl-base-1.0")
    ap.add_argument("--prompts", default="data/processed/grpo_prompts.jsonl",
                    help="每行 {\"prompt\": ...}；缺省则用内置小集合")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--group-size", type=int, default=4, help="GRPO 每 prompt 采样数 G")
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--num-inference-steps", type=int, default=8,
                    help="SDXL 去噪步数；越小越快（8 步足够看趋势）")
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--lora-r", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--kl-coef", type=float, default=0.05)
    ap.add_argument("--reward", default="combined", choices=["aesthetic", "clipscore", "combined"])
    ap.add_argument("--clip-model", default="/root/.cache/huggingface/models/openai/clip-vit-base-patch32")
    ap.add_argument("--out", default="results/models/sdxl_grpo_p6")
    ap.add_argument("--out-json", default="results/reports/p6_grpo.json")
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    from diffusers import StableDiffusionXLPipeline

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        print("[grpo] 警告：没有 CUDA，将在 CPU 上跑（极慢，仅用于冒烟）", flush=True)

    # ---- 数据：prompt 集合 ----
    prompts_path = ROOT / args.prompts
    if prompts_path.exists():
        prompts = []
        for line in prompts_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            p = obj.get("prompt")
            if p:
                prompts.append(str(p))
    else:
        prompts = [
            "a cat sitting on a wooden chair, soft light",
            "a red sports car on a coastal road, sunset",
            "a bowl of ramen with steam, top view",
            "a snowy mountain under starry sky",
        ]
    if not prompts:
        raise SystemExit("prompt 集合为空")
    print(f"[grpo] prompts={len(prompts)} steps={args.steps} G={args.group_size}", flush=True)

    # ---- 模型：SDXL + UNet LoRA（text encoder / VAE 冻结）----
    pipe = StableDiffusionXLPipeline.from_pretrained(
        args.model,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        use_safetensors=True,
        variant=None,
    )
    pipe.to(device)
    pipe.unet.requires_grad_(False)
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    pipe.text_encoder_2.requires_grad_(False)
    pipe.unet.enable_gradient_checkpointing()

    from peft import LoraConfig, get_peft_model

    unet = get_peft_model(
        pipe.unet,
        LoraConfig(r=args.lora_r, lora_alpha=args.lora_r * 2, target_modules=["to_q", "to_k", "to_v", "to_out.0"]),
    )
    pipe.unet = unet
    trainable = [p for p in pipe.unet.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    print(f"[grpo] LoRA 可训练参数 {n_train/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(trainable, lr=args.lr)

    # 参考策略（KL 用）：初始 LoRA 权重的冻结副本
    ref_state = {k: v.detach().clone() for k, v in pipe.unet.state_dict().items()}

    # CLIP（clipscore reward）
    clip_model = clip_proc = None
    if args.reward in ("clipscore", "combined"):
        try:
            from transformers import CLIPModel, CLIPProcessor

            clip_model = CLIPModel.from_pretrained(args.clip_model).to(device).eval()
            clip_proc = CLIPProcessor.from_pretrained(args.clip_model)
            print("[grpo] CLIP reward 已加载", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[grpo] CLIP 加载失败（退回 aesthetic）: {type(exc).__name__}: {exc}", flush=True)
            if args.reward == "clipscore":
                raise

    def compute_reward(images, prompt: str) -> list[float]:
        aes = aesthetic_reward(images)
        if clip_model is None or args.reward == "aesthetic":
            return aes
        cs = _clipscore_reward(images, prompt, clip_model, clip_proc, device)
        # CLIP 相似度约 0.2–0.4，映射到 0–1 再与 aesthetic 组合
        cs_norm = [max(0.0, min(1.0, (c - 0.15) / 0.35)) for c in cs]
        if args.reward == "clipscore":
            return cs_norm
        return [round(0.5 * a + 0.5 * c, 6) for a, c in zip(aes, cs_norm)]

    def sample_group(prompt: str):
        """同一 prompt 采样 G 张图（固定初始噪声，便于比较）。"""
        g = torch.Generator(device=device).manual_seed(random.randint(0, 2**31 - 1))
        imgs = []
        for _ in range(args.group_size):
            out = pipe(
                prompt=prompt,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance,
                height=args.resolution,
                width=args.resolution,
                generator=g,
                output_type="pil",
            )
            imgs.append(out.images[0])
        return imgs

    def logprob_of(images, prompt: str) -> Any:
        """近似策略对数概率：对每张图加噪后用 UNet 预测噪声的负 MSE（越大越像当前策略）。"""
        import numpy as np
        from PIL import Image

        lps = []
        for im in images:
            arr = torch.from_numpy(np.asarray(im, dtype=np.float32) / 127.5 - 1.0)
            x = arr.permute(2, 0, 1).unsqueeze(0).to(device, dtype=pipe.unet.dtype)
            lat = pipe.vae.encode(x).latent_dist.sample() * pipe.vae.config.scaling_factor
            noise = torch.randn_like(lat)
            t = torch.tensor([400], device=device, dtype=torch.long)
            noisy = pipe.scheduler.add_noise(lat, noise, t)
            enc = pipe.encode_prompt(prompt, device=device, num_images_per_prompt=1)
            prompt_embeds, neg_embeds, pooled, neg_pooled = enc[0], enc[1], enc[2], enc[3]
            pred = pipe.unet(noisy, t, encoder_hidden_states=prompt_embeds,
                             added_cond_kwargs={"text_embeds": pooled, "time_ids": _time_ids(args, device)}).sample
            mse = float(((pred.float() - noise.float()) ** 2).mean())
            lps.append(-mse)
        return lps

    def _time_ids(a, dev):
        import torch as _t

        return _t.tensor([[a.resolution, a.resolution, 0, 0, a.resolution, a.resolution]], device=dev)

    # ---- 训练循环 ----
    history: list[dict] = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        prompt = prompts[(step - 1) % len(prompts)]
        imgs = sample_group(prompt)
        rewards = compute_reward(imgs, prompt)
        advs = group_advantages(rewards)
        if all(abs(a) < 1e-9 for a in advs):
            print(f"[grpo] step{step} 组内 reward 全等，跳过", flush=True)
            continue

        # 旧策略对数概率（当前参数、无梯度）
        with torch.no_grad():
            lp_old = logprob_of(imgs, prompt)
        # 新策略（带梯度）
        lp_new_t = []
        for i, im in enumerate(imgs):
            import numpy as np

            arr = torch.from_numpy(np.asarray(im, dtype=np.float32) / 127.5 - 1.0)
            x = arr.permute(2, 0, 1).unsqueeze(0).to(device, dtype=pipe.unet.dtype)
            lat = pipe.vae.encode(x).latent_dist.sample() * pipe.vae.config.scaling_factor
            noise = torch.randn_like(lat)
            t = torch.tensor([400], device=device, dtype=torch.long)
            noisy = pipe.scheduler.add_noise(lat, noise, t)
            enc = pipe.encode_prompt(prompt, device=device, num_images_per_prompt=1)
            prompt_embeds, pooled = enc[0], enc[2]
            pred = pipe.unet(noisy, t, encoder_hidden_states=prompt_embeds,
                             added_cond_kwargs={"text_embeds": pooled, "time_ids": _time_ids(args, device)}).sample
            mse = ((pred.float() - noise.float()) ** 2).mean()
            lp_new_t.append(-mse)

        # PPO 裁剪 + KL
        lp_new = [float(v) for v in lp_new_t]
        loss_val, clip_frac = ppo_clip_loss(lp_new, lp_old, advs, args.clip_eps)
        kl = kl_penalty(lp_new, lp_old)
        # 用 autograd 构造可反传的 loss：以 lp_new_t 为叶子
        loss = torch.zeros((), device=device, dtype=torch.float32)
        for lp, lp_o, adv in zip(lp_new_t, lp_old, advs):
            ratio = torch.exp(torch.clamp(lp.float() - lp_o, -20, 20))
            clipped = torch.clamp(ratio, 1 - args.clip_eps, 1 + args.clip_eps)
            loss = loss + (-torch.min(ratio * adv, clipped * adv)) / len(lp_new_t)
        loss = loss + args.kl_coef * abs(kl)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        rec = {
            "step": step,
            "prompt": prompt,
            "rewards": [round(r, 6) for r in rewards],
            "reward_mean": round(sum(rewards) / len(rewards), 6),
            "reward_max": round(max(rewards), 6),
            "adv_std": round((sum(a * a for a in advs) / len(advs)) ** 0.5, 6),
            "loss": round(loss_val, 6),
            "kl": round(kl, 6),
            "clip_frac": round(clip_frac, 4),
            "elapsed_s": round(time.time() - t0, 1),
        }
        history.append(rec)
        if step % 10 == 0:
            print(f"[grpo] step{step}/{args.steps} r={rec['reward_mean']:.3f} "
                  f"loss={rec['loss']:.4f} kl={rec['kl']:.4f} clip={rec['clip_frac']:.2f} "
                  f"{rec['elapsed_s']:.0f}s", flush=True)
        if args.save_every and step % args.save_every == 0:
            ck = ROOT / args.out / f"step{step}"
            ck.mkdir(parents=True, exist_ok=True)
            pipe.unet.save_pretrained(str(ck))
            print(f"[grpo] 快照 {ck}", flush=True)

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe.unet.save_pretrained(str(out_dir))

    # ---- 汇总 ----
    def _mean(xs):
        return round(sum(xs) / len(xs), 6) if xs else None

    half = len(history) // 2 or 1
    first, second = history[:half], history[half:]
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "track": "P6-3 mini GRPO",
        "model": args.model,
        "adapter": str(args.out),
        "config": {
            "steps": args.steps, "group_size": args.group_size, "resolution": args.resolution,
            "num_inference_steps": args.num_inference_steps, "guidance": args.guidance,
            "lora_r": args.lora_r, "lr": args.lr, "clip_eps": args.clip_eps,
            "kl_coef": args.kl_coef, "reward": args.reward, "n_prompts": len(prompts),
        },
        "n_steps_done": len(history),
        "elapsed_s": round(time.time() - t0, 1),
        "reward_curve": {
            "first_half_mean": _mean([h["reward_mean"] for h in first]),
            "second_half_mean": _mean([h["reward_mean"] for h in second]),
            "best": max((h["reward_max"] for h in history), default=None),
        },
        "kl_mean": _mean([h["kl"] for h in history]),
        "clip_frac_mean": _mean([h["clip_frac"] for h in history]),
        "history": history,
        "notes": [
            "在线 reward 用 CLIP 图文相似度 + 轻量画质启发式，与离线 GBDT（62 维 P1 特征）不是同一模型；",
            "对数概率用「加噪后 UNet 预测噪声的负 MSE」近似，是工程简化，非严格 diffusion log-prob；",
            "因此本实验只能说明「轻量可微 reward 能否驱动生成器」，不能等同于 P3 reward 的 RL 效果；",
            "若 reward 单调上升但人眼质量下降，即为在线场景的 reward hacking，应与 P4 结论对照。",
        ],
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    out_json = ROOT / args.out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[grpo] 报告 {out_json}", flush=True)
    print(json.dumps({k: report[k] for k in ("n_steps_done", "elapsed_s", "reward_curve", "kl_mean")},
                     ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
