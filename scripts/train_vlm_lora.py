#!/usr/bin/env python3
"""P3-2 Track B：小 VLM 4-bit QLoRA 训练（Qwen3-VL-2B/4B，pairwise Bradley-Terry）。

与 Track A（特征融合 GBDT）互补：直接用「抽帧 + prompt」学偏好，不依赖手工指标。
12GB 显存约束：4-bit nf4 量化 + LoRA（r=8）+ gradient checkpointing + batch=1 + 梯度累积。

训练目标（pairwise Bradley-Terry）：
  同一 clip 内 (winner, loser) 候选对，模型对每个候选输出一个标量分 s，
  loss = -log sigmoid(s_win - s_lose)，配对前向、共享 backbone。

用法（GPU 机器）：
  HF_HUB_OFFLINE=1 VIDEOQC_VLM_MODEL=/model/ModelScope/Qwen/Qwen3-VL-4B-Instruct \
    ~/videoscore_env/bin/python scripts/train_vlm_lora.py \
      --points data/processed/points.jsonl --prefs data/processed/prefs.jsonl \
      --out results/models/vlm_lora_p3 --epochs 1 --max-pairs 2000
  # 只跑评估（加载已训 adapter）：
  ... --eval-only --adapter results/models/vlm_lora_p3

产出：
  results/models/vlm_lora_p3/            LoRA adapter + tokenizer
  results/reports/reward_p3_lora.json    指标（AUC / pairwise / ECE）
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REPORTS = ROOT / "results" / "reports"
MODELS = ROOT / "results" / "models"

SYSTEM = "你是严格的视频生成质量评审员。"
INSTRUCTION = (
    "下面按时间顺序给出同一段视频均匀抽取的 {n} 帧画面。\n"
    "目标 prompt：「{prompt}」\n"
    "请综合判断这段视频的可用性：主体是否符合 prompt、是否稳定一致、时序是否自然、画质伪影是否严重。\n"
    "只输出一个 1–5 的整数分数（5 最好，1 最差），不要任何解释。"
)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if "_note" in obj and "cand_id" not in obj and "pair_id" not in obj:
            continue
        rows.append(obj)
    return rows


def build_messages(prompt: str, n_frames: int) -> list[dict]:
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {
            "role": "user",
            "content": [{"type": "image"} for _ in range(n_frames)]
            + [{"type": "text", "text": INSTRUCTION.format(n=n_frames, prompt=prompt)}],
        },
    ]


def _select(imgs, max_frames: int):
    from PIL import Image

    arr = list(imgs)
    n = len(arr)
    if n == 0:
        return []
    if n <= max_frames:
        picked = arr
    else:
        idx = sorted({round(j * (n - 1) / (max_frames - 1)) for j in range(max_frames)})
        picked = [arr[i] for i in idx]
    out = []
    for x in picked:
        out.append(x.convert("RGB") if isinstance(x, Image.Image) else Image.fromarray(x).convert("RGB"))
    return out


class PairwiseScorer:
    """4-bit QLoRA 模型：对 (frames, prompt) 输出标量质量分（用末位 token 的 logit 组合出期望分数）。"""

    def __init__(self, model_name: str, *, lora_r: int = 8, lora_alpha: int = 16,
                 lora_dropout: float = 0.05, max_frames: int = 8, trainable: bool = True):
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig

        self.torch = torch
        self.max_frames = max_frames
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model_type = ""
        cfg = Path(model_name) / "config.json"
        if cfg.exists():
            model_type = str(json.loads(cfg.read_text(encoding="utf-8")).get("model_type", ""))
        if "qwen3" in model_type.lower() or "qwen3-vl" in model_name.lower():
            from transformers import Qwen3VLForConditionalGeneration as ModelCls
        else:
            from transformers import Qwen2_5_VLForConditionalGeneration as ModelCls

        self.processor = AutoProcessor.from_pretrained(model_name)
        kwargs: dict[str, Any] = {
            "quantization_config": bnb,
            "torch_dtype": torch.bfloat16,
            "device_map": "auto",
        }
        if "qwen3" in model_type.lower() or "qwen3-vl" in model_name.lower():
            kwargs["use_kernels"] = False
        self.model = ModelCls.from_pretrained(model_name, **kwargs)

        if trainable:
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

            self.model = prepare_model_for_kbit_training(self.model, use_gradient_checkpointing=True)
            lcfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            )
            self.model = get_peft_model(self.model, lcfg)
            self.model.gradient_checkpointing_enable()
            self.model.enable_input_require_grads()
        self.model.train(trainable)

    def _digit_token_ids(self) -> dict[int, list[int]]:
        """取 '1'..'5' 的 token id（兼容前面带空格的变体）。"""
        tok = self.processor.tokenizer
        out: dict[int, list[int]] = {}
        for d in range(1, 6):
            ids = set()
            for s in (str(d), " " + str(d)):
                enc = tok(s, add_special_tokens=False).input_ids
                if len(enc) == 1:
                    ids.add(int(enc[0]))
            out[d] = sorted(ids)
        return out

    def score_logits(self, imgs, prompt: str) -> "Any":
        """返回 5 个分数 token 的 logits（shape [5]）。"""
        torch = self.torch
        msgs = build_messages(prompt, len(imgs))
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=imgs, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        out = self.model(**inputs)
        logits = out.logits[0, -1, :]
        ids = self._digit_token_ids()
        vals = []
        for d in range(1, 6):
            cand = ids.get(d) or []
            vals.append(torch.max(logits[cand]) if cand else torch.tensor(-1e4, device=logits.device))
        return torch.stack(vals)

    def expected_score(self, imgs, prompt: str) -> float:
        torch = self.torch
        with torch.no_grad():
            v = self.score_logits(imgs, prompt)
            p = torch.softmax(v.float(), dim=0)
            weights = torch.arange(1, 6, device=p.device, dtype=p.dtype)
            return float((p * weights).sum().item())


def _auc(y: list[int], s: list[float]) -> float:
    """秩和法 AUC（避免依赖 sklearn，远程 GPU 环境可能没装）。"""
    pairs = sorted(zip(s, y))
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    pos = sum(1 for _, label in pairs if label == 1)
    neg = len(pairs) - pos
    if pos == 0 or neg == 0:
        return None
    rank_sum_pos = sum(r for r, (_, label) in zip(ranks, pairs) if label == 1)
    return round((rank_sum_pos - pos * (pos + 1) / 2) / (pos * neg), 4)


def bt_loss(scorer: PairwiseScorer, frames_w, frames_l, prompt: str):
    """Bradley-Terry 损失：-log sigmoid(E[s_w] - E[s_l])。"""
    torch = scorer.torch
    w = torch.softmax(scorer.score_logits(frames_w, prompt).float(), dim=0)
    l = torch.softmax(scorer.score_logits(frames_l, prompt).float(), dim=0)
    weights = torch.arange(1, 6, device=w.device, dtype=w.dtype)
    sw = (w * weights).sum()
    sl = (l * weights).sum()
    return -torch.nn.functional.logsigmoid(sw - sl)


def _pairwise_acc(rows: list[dict], by_id: dict[str, dict]) -> dict | None:
    """同 clip 内两两比较：score 大小关系与 teacher_quality 是否一致。"""
    by_clip: dict[str, list[dict]] = {}
    for r in rows:
        cid = by_id.get(r["cand_id"], {}).get("clip_id") or r["cand_id"].split("__")[0]
        by_clip.setdefault(cid, []).append(r)
    n_cmp = n_ok = 0
    for group in by_clip.values():
        if len(group) < 2:
            continue
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                qa = by_id.get(a["cand_id"], {}).get("labels", {}).get("teacher_quality")
                qb = by_id.get(b["cand_id"], {}).get("labels", {}).get("teacher_quality")
                if qa is None or qb is None or qa == qb:
                    continue
                n_cmp += 1
                if (a["score"] - b["score"]) * (qa - qb) > 0:
                    n_ok += 1
    if n_cmp == 0:
        return None
    return {"n": n_cmp, "acc": round(n_ok / n_cmp, 4)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default="data/processed/points.jsonl")
    ap.add_argument("--prefs", default="data/processed/prefs.jsonl")
    ap.add_argument("--out", default="results/models/vlm_lora_p3")
    ap.add_argument("--model", default=None, help="默认读 VIDEOQC_VLM_MODEL")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-pairs", type=int, default=2000, help="0 表示用全部 train 偏好对")
    ap.add_argument("--max-frames", type=int, default=8)
    ap.add_argument("--accum", type=int, default=8, help="梯度累积步数")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--limit-eval", type=int, default=0)
    ap.add_argument("--eval-all-variants", action="store_true",
                    help="评估全部候选（默认只评估原片，按 split 报 AUC）")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--resume-adapter", default="", help="从已保存的 adapter 继续训练")
    ap.add_argument("--ckpt-every", type=int, default=200, help="每多少 step 存一次 adapter 快照（0=不存）")
    ap.add_argument("--cache-cands", type=int, default=600,
                    help="抽帧 LRU 缓存容量（候选数）；全量 3936 个候选的帧约 7GB，需限制")
    ap.add_argument("--out-json", default="results/reports/reward_p3_lora.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import os

    model_name = args.model or os.environ.get("VIDEOQC_VLM_MODEL") or "Qwen/Qwen3-VL-4B-Instruct"
    points = load_jsonl(ROOT / args.points)
    prefs = load_jsonl(ROOT / args.prefs)
    by_id = {p["cand_id"]: p for p in points}
    print(f"[trackB] points={len(points)} prefs={len(prefs)} model={model_name}", flush=True)

    from videoqc.io import load_frames

    frame_cache: dict[str, Any] = {}
    cache_order: list[str] = []

    def frames_of(cand_id: str):
        if cand_id in frame_cache:
            return frame_cache[cand_id]
        p = by_id[cand_id]
        imgs = _select(load_frames(ROOT / p["video"], num_frames=16, max_side=360), args.max_frames)
        frame_cache[cand_id] = imgs
        cache_order.append(cand_id)
        # LRU：全量候选的帧常驻会吃光 31GB 内存，超限就淘汰最早的
        while args.cache_cands > 0 and len(cache_order) > args.cache_cands:
            frame_cache.pop(cache_order.pop(0), None)
        return imgs

    if args.eval_only:
        from peft import PeftModel

        scorer = PairwiseScorer(model_name, max_frames=args.max_frames, trainable=False)
        if args.adapter:
            scorer.model = PeftModel.from_pretrained(scorer.model, str(ROOT / args.adapter))
            scorer.model.eval()
    else:
        scorer = PairwiseScorer(model_name, lora_r=args.lora_r, max_frames=args.max_frames, trainable=True)
        if args.resume_adapter:
            from peft import PeftModel

            scorer.model = PeftModel.from_pretrained(scorer.model, str(ROOT / args.resume_adapter))
            scorer.model.train()
            print(f"[trackB] 从 adapter 续训 {args.resume_adapter}", flush=True)
        train_pairs = [p for p in prefs if p.get("split") == "train"]
        rng = random.Random(args.seed)
        rng.shuffle(train_pairs)
        if args.max_pairs > 0:
            train_pairs = train_pairs[: args.max_pairs]
        print(f"[trackB] train pairs={len(train_pairs)}", flush=True)

        opt = scorer.torch.optim.AdamW([p for p in scorer.model.parameters() if p.requires_grad], lr=args.lr)
        t0 = time.time()
        step = 0
        n_done = 0
        for ep in range(args.epochs):
            running = 0.0
            for i, pr in enumerate(train_pairs, 1):
                try:
                    fw = frames_of(pr["cand_a"])
                    fl = frames_of(pr["cand_b"])
                    if pr["winner_cand"] == pr["cand_a"]:
                        fw, fl = fw, fl
                    else:
                        fw, fl = fl, fw
                    loss = bt_loss(scorer, fw, fl, pr["prompt"]) / args.accum
                    loss.backward()
                except Exception as exc:  # noqa: BLE001
                    print(f"[trackB] pair {pr.get('pair_id')} 跳过: {type(exc).__name__}: {exc}", flush=True)
                    continue
                running += float(loss.item()) * args.accum
                n_done += 1
                if i % args.accum == 0:
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    step += 1
                    if step % 10 == 0:
                        elapsed = time.time() - t0
                        speed = n_done / elapsed if elapsed else 0
                        total = len(train_pairs) * args.epochs
                        eta = (total - n_done) / speed / 3600 if speed else 0
                        print(
                            f"[trackB] ep{ep} step{step} loss={running / (args.accum * 10):.4f} "
                            f"{elapsed:.0f}s {speed:.2f}pair/s done={n_done}/{total} eta={eta:.2f}h",
                            flush=True,
                        )
                        running = 0.0
                    if args.ckpt_every and step % args.ckpt_every == 0:
                        ck = ROOT / args.out / f"ckpt-step{step}"
                        ck.mkdir(parents=True, exist_ok=True)
                        scorer.model.save_pretrained(str(ck))
                        print(f"[trackB] 快照 {ck}", flush=True)
            opt.step()
            opt.zero_grad(set_to_none=True)

        out_dir = ROOT / args.out
        out_dir.mkdir(parents=True, exist_ok=True)
        scorer.model.save_pretrained(str(out_dir))
        scorer.processor.save_pretrained(str(out_dir))
        print(f"[trackB] adapter 已保存 {out_dir}", flush=True)

    # ---- 评估：test / test_unseen 上的原片排序能力 ----
    scorer.model.eval()
    rows = [p for p in points if p.get("split") in ("test", "test_unseen")]
    if not args.eval_all_variants:
        rows = [p for p in rows if p.get("variant") == "original"]
    if args.limit_eval:
        rows = rows[: args.limit_eval]
    scored: list[dict] = []
    t1 = time.time()
    for i, p in enumerate(rows, 1):
        try:
            s = scorer.expected_score(frames_of(p["cand_id"]), p["prompt"])
            scored.append({"cand_id": p["cand_id"], "split": p["split"], "variant": p["variant"],
                           "score": s, "label": int(p["labels"]["teacher_usable"]),
                           "human_sum": p.get("human_score_sum")})
        except Exception as exc:  # noqa: BLE001
            print(f"[trackB] eval {p['cand_id']} 失败: {type(exc).__name__}", flush=True)
        if i % 25 == 0:
            print(f"[trackB] eval {i}/{len(rows)} {time.time() - t1:.0f}s", flush=True)

    report: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "track": "B",
        "model": model_name,
        "adapter": str(args.out),
        "config": {"epochs": args.epochs, "max_pairs": args.max_pairs, "lora_r": args.lora_r,
                   "accum": args.accum, "lr": args.lr, "max_frames": args.max_frames,
                   "eval_all_variants": bool(args.eval_all_variants)},
        "n_scored": len(scored),
        "splits": {},
    }
    for split in ("test", "test_unseen"):
        sub = [r for r in scored if r["split"] == split]
        if len(sub) < 2 or len({r["label"] for r in sub}) < 2:
            report["splits"][split] = {"n": len(sub), "auc": None}
            continue
        entry: dict[str, Any] = {
            "n": len(sub),
            "auc": _auc([r["label"] for r in sub], [r["score"] for r in sub]),
            "label_pos_rate": round(sum(r["label"] for r in sub) / len(sub), 4),
        }
        # pairwise：同 clip 内按 score 排序，与真实 teacher_quality 的排序一致率
        pw = _pairwise_acc(sub, by_id)
        if pw is not None:
            entry["pairwise"] = pw
        orig = [r for r in sub if r["variant"] == "original"]
        if len(orig) >= 2 and len({r["label"] for r in orig}) >= 2:
            entry["auc_original_only"] = _auc([r["label"] for r in orig], [r["score"] for r in orig])
        report["splits"][split] = entry

    REPORTS.mkdir(parents=True, exist_ok=True)
    out_json = ROOT / args.out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({**report, "scored": scored}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[trackB] 报告 {out_json}", flush=True)
    print(json.dumps(report["splits"], ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
