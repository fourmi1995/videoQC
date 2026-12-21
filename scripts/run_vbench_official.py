#!/usr/bin/env python3
"""VBench 16 维 dev10 评测（远程 3080Ti 实验脚本）——官方指标部分 11 维。

运行环境：/root/vbench_env（隔离 venv + 官方 VBench 代码 /root/VBench）。
覆盖：
  - VBench 官方实现 9 维：temporal_flickering / background_consistency / subject_consistency /
    aesthetic_quality / imaging_quality / motion_smoothness / appearance_style /
    temporal_style / overall_consistency
  - dynamic_degree：沿用 VBench 阈值与公式；因官方 Dropbox RAFT 权重不可达，改用
    torchvision RAFT-Large C_T_SKHT_V2 权重
  - human_action：沿用官方 UMT ViT-L/16 模型与 sigmoid>=0.85 top5 规则；因 VideoFeedback
    prompt 不是 Kinetics-400 动作模板，用 CLIP ViT-B/32 文本相似度把 prompt 映射到最接近的
    Kinetics-400 类别作为目标动作，并保留 UMT top5 预测明细
另外 5 个 prompt 依赖维度（object_class / multiple_objects / color / scene /
spatial_relationship）由 run_vbench_proxy.py 用 Qwen2.5-VL-3B 代理实现。

用法（远程）：
  cd /root/VideoQC
  PYTHONPATH=/root/VBench /root/vbench_env/bin/python scripts/run_vbench_official.py --resume
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
VBENCH_ROOT = Path(os.environ.get("VBENCH_ROOT", "/root/VBench"))
if str(VBENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(VBENCH_ROOT))

OUT_PATH = ROOT / "results" / "reports" / "vbench_dev10_official.json"
TMP_DIR = Path("/tmp/vbench_dev10_info")
TMP_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# dev10 的 prompt 依赖辅助信息（人工按 prompt 抽取；缺失为 None/N/A）
# 说明：VideoFeedback 不是 VBench 专用 prompt 套件；这些 aux 只用于把 VBench
# 语义维度适配到任意 prompt，数值仅作工程验证，不等价官方榜单。
# ---------------------------------------------------------------------------
AUX = {
    "vf_test_6004924": {"objects": ["man"], "multiple": None, "color": None,
                         "scene": "circus", "spatial": None,
                         "style": "Lovecraft 1900s film"},
    "vf_test_1002899": {"objects": None, "multiple": None, "color": None,
                         "scene": None, "spatial": None,
                         "style": "futuristic image"},
    "vf_test_8000234": {"objects": ["shoes"], "multiple": None, "color": None,
                         "scene": None, "spatial": None,
                         "style": "melancholic cinematic"},
    "vf_test_5000831": {"objects": ["elephant"], "multiple": ["elephant", "pit"],
                         "color": None, "scene": "jungle", "spatial": None,
                         "style": "realistic wildlife photography"},
    "vf_test_4000159": {"objects": ["person"], "multiple": None, "color": None,
                         "scene": "beach", "spatial": None,
                         "style": "realistic beach photography"},
    "vf_test_0000037": {"objects": ["person"], "multiple": None, "color": None,
                         "scene": "snowy Christmas", "spatial": None,
                         "style": "2012 TV drama"},
    "vf_test_2000623": {"objects": ["sniper"], "multiple": ["sniper", "rifle"],
                         "color": None, "scene": None, "spatial": None,
                         "style": "24K cinematic cinematography"},
    "vf_test_4003452": {"objects": ["planet"], "multiple": None, "color": None,
                         "scene": "cosmos", "spatial": None,
                         "style": "mystical cosmic visual"},
    "vf_test_4000524": {"objects": ["woman"], "multiple": None,
                         "color": {"color": "purple", "object": "outfit"},
                         "scene": "fashion runway", "spatial": None,
                         "style": "futuristic fashion"},
    "vf_test_9000025": {"objects": ["bowl"], "multiple": ["bowl", "remote"],
                         "color": None, "scene": None, "spatial": None,
                         "style": "realistic tabletop photography"},
}

OFFICIAL_DIMS = [
    "temporal_flickering",
    "background_consistency",
    "subject_consistency",
    "aesthetic_quality",
    "imaging_quality",
    "motion_smoothness",
    "appearance_style",
    "temporal_style",
    "overall_consistency",
]


def load_dev10():
    """读取 dev10 clips（p0_human_init.jsonl 中有 verdict 的 clip_id）与 prompts/manifest。"""
    manifest = {}
    for line in (ROOT / "data" / "processed" / "clips.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if "clip_id" in obj:
            manifest[obj["clip_id"]] = obj
    dev_ids = []
    p0_path = ROOT / "data" / "processed" / "p0_human_init.jsonl"
    if p0_path.exists():
        for line in p0_path.read_text().splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("clip_id") and obj.get("verdict"):
                dev_ids.append(obj["clip_id"])
    if not dev_ids:
        dev_ids = list(AUX.keys())
    clips = []
    for cid in dev_ids:
        meta = manifest.get(cid, {})
        num = cid.replace("vf_test_", "")
        video = ROOT / "data" / "raw" / "videofeedback" / "videos" / f"{num}.mp4"
        clips.append({
            "clip_id": cid,
            "prompt": meta.get("prompt") or "",
            "video": str(video),
            "aux": AUX.get(cid, {}),
        })
    return clips


def _save_cache(result):
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2))


def run_official_dim(dim, clips):
    """调用 VBench 官方 compute 函数，一次处理全部 clips。"""
    from vbench.utils import init_submodules
    from vbench.temporal_flickering import compute_temporal_flickering
    from vbench.background_consistency import compute_background_consistency
    from vbench.subject_consistency import compute_subject_consistency
    from vbench.aesthetic_quality import compute_aesthetic_quality
    from vbench.imaging_quality import compute_imaging_quality
    from vbench.motion_smoothness import compute_motion_smoothness
    from vbench.appearance_style import compute_appearance_style
    from vbench.temporal_style import compute_temporal_style
    from vbench.overall_consistency import compute_overall_consistency

    fn_map = {
        "temporal_flickering": compute_temporal_flickering,
        "background_consistency": compute_background_consistency,
        "subject_consistency": compute_subject_consistency,
        "aesthetic_quality": compute_aesthetic_quality,
        "imaging_quality": compute_imaging_quality,
        "motion_smoothness": compute_motion_smoothness,
        "appearance_style": compute_appearance_style,
        "temporal_style": compute_temporal_style,
        "overall_consistency": compute_overall_consistency,
    }
    info = []
    for c in clips:
        prompt = c["prompt"]
        aux = c["aux"] or {}
        q = aux.get("style") if dim == "temporal_style" and aux.get("style") else prompt
        entry = {
            "prompt_en": q,
            "dimension": [dim],
            "video_list": [c["video"]],
            "auxiliary_info": {},
        }
        if dim == "appearance_style":
            entry["auxiliary_info"] = {
                "appearance_style": {"appearance_style": aux.get("style") or prompt}
            }
        info.append(entry)
    info_path = TMP_DIR / f"{dim}.json"
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2))

    t0 = time.time()
    sub = init_submodules([dim], local=True, read_frame=False)[dim]
    score, video_results = fn_map[dim](str(info_path), "cuda", sub)
    per_clip = {}
    for vr in video_results:
        vp = vr.get("video_path") or vr.get("video") or ""
        cid = None
        for c in clips:
            if c["video"] == vp or Path(vp).stem == Path(c["video"]).stem:
                cid = c["clip_id"]
                break
        val = float(vr.get("video_results"))
        if dim == "imaging_quality":
            # 官方 compute_imaging_quality 返回的 aggregate 除了 100，但 per-video 仍是 0-100 原始 MUSIQ
            val = val / 100.0
        if cid:
            per_clip[cid] = val
    elapsed = round(time.time() - t0, 1)
    return {"score": float(score), "per_clip": per_clip, "seconds": elapsed,
            "source": "vbench_official"}


def run_dynamic_degree(clips):
    """VBench dynamic_degree 阈值/公式（8fps 抽帧、flow 幅度 top5% 均值 > 6*(scale/256)），
    使用 torchvision RAFT-Large C_T_SKHT_V2 替代官方 Dropbox raft-things.pth。"""
    from torchvision.models.optical_flow import raft_large, Raft_Large_Weights

    def read_frames_8fps(video_path):
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 8.0
        interval = max(1, round(fps / 8))
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            frames.append(torch.from_numpy(fr).permute(2, 0, 1).float())
        cap.release()
        return frames[::interval]

    t0 = time.time()
    model = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2, progress=False).eval().to("cuda")
    per_clip, details = {}, {}
    for c in clips:
        frames = read_frames_8fps(c["video"])
        h, w = frames[0].shape[-2:]
        scale = min(h, w)
        thres = 6.0 * (scale / 256.0)
        count_num = round(4 * (len(frames) / 16.0))
        scores = []
        with torch.no_grad():
            for a, b in zip(frames[:-1], frames[1:]):
                ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
                if ph or pw:
                    a = torch.nn.functional.pad(a, (0, pw, 0, ph), mode="replicate")
                    b = torch.nn.functional.pad(b, (0, pw, 0, ph), mode="replicate")
                flow = model((a[None].to("cuda") / 255.0), (b[None].to("cuda") / 255.0))[-1]
                flo = flow[0].permute(1, 2, 0).cpu().numpy()
                rad = np.sqrt(flo[:, :, 0] ** 2 + flo[:, :, 1] ** 2)
                flat = np.sort(-rad.flatten())
                cut = max(1, int(flat.size * 0.05))
                scores.append(float(np.mean(np.abs(flat[:cut]))))
        cnt = sum(1 for s in scores if s > thres)
        per_clip[c["clip_id"]] = float(cnt >= count_num)
        details[c["clip_id"]] = {
            "dynamic": bool(cnt >= count_num),
            "num_frames": len(frames),
            "n_pairs": len(scores),
            "threshold": round(thres, 2),
            "count_num": count_num,
            "n_above": cnt,
            "flow_top5_mean": [round(s, 2) for s in scores],
        }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    score = float(np.mean(list(per_clip.values()))) if per_clip else 0.0
    return {"score": score, "per_clip": per_clip, "details": details,
            "seconds": round(time.time() - t0, 1),
            "source": "vbench_formula_torchvision_raft"}


def run_human_action(clips):
    """VBench human_action（UMT ViT-L/16, top5 sigmoid>=0.85）+ 自动 prompt→Kinetics400 目标映射。"""
    import clip
    from timm.models import create_model
    from vbench.utils import init_submodules, load_video
    from vbench.third_party.umt.datasets.video_transforms import (
        Compose, Resize, CenterCrop, Normalize,
    )
    from vbench.third_party.umt.datasets.volume_transforms import ClipToTensor
    from vbench.third_party.umt.models.modeling_finetune import vit_large_patch16_224  # noqa: F401

    t0 = time.time()
    umt_path = init_submodules(["human_action"], local=True, read_frame=False)["human_action"][0]
    cat_file = VBENCH_ROOT / "vbench" / "third_party" / "umt" / "kinetics_400_categories.txt"
    cat_dict = {}
    for line in cat_file.read_text().splitlines():
        if "\t" in line:
            cat, number = line.split("\t")
            cat_dict[number] = cat.strip().lower()
    keys = sorted(cat_dict, key=lambda x: int(x))
    cats = [cat_dict[k] for k in keys]

    # 1) CLIP text mapping: prompt -> closest Kinetics-400 action category
    clip_path = Path.home() / ".cache" / "vbench" / "clip_model" / "ViT-B-32.pt"
    clip_model, _ = clip.load(str(clip_path), device="cuda")
    text_prompts = [f"a person is {cat}" for cat in cats]
    tokens = clip.tokenize(text_prompts).to("cuda")
    with torch.no_grad():
        text_feat = clip_model.encode_text(tokens)
        text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
    target_map = {}
    for c in clips:
        tok = clip.tokenize([c["prompt"]]).to("cuda")
        with torch.no_grad():
            pf = clip_model.encode_text(tok)
            pf = pf / pf.norm(dim=-1, keepdim=True)
            sims = (pf @ text_feat.T)[0]
            idx = int(sims.argmax())
        target_map[c["clip_id"]] = cats[idx]
    del clip_model
    torch.cuda.empty_cache()

    # 2) UMT inference
    state_dict = torch.load(umt_path, map_location="cpu")
    model = create_model(
        "vit_large_patch16_224", pretrained=False, num_classes=400,
        all_frames=16, tubelet_size=1, use_learnable_pos_emb=False,
        fc_drop_rate=0., drop_rate=0., drop_path_rate=0.2,
        attn_drop_rate=0., drop_block_rate=None, use_checkpoint=False,
        checkpoint_num=16, use_mean_pooling=True, init_scale=0.001,
    )
    data_transform = Compose([
        Resize(256, interpolation="bilinear"),
        CenterCrop(size=(224, 224)),
        ClipToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    model = model.to("cuda")
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    per_clip, details = {}, {}
    for c in clips:
        images = load_video(c["video"], data_transform, num_frames=16).unsqueeze(0).to("cuda")
        with torch.no_grad():
            logits = torch.sigmoid(model(images))
            probs, indices = torch.topk(logits, 5, dim=1)
        idxs = indices.squeeze().tolist()
        probs = [round(float(p), 4) for p in probs.squeeze().tolist()]
        top5 = [{"label": cat_dict[str(i)], "prob": p} for i, p in zip(idxs, probs)]
        cat_ls = [t["label"] for t in top5 if t["prob"] >= 0.85]
        target = target_map[c["clip_id"]]
        hit = target in cat_ls
        per_clip[c["clip_id"]] = float(hit)
        details[c["clip_id"]] = {
            "target_action": target,
            "hit": bool(hit),
            "top5": top5,
            "above_0.85": cat_ls,
        }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    score = float(np.mean(list(per_clip.values()))) if per_clip else 0.0
    return {"score": score, "per_clip": per_clip, "details": details,
            "seconds": round(time.time() - t0, 1),
            "source": "vbench_human_action_umt_clip_target_map"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dims", default="", help="comma separated subset, optional")
    args = ap.parse_args()

    clips = load_dev10()
    print(f"dev10 clips: {[c['clip_id'] for c in clips]}", flush=True)
    result = {"dims": {}}
    if args.resume and OUT_PATH.exists():
        result = json.loads(OUT_PATH.read_text())
        result.setdefault("dims", {})

    todo = args.dims.split(",") if args.dims else (OFFICIAL_DIMS + ["dynamic_degree", "human_action"])
    for dim in todo:
        if dim in result["dims"] and args.resume:
            print(f"skip {dim}", flush=True)
            continue
        t = time.time()
        try:
            if dim == "dynamic_degree":
                res = run_dynamic_degree(clips)
            elif dim == "human_action":
                res = run_human_action(clips)
            else:
                res = run_official_dim(dim, clips)
            result["dims"][dim] = res
            print(f"OK {dim} score={res['score']:.4f} "
                  f"per={ {k: round(v,4) for k,v in res['per_clip'].items()} } "
                  f"time={time.time()-t:.1f}s", flush=True)
        except Exception as e:
            traceback.print_exc()
            result["dims"][dim] = {"error": f"{type(e).__name__}: {e}"}
            print(f"FAIL {dim}: {type(e).__name__}: {e}", flush=True)
        _save_cache(result)
        gc.collect()
        torch.cuda.empty_cache()
    print("DONE", str(OUT_PATH), flush=True)


if __name__ == "__main__":
    main()
