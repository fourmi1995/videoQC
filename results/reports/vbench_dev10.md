# VBench 16 维指标在 dev10 上的测试报告（RTX 3080 Ti）

> 数据：VideoFeedback P1 子集 dev10（10 条，5 usable / 5 bad，当前 `p0_human_init.jsonl`）
> 环境：远程 RTX 3080 Ti 11.6GB · 官方 VBench 代码 + 隔离 venv（`/root/vbench_env`，timm 1.0.12）+ py312 Qwen2.5-VL-3B-Instruct 4-bit
> 原始结果：[vbench_dev10_official.json](vbench_dev10_official.json)（11 维官方实现）、[vbench_dev10_proxy.json](vbench_dev10_proxy.json)（5 维 Qwen 代理，含逐帧布尔明细）
> 用时：官方 11 维合计 74.1s（模型权重已预先缓存；不含下载/环境准备），Qwen 代理约 90s + 模型加载

## 1. 16 维汇总

| 维度 | 中文 | dev10 均值 | 覆盖 | 最小–最大 | 实现/口径 |
|---|---|---:|---:|---|---|
| `subject_consistency` | 主体一致性 | 0.9117 | 10/10 | 0.562–0.989 | VBench 官方 |
| `background_consistency` | 背景一致性 | 0.9351 | 10/10 | 0.776–0.981 | VBench 官方 |
| `temporal_flickering` | 时序闪烁 | 0.9264 | 10/10 | 0.672–0.996 | VBench 官方 |
| `motion_smoothness` | 运动平滑 | 0.9457 | 10/10 | 0.696–0.996 | VBench 官方 |
| `dynamic_degree` | 动态程度 | 0.7000 | 10/10 | 0.000–1.000 | VBench 公式 + torchvision RAFT |
| `aesthetic_quality` | 美学质量 | 0.5181 | 10/10 | 0.292–0.665 | VBench 官方 |
| `imaging_quality` | 成像质量 | 0.5976 | 10/10 | 0.455–0.701 | VBench 官方 |
| `object_class` | 物体类别 | 0.7361 | 9/10 | 0.000–1.000 | Qwen2.5-VL-3B 代理 |
| `multiple_objects` | 多物体 | 0.0833 | 3/10 | 0.000–0.250 | Qwen2.5-VL-3B 代理 |
| `human_action` | 人物动作 | 0.1000 | 10/10 | 0.000–1.000 | VBench UMT + CLIP 目标映射 |
| `color` | 颜色 | 0.9375 | 1/10 | 0.938–0.938 | Qwen2.5-VL-3B 代理 |
| `spatial_relationship` | 空间关系 | **N/A** | 0/10 | — | qwen2.5-vl-3b-4bit_frame_proxy（无适用 prompt） |
| `scene` | 场景 | 0.6146 | 6/10 | 0.000–1.000 | Qwen2.5-VL-3B 代理 |
| `appearance_style` | 外观风格 | 0.2441 | 10/10 | 0.201–0.306 | VBench 官方 |
| `temporal_style` | 时序风格 | 0.1482 | 10/10 | 0.082–0.185 | VBench 官方 |
| `overall_consistency` | 整体一致性 | 0.2052 | 10/10 | 0.143–0.279 | VBench 官方 |

## 2. 逐条结果（官方实现 11 维）

| clip_id | verdict | 人工标签 | subj | bg | flicker | motion | dynamic | aesthetic | imaging | human | appear | t_style | overall |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vf_test_6004924` | bad | subject_drift,flicker | 0.562 | 0.776 | 0.672 | 0.696 | 1.000 | 0.400 | 0.455 | 0.000 | 0.264 | 0.179 | 0.202 |
| `vf_test_1002899` | bad | subject_drift | 0.926 | 0.929 | 0.893 | 0.943 | 1.000 | 0.556 | 0.701 | 0.000 | 0.201 | 0.082 | 0.173 |
| `vf_test_8000234` | bad | subject_drift | 0.830 | 0.890 | 0.928 | 0.958 | 1.000 | 0.292 | 0.534 | 0.000 | 0.218 | 0.134 | 0.217 |
| `vf_test_5000831` | bad | semantic_mismatch | 0.989 | 0.976 | 0.992 | 0.994 | 0.000 | 0.593 | 0.689 | 0.000 | 0.235 | 0.155 | 0.185 |
| `vf_test_4000159` | bad | semantic_mismatch | 0.968 | 0.954 | 0.977 | 0.985 | 1.000 | 0.568 | 0.672 | 0.000 | 0.265 | 0.185 | 0.205 |
| `vf_test_0000037` | usable | - | 0.985 | 0.981 | 0.996 | 0.996 | 0.000 | 0.665 | 0.623 | 0.000 | 0.240 | 0.115 | 0.228 |
| `vf_test_2000623` | usable | - | 0.973 | 0.967 | 0.917 | 0.939 | 1.000 | 0.626 | 0.648 | 0.000 | 0.229 | 0.130 | 0.234 |
| `vf_test_4003452` | usable | - | 0.981 | 0.978 | 0.993 | 0.995 | 0.000 | 0.452 | 0.470 | 0.000 | 0.244 | 0.156 | 0.186 |
| `vf_test_4000524` | usable | - | 0.942 | 0.961 | 0.922 | 0.963 | 1.000 | 0.536 | 0.669 | 1.000 | 0.306 | 0.177 | 0.279 |
| `vf_test_9000025` | usable | - | 0.946 | 0.938 | 0.974 | 0.988 | 1.000 | 0.493 | 0.514 | 0.000 | 0.251 | 0.170 | 0.143 |

## 3. 逐条结果（语义代理 5 维，Qwen2.5-VL-3B）

| clip_id | verdict | 人工标签 | object_class | multiple_objects | color | scene | spatial |
|---|---|---|---:|---:|---:|---:|---:|
| `vf_test_6004924` | bad | subject_drift,flicker | 0.750 | — | — | 0.062 | — |
| `vf_test_1002899` | bad | subject_drift | — | — | — | — | — |
| `vf_test_8000234` | bad | subject_drift | 0.250 | — | — | — | — |
| `vf_test_5000831` | bad | semantic_mismatch | 0.750 | 0.000 | — | 0.750 | — |
| `vf_test_4000159` | bad | semantic_mismatch | 0.875 | — | — | 0.875 | — |
| `vf_test_0000037` | usable | - | 1.000 | — | — | 0.000 | — |
| `vf_test_2000623` | usable | - | 1.000 | 0.000 | — | — | — |
| `vf_test_4003452` | usable | - | 0.000 | — | — | 1.000 | — |
| `vf_test_4000524` | usable | - | 1.000 | — | 0.938 | 1.000 | — |
| `vf_test_9000025` | usable | - | 1.000 | 0.250 | — | — | — |

## 4. 口径与偏差说明（必读）

1. **官方实现 9 维**：`temporal_flickering`、`background_consistency`、`subject_consistency`、`aesthetic_quality`、`imaging_quality`、`motion_smoothness`、`appearance_style`、`temporal_style`、`overall_consistency` 直接调用 VBench 仓库函数；模型权重：DINO ViT-B/16、OpenAI CLIP ViT-B/32 & ViT-L/14、LAION aesthetic linear、MUSIQ-SPAQ、AMT-S、ViCLIP FLT。
2. **`dynamic_degree`**：沿用官方 8fps 抽帧、flow 幅度 top-5% 均值阈值 `6*(scale/256)`、`count_num=round(4*n/16)` 规则；官方 Dropbox `raft-things.pth` 不可达，改用 torchvision `raft_large_C_T_SKHT_V2` 权重。
3. **`human_action`**：官方 UMT ViT-L/16 + 16 帧 + sigmoid≥0.85 top-5。VBench 用文件名/prompt 里的 Kinetics-400 动作标签做精确匹配；VideoFeedback prompt 不是 K400 模板，故用 CLIP ViT-B/32 文本相似度为每条 clip 选最接近的 K400 类别作为目标，明细见附录。该维度对任意 prompt 不具可靠性（10 条中仅 `4000524` 命中，目标为 CLIP 映射的 `robot dancing`）。
4. **5 个语义维度**：官方依赖 GRiT（object/multiple/color/spatial）与 Tag2Text（scene）且需要 VBench 专用 prompt 的 auxiliary_info；detectron2 在当前 py3.12/torch2.13 环境无法编译/安装，故用 Qwen2.5-VL-3B 4-bit 对 16 帧逐帧回答 true/false 代理（4 帧一批），按 VBench 的 frame success rate 汇总；color 按“目标物体出现帧中颜色正确比例”。`spatial_relationship` 在 dev10 prompt 中没有显式空间关系 → N/A（覆盖 0/10）。
5. **`temporal_flickering` 非静态数据 caveat**：VBench 只在其静态 prompt（still/frozen）上使用该指标，帧间 MAE 反映“不动的程度”；对运动视频会把正常运动算成 flicker，因此这里 0.67–0.99 只宜做相对比较（`6004924` 最低 0.672，与人工 flicker 标签一致）。
6. **`appearance_style` / `temporal_style` / `overall_consistency`**：不是 VBench 标准 prompt 套件；`appearance_style` 与 `temporal_style` 使用按 prompt 人工抽取的 style 短语作为 query，`overall_consistency` 用完整 prompt。VBench 官方 `temporal_style` 与 `overall_consistency` 代码相同（均 ViCLIP + 文本 query），在 VBench 中靠**不同 prompt 套件**区分；任意 prompt 下把 temporal_style query 换成 style 短语以作区分。ViCLIP/CLIP 相似度绝对值偏低（~0.15–0.24）是正常量纲。
7. **`imaging_quality`**：官方 aggregate 除以 100，但 per-video 返回原始 0–100 MUSIQ；本报告 per-clip 统一除以 100，与 aggregate 口径一致。

## 5. 观察（n=10，仅方向性）

- **VBench 的时序/主体一致性对 `6004924`（人工：subject_drift + flicker）最敏感**：`subject_consistency=0.562`、`background_consistency=0.776`、`temporal_flickering=0.672`、`motion_smoothness=0.696`，四项均为 10 条最低；`8000234`（subject_drift）的 `subject_consistency=0.830` 为第二低。说明官方 DINO/CLIP 帧间一致性在我们的视频上方向正确。
- **语义维度未被官方通用指标捕获**：`5000831`、`4000159`（人工 semantic_mismatch）在 subject/background/motion 等维度均接近 0.95–0.99，与 usable 无明显差异；与 T3.1 CLIP-I 的结论一致，语义错配需要 VLM rubric/人工，不是帧一致性指标能解决的。
- **`dynamic_degree` 二值分布（7/10 动态）**：判为静态的 3 条为 `5000831`（大象在坑里缓慢挣扎）、`0000037`（两人对话近景）、`4003452`（宇宙缓慢运动），符合直观；它只说明“是否动”，不等于质量。
- **`human_action` 0.10 不可用**：仅 `4000524` 命中，且 CLIP 映射目标是 `robot dancing`（并非 prompt 的真实动作）；VBench 动作维度需 prompt 本身就是 Kinetics-400 动作，不适合直接迁移到自由 prompt。
- **代理维度覆盖低、噪声大**：object_class 覆盖 9/10、scene 6/10、multiple_objects 3/10、color 1/10、spatial 0/10；Qwen2.5-VL-3B 的逐帧布尔判定很粗糙（例如 `5000831` multiple=0、`9000025` multiple=0.25，可能低估共现/受镜头切换影响），只能作为链路验证，不能作为语义质量结论。
- **整体看**：11 个官方实现维度在 3080Ti 上全部跑通，单条约 2–8s/维；16 维中 15 维有数值、1 维 N/A。可作为 VideoQC 的上游参考实现/弱特征，但正式结论仍应以 VideoQC 已有的 T1–T7 + 人工标注为主。

## 附录：`human_action` 逐条 CLIP 目标动作与 UMT top-5

- `vf_test_6004924`：CLIP 目标=`walking the dog`，命中=False；UMT top5: whistling(0.9972), dancing charleston(0.9966), tap dancing(0.9958), smoking(0.984), swinging legs(0.9816)
- `vf_test_1002899`：CLIP 目标=`shaking head`，命中=False；UMT top5: reading book(0.9998), writing(0.989), sniffing(0.9744), bookbinding(0.9727), reading newspaper(0.9611)
- `vf_test_8000234`：CLIP 目标=`recording music`，命中=False；UMT top5: tap dancing(0.9954), shining shoes(0.9935), bookbinding(0.9929), bending metal(0.9914), cleaning shoes(0.9888)
- `vf_test_5000831`：CLIP 目标=`riding elephant`，命中=False；UMT top5: hugging(0.9957), kissing(0.9933), petting animal (not cat)(0.9809), climbing tree(0.9725), feeding birds(0.9253)
- `vf_test_4000159`：CLIP 目标=`blasting sand`，命中=False；UMT top5: salsa dancing(0.9996), stretching arm(0.9957), yoga(0.9922), robot dancing(0.9914), dancing macarena(0.987)
- `vf_test_0000037`：CLIP 目标=`shaking head`，命中=False；UMT top5: tai chi(0.9997), answering questions(0.9884), celebrating(0.9841), shaking hands(0.9746), yoga(0.972)
- `vf_test_2000623`：CLIP 目标=`playing bagpipes`，命中=False；UMT top5: playing paintball(0.9942), crying(0.9864), marching(0.9556), archery(0.9382), hugging(0.914)
- `vf_test_4003452`：CLIP 目标=`shaking head`，命中=False；UMT top5: brush painting(0.999), spray painting(0.9972), spinning poi(0.9039), contact juggling(0.8928), spraying(0.8799)
- `vf_test_4000524`：CLIP 目标=`robot dancing`，命中=True；UMT top5: tap dancing(0.9984), smoking(0.9812), belly dancing(0.9802), salsa dancing(0.9591), robot dancing(0.9587)
- `vf_test_9000025`：CLIP 目标=`using remote controller (not gaming)`，命中=False；UMT top5: tossing coin(0.9993), washing feet(0.9959), playing organ(0.9841), setting table(0.9651), singing(0.9613)

## 复跑命令（远程 3080Ti）

```bash
cd /root/VideoQC
# 官方 11 维（需 /root/VBench 与 /root/.cache/vbench 权重）
PYTHONPATH=/root/VBench /root/vbench_env/bin/python scripts/run_vbench_official.py --resume
# Qwen2.5-VL-3B 代理 5 维
VIDEOQC_VLM_MODEL=/model/ModelScope/Qwen/Qwen2.5-VL-3B-Instruct /usr/local/miniconda3/envs/py312/bin/python scripts/run_vbench_proxy.py --resume
# 合并报告（本地或远程均可；路径相对仓库根）
python3 scripts/merge_vbench_report.py
```