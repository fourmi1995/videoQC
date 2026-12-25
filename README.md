# VideoQC

视频生成质量评分与偏好奖励模型工具（本地运行、低 API 成本）。

> **当前状态：P0–P6 全链路跑通（2026-12-25 3080Ti 实跑）**。P1 指标层（13 维 + Qwen3-VL + VideoScore gate），**246 条原片已全部跑过 T3.2 rubric + VideoScore-v1.1**（VLM 成功 **246** / VS 成功 **246**，VideoScore vs 人工总分 ρ=**0.785**）；P2 原片扩到 **246 条**、**3936 pointwise / 17622 pairwise**，**VLM teacher 全覆盖**（agent 逐张审阅 4 帧 contact sheet）+ **Qwen3-VL-4B 第三方交叉验证**（246 条，usable 一致率 0.756 / κ=0.218）；P3 特征融合 GBDT reward（test AUC **0.811** / 未见生成器 **0.805**，pairwise **0.853 / 0.845**，VLM 特征已补齐到变体侧 3936/3936）+ Platt/isotonic 校准 + 双标签口径对照 + **Track B QLoRA 两版**（Qwen3-VL-4B 4-bit：v1 test AUC 0.596 仅评原片；**v2 加强版** test 0.787 / **unseen 0.824 反超 GBDT 的 0.805**）；P4 Best-of-N（246×16 候选池，compute-optimal N≈4，N=16 reward 真实质量 **3.240**）+ reward hacking 实验 + **VLM-as-reward 负结果**（3936 候选全打分，ρ=0.183，N=16 质量 1.650 低于 random，证明单靠 VLM 打分失效）+ 规则表；P5 HTTP 服务 + Gradio 脚手架 + 榜单 + 技术报告；**P6 图像端 mini GRPO 已实跑**（SDXL UNet LoRA r=4，200 步 / 43 分钟：reward 0.620→0.637，人眼 6/8 改善但训练用 aesthetic 反降，暴露「reward 自身指错方向」）。剩余：人工 pairwise 金标、VBench 扩样。

## 30 秒上手

```bash
# 1) 安装（本地 CPU 指标；系统需 ffmpeg / ffprobe）
pip install -e ".[metrics]"
python -m videoqc score data/raw/videofeedback/videos/1001366.mp4 \
  --prompt "logo design for vegitable and fruits selling company" --json /tmp/one.json
# -> 六维/十三维 raw + normalized (0–1) + flag + decision + suggested_actions

# 2) HTTP 服务（无 FastAPI 也能跑：标准库 http.server 兼容模式）
python -m videoqc score --help            # CLI 帮助
python -m videoqc.serve.app --http 8080   # GET /health · POST /v1/score · POST /v1/score/batch
curl -s localhost:8080/health | python -m json.tool

# 3) 一键复现 P3/P4 报告（需先产出 data/processed/points.jsonl，见 docs/report.md §6）
python scripts/train_reward.py && python scripts/run_bon.py
```

> 已有产出直接看：**项目复盘 [`docs/retrospective.md`](docs/retrospective.md)**（目标/任务/数据量/踩坑/实验解读）、P3 [`reward_p3_vlm.md`](results/reports/reward_p3_vlm.md)、P4 [`bon_vlm.md`](results/reports/bon_vlm.md)、VLM 标注 [`p2_vlm_annotation_report.md`](results/reports/p2_vlm_annotation_report.md)、榜单 [`results/leaderboard.md`](results/leaderboard.md)、技术报告 [`docs/report.md`](docs/report.md)、规则表 [`docs/bon_rules.md`](docs/bon_rules.md)、数据卡 [`docs/dataset_card.md`](docs/dataset_card.md)。

---

## 详细状态（P1）

> P1 链路全量跑通（2026-12-22），样本 60 条；T3.2（Qwen3-VL-4B）+ VideoScore-v1.1 已接入主评估，v0.8 decision（T1.2 主导 + T3.1 语义短路 + VideoScore fallback gate）端到端生效
> 最新全量（3080Ti，60 条，`--vlm-semantic --videoscore`，1344.7s）：decision **accept 32 / retry 23 / reject 5**；bad(hs≤10) 召回 20/24、good accept 28/36、binary accuracy 0.800；VideoScore mean vs human_sum ρ=**0.816**，4 条 gate 改写与离线模拟完全一致。报告：[`results/reports/p1_report_full_all60.md`](results/reports/p1_report_full_all60.md) / [`p1_scores_full_all60.json`](results/reports/p1_scores_full_all60.json)。争议样本人工复核 12 条见 [`results/reports/dispute_review_v1.md`](results/reports/dispute_review_v1.md)。
> 已知限制：`artifact_level` 不可用作画质指标（evidence-first 下 52/59 条 evidence 写「无伪影」仍打 5，已停止由其推导 `low_quality`、不参与 decision）；T5 OCR 延后（60 条里仅 1–2 条含文字）；语义维度 vs 人工 ρ 0.17–0.25 仅作弱特征。下一篇：P2 偏好数据（降质候选 + teacher 标注）。
> 已从开源数据集 **VideoFeedback**（Apache-2.0）拉取 **60 条**视频 → 写 manifest → 指标打分 → 自动报告；
> T1/T4/T6 像素域指标已实现；T2.1/T2.2/T3.1 用 CLIP ViT-B/32 在 CPU 实现（缺 torch/权重时自动降级 `unavailable`）；T3.2 已把 **VLM 4-bit 语义检测（`prompt_alignment≤2 → semantic_mismatch`）合并进主评估脚本**（默认关闭，`--vlm-semantic` 开启）；**帧数/采样数/模型由 `configs/metrics.yaml` 的 `vlm_judge` 决定，当前为 8 帧 + 1 采样 + evidence-first（Qwen3-VL-8B-Instruct 默认，可用 `VIDEOQC_VLM_MODEL` 覆盖）**；T5.1 OCR CER 已用系统 tesseract 实现（仅 prompt 含要渲染的文字时适用，否则 `not_applicable`）。
> P0 人工初判 10 条已完成并据此临时校准 `frozen`/`exposure` 阈值（[`results/reports/p0_human_init_summary.md`](results/reports/p0_human_init_summary.md)）；标注已迁移到**多标签 schema v2.0** 并结合真实 mp4 抽帧完成 10 条 v2 复评（primary/secondary/candidate + 证据 + 1–5 rubric；v2 verdict usable 5/fixable 0/bad 5，见 [`results/reports/p0_human_init_v2_sheet.md`](results/reports/p0_human_init_v2_sheet.md)，规范见 [`docs/annotation_guide.md`](docs/annotation_guide.md)，待人工确认与二标）；
> dev10：T2.1 区分 `subject_drift` vs `usable` AUC=0.875，T3.1 CLIP-I 未检出动作级 `semantic_mismatch`（[`results/reports/p1_t2t3_dev10.md`](results/reports/p1_t2t3_dev10.md)）；T3.2 Qwen2.5-VL-3B 零样本区分度不足（AUC=0.50、未检出 `5000831`，[`p1_vlm_dev10.md`](results/reports/p1_vlm_dev10.md)）；改用 **Qwen3-VL-4B + 12 帧 + 3 采样 + 先证据后打分** 复测：`prompt_alignment` 与数据集人工对齐分层 AUC=1.0、`5000831` 检出、usable 无误杀，但主体一致性 AUC=0.625 仍弱（[`p1_vlm_dev10_qwen3vl4b.md`](results/reports/p1_vlm_dev10_qwen3vl4b.md)）。

## 这是什么

给一段视频（可选 prompt / 参考图），输出多维质量分、失败原因与建议动作；后续训练小 reward 模型对多个候选排序（Best-of-N）。
完整计划见仓库外的 `VideoQC_项目执行方案.md`；指标口径见 [`docs/metric_definitions.md`](docs/metric_definitions.md)；常用生成评测指标（IS / FID / FVD / CLIPSIM）术语与口径边界见 [`docs/metric_glossary.md`](docs/metric_glossary.md)；论文知识点总览见 [`docs/reading_notes.md`](docs/reading_notes.md)，9 篇单篇精读见 [`docs/papers/`](docs/papers/)。

## 硬件假设

- 主力：**RTX 3080 Ti / 3090 12G**（sm_86，可用约 11.5GB），峰值 ≤ 10GB；
- 辅助：Mac（CPU）跑数据处理、像素域指标、报告，以及 CLIP ViT-B/32 的 T2/T3 CPU 推理；
- 重模型（DINO / Qwen2.5-VL 3B 4-bit / OCR）放 GPU 机器；
- API 费用：$0（可选闭源对比另计）。

## 快速开始

```bash
# 1) 安装（本地 CPU 指标需要 scikit-image / scipy；系统需有 ffmpeg / ffprobe）
pip install -e ".[metrics]"
# macOS 如缺 ffmpeg: brew install ffmpeg

# 1b) 可选：启用 T2.1 / T2.2 / T3.1（CLIP）
pip install torch transformers
# 默认模型 openai/clip-vit-base-patch32（约 605MB）；可用环境变量指定本地目录/其他权重：
export VIDEOQC_CLIP_MODEL=/path/to/clip-vit-base-patch32
# 缺 torch/权重时 pipeline 自动把这些维度标为 unavailable，不影响 T1/T4/T6

# 2) 拉取开源数据集子集（默认走 hf-mirror.com，远程 ZIP 按需读取 + 并发下载，只下选中的 60 条）
python scripts/fetch_videofeedback_subset.py --n 60 --seed 42 --workers 8
# -> data/raw/videofeedback/videos/*.mp4   （约 18MB；视频不入库）
# -> data/processed/clips.jsonl            （manifest，入库）

# 3) 单条打分
python -m videoqc score data/raw/videofeedback/videos/1001366.mp4 \
    --prompt "logo design for vegitable and fruits selling company" --json /tmp/one.json

# 4) 批量跑 P1 主评估报告（60 条，像素域 T1/T4/T6；启用 CLIP 后同时产出 T2.1/T3.1）
python scripts/run_p1_report.py
# -> results/reports/p1_report.md + results/reports/p1_scores.json

# 4a) 全链路推荐用法：+ T3.2（Qwen3-VL-4B）+ VideoScore-v1.1 fallback gate（需 GPU/权重；60 条约 22 分钟）
python scripts/run_p1_report.py --manifest data/processed/clips.jsonl --vlm-semantic --videoscore \
  --out-json results/reports/p1_scores_full_all60.json --out-md results/reports/p1_report_full_all60.md
# VideoScore 单独开关：--videoscore / score_video(..., videoscore=True) / export VIDEOQC_ENABLE_VIDEOSCORE=1

# 4b) 主评估 + Qwen3-VL-8B 语义检测（需 GPU/权重；60 条约 40 分钟，dev10 约 7 分钟）
VIDEOQC_VLM_MODEL=/model/ModelScope/Qwen/Qwen3-VL-8B-Instruct \
  python scripts/run_p1_report.py --vlm-semantic
# 单条 CLI：python -m videoqc score <video> --prompt "..." --vlm
# 阈值：configs/metrics.yaml v0.5（T3.2 flag_below=2.5 → prompt_alignment≤2 判 semantic_mismatch；T2.1 flag_below=0.976）

# 5) T2/T3 dev10 验证（仅对 P0 已人工初判的 10 条）
python scripts/run_t2t3_dev.py
# -> results/reports/p1_t2t3_dev10.md + results/reports/p1_t2t3_dev10.json

# 5b) T3.2 VLM rubric dev10（默认 Qwen3-VL-8B-Instruct 4-bit，约 7.1GB 显存）
VIDEOQC_VLM_MODEL=/path/to/Qwen3-VL-8B-Instruct python scripts/run_vlm_dev.py --resume \
  --frames 12 --n-samples 3 --evidence-first
# -> results/reports/p1_vlm_dev10.md + .json
# 主评估管线默认关闭；run_p1_report.py --vlm-semantic / videoqc score --vlm / score_video(..., vlm=True) / export VIDEOQC_ENABLE_VLM=1 开启

# 6) 测试（不依赖 GPU；skimage/scipy 缺失时相关用例自动跳过；T2/T3 与 T3.2 单测用 mock 无需模型权重）
python -m pytest tests/  # 125 collected（124 passed, 1 skipped）
```

命令行概览：

```bash
python -m videoqc --version
python -m videoqc --list-metrics   # 列出 T1.1–T6.1 与实现状态
```

## P1 实测（60 条 VideoFeedback 子集，CPU 档）

数据：`TIGER-Lab/VideoFeedback` test/annotated 分层抽样 **60 条**（人工总分 7–20，覆盖 10 个生成模型来源，视频约 18MB）。
批量打分耗时 281s（约 4.7s/条，CPU，16 帧/条，光流 240p/最多 8 对）。

| 指标 | n | mean | min | max |
|---|---|---|---|---|
| T1.1 frame_ssim | 60 | 0.7099 | 0.1911 | 0.9938 |
| T1.2 flow_warp_error | 60 | 0.0206 | 0.0024 | 0.1093 |
| T1.3 temporal_jitter | 60 | 15.3162 | 0.848 | 83.706 |
| T1.4 flicker | 60 | 2.748 | 0.074 | 44.496 |
| T4.1 sharpness | 60 | 1364.43 | 15.619 | 6254.79 |
| T4.2 frozen_ratio | 60 | 0.0889 | 0.0 | 0.6 |
| T4.3 exposure (mean_luma) | 60 | 103.99 | 7.78 | 200.6 |

**观察（n=60，仅验证链路与方向；阈值尚未校准）**

1. 时序指标与人工 `temporal_consistency` 方向全部符合且显著（p<0.001）：`flow_warp_error` ρ=−0.556、`temporal_jitter` ρ=−0.527、`flicker` ρ=−0.452、`frame_ssim` ρ=+0.444；
2. `temporal_jitter` 与人工 `dynamic_degree` 正相关（ρ=+0.439，p<0.001）——说明它同时反映"运动多少"，解读时需结合 T6 光流模长；
3. **`sharpness` 与人工 `visual_quality` 仍负相关（ρ=−0.466，p<0.001）**：噪声/压缩伪影会抬高 Laplacian 方差 → 不能单独当质量分，只能作特征；
4. **flag 阈值偏敏感（旧 v0.1）**：`flicker`=9、`frozen`=21、`low_quality`=2（共 60 条）；`frozen_ratio > 0.10` 抓到大量 fastsvd/ms 的低运动视频，而人工 `visual_quality` 并不因此扣分（ρ=+0.196, p=0.134）→ P0 人工初判后校准（v0.2）：`frozen_ratio` 阈值 0.10→0.50、`exposure` 暗场规则放宽（`mean_luma<5` / `dark_ratio>0.95`），重跑 60 条后 flags 变为 `flicker`=9、`frozen`=1、`low_quality`=0；
5. T2/T3/T5 在报告中标 `unavailable`，待 GPU 机器补齐；60 条仍不足以定阈值，扩到 100–200 条后再定。

### P0 人工初判（10 条，2026-12-19）

对 10 条分层子集做了三档初判（usable 4 / fixable 2 / bad 4）并填写失败标签，自动 flags 对照（旧阈值）结果：

- 人工失败标签集中在 **subject_drift 4 条**、flicker 1 条（1 条 note 同时提到闪烁）、semantic_mismatch 1 条；**无一条标 frozen / low_quality**；
- 自动规则：`frozen`（5 条）与 `low_quality`（1 条）**全部误报**；4 条 usable 中 3 条被误标；subject_drift / semantic_mismatch 因 T2/T3 未实现全部漏检；
- 据此临时校准（v0.2，n=10）：`frozen_ratio` 阈值 `0.10→0.50`；`exposure` 暗场规则放宽为 `mean_luma<5` 或 `dark_ratio>0.95`；`flicker≈6.0` 保留；
- 当前 T1/T4 flag 仅作参考，不做门禁；待 GPU 就绪后优先补 T2/T3，再扩标 15–20 条收敛阈值。
- 详情：[`results/reports/p0_human_init_summary.md`](results/reports/p0_human_init_summary.md)

### T2/T3 dev10 验证（10 条，2026-12-19）

新增 CLIP 指标：T2.1 `frame_frame_similarity`（相邻帧 CLIP 余弦均值）、T2.2 `reference_similarity`（需参考图）、T3.1 `clip_i`（抽帧 vs prompt）。
模型 `openai/clip-vit-base-patch32`，16 帧/条，CPU 10 条共 64.0s（约 4.5–16s/条，首条含模型加载；含像素域指标）。仅跑已人工初判的 10 条，不跑全 60。

| 分组 | n | T2.1 adj_mean（mean / range） | T3.1 clip_i（mean / range） |
|---|---|---|---|
| subject_drift | 4 | 0.9634 / 0.9374–0.9884 | 0.3014 / 0.2750–0.3253 |
| usable | 4 | 0.9888 / 0.9793–0.9954 | 0.2874 / 0.2535–0.3673 |
| flicker | 1 | 0.8427 | 0.2556 |
| semantic_mismatch | 1 | 0.9965 | 0.2799 |

1. **T2.1 方向正确**：`subject_drift` vs `usable` 的 AUC（越低越判 drift）= **0.875**，3/4 drift 低于所有 usable（`1002899` 0.9374、`8000234` 0.9559、`4000159` 0.9721），`2000623`（0.9884）与 usable 重叠；`adj_min`/`adj_std` 同方向；
2. **T2.1 区间/阈值初校准（v0.3，n=10 临时）**：原 `[0.65, 0.95]` 会把 6/10 条截到 1.0 → 改 `[0.80, 1.00]`；`flag_below=0.97`（不误报 usable，抓到 `1002899`/`8000234`；`6004924` 因闪烁 T2.1 也低被标；漏 `4000159`/`2000623`），待扩标后重定；
3. **T3.1 CLIP-I 未检出动作级语义缺失**：`5000831`（“没出现要求的动作”）CLIP-I=0.2799，升序排 **6/10**，与 usable 无法区分 → 不设 `flag_below`，区间按观测改 `[0.20, 0.38]`；语义细粒度判定留给 T3.2 Qwen-VL rubric；
4. **T2.2 已实现但未校准**：VideoFeedback 无参考图，`ref_image` 缺省时标 `not_applicable`；
5. 新增/更新文件：`videoqc/metrics/encoders.py`、`identity.py`、`semantic.py`、`pipeline.py`、`tests/test_identity_semantic.py`、`scripts/run_t2t3_dev.py`、`configs/metrics.yaml` v0.3、`docs/metric_definitions.md` v0.5。
- 详情：[`results/reports/p1_t2t3_dev10.md`](results/reports/p1_t2t3_dev10.md)

### T3.2 VLM rubric dev10 验证（10 条，2026-12-20，RTX 3080 Ti）

`videoqc/judge/vlm_judge.py::score_frames`：Qwen2.5-VL-3B-Instruct 4-bit nf4（加载 ~25s，约 2.25GB 显存），每条 8 帧（max_side 480），贪心解码；JSON 输出 5 维 rubric 分 + 失败标签（标签由分数按阈值推导，模型原始标签存 `model_failure_labels`）；pipeline 默认关闭（`vlm_judge.enabled: false`），`score_video(..., vlm=True)` / `VIDEOQC_ENABLE_VLM=1` 开启。10 条推理 95.4s（约 7–22s/条）。

| 检查 | 结果 |
|---|---|
| subject_consistency（drift vs usable） | 均值 4.0 vs 4.0，AUC(lower)=**0.500**；4 条 drift 中 3 条给 5 分 |
| semantic_mismatch `5000831` | `prompt_alignment=5`，**未检出** |
| usable `0000037` | 被给全 1（semantic_mismatch 假阳性） |
| flicker `6004924` | `temporal_quality=2`，命中 flicker 标签 |
| 标签级（semantic_mismatch） | 预测 3 条，真阳 0 / 假阳 3 |

结论：GPU 4-bit 推理、抽帧、解析、标签推导与单测链路都通了，但 **Qwen2.5-VL-3B 4-bit 零样本 + 8 帧不足以做语义/主体一致性门禁**（分数几乎只在 1 和 5 两档，改 prompt 后 drift 分数还从 4 漂到 5）；`flag_below` 暂设 `null`。
- 详情：[`results/reports/p1_vlm_dev10.md`](results/reports/p1_vlm_dev10.md)

**Qwen3-VL-4B 复测（2026-12-20，同 10 条，12 帧 + n_samples=3 + 先证据后打分，407.8s）**

| 检查 | Qwen2.5-VL-3B | Qwen3-VL-4B |
|---|---|---|
| usable `prompt_alignment` | `[1,5,5,5]`（1 条被误杀） | `[3,5,5,5]`（无误杀） |
| `5000831` semantic_mismatch | pa=5 未检出 | **pa=1 检出**（evidence：无大象/无坑/无挣扎） |
| 与数据集原始 `text_to_video_alignment` 分层 | — | **AUC=1.0**（人工≤2 的 5 条 pa 1–1.5；≥3 的 5 条 pa 3–5） |
| subject_consistency（drift vs usable） | AUC 0.500 | AUC **0.625**（仍弱，仅 `8000234` 判 1） |
| flicker `6004924` | tq=2 命中 | tq=3.5 未命中 |
| low_quality | 未误报 | `artifact_level` 全 5 饱和 → 10/10 误报 |
| 解析失败样本 | 0 | 1/30（生成退化重复） |

结论：证据式 prompt + 多采样 + 4B 让**语义对齐**（`prompt_alignment`）首次可用作特征/候选筛选，单标签人工 `failure_labels` 会把它在坏片上的真实次要问题误算成 FP；**主体一致性**仍不能作门禁（AUC 0.625、分数仍坍缩到 5），`flag_below` 保持 `null`。

> **2026-12-20 按 v2 多标签口径（`primary ∪ secondary`，candidate 不计）重算 dev10**（详见 [`results/reports/p1_multilabel_v2_eval.md`](results/reports/p1_multilabel_v2_eval.md)）：T2.1 CLIP 帧间相似度对 `subject_drift`（4 正 vs 6 负）**AUC=1.0**（正 raw 0.8427–0.9721 < 负 0.9793–0.9965；阈值 0.97 漏 `4000159`，候选 0.976 可达 TP4/FP0）；**Qwen3-VL-8B 的 semantic_mismatch 标签级 P/R/F1=1.0/1.0/1.0（6/6）**、Qwen3-VL-4B 1.0/0.833/0.909（漏 `0000037`）、Qwen2.5-VL-3B 1.0/0.5/0.667；`subject_drift` VLM 仍弱（最佳标签 F1 0.572，最佳分数 AUC 4B 0.75）；T3.1 仍无效（AUC 0.542）；low_quality/text_error 仍有口径问题（4B 全标低质、水印致 text_error 误报）。
- 详情：[`results/reports/p1_vlm_dev10_qwen3vl4b.md`](results/reports/p1_vlm_dev10_qwen3vl4b.md)

**Qwen3-VL-8B 复测（2026-12-20，同 10 条 / 12 帧 / n_samples=3 / 证据式，416.6s，显存 7.1GB）**

| 检查 | Qwen3-VL-4B | Qwen3-VL-8B |
|---|---|---|
| **subject_consistency AUC（drift vs usable）** | 0.625（1/4 检出） | **0.500（4/4 drift 全给 5，未提升反降）** |
| artifact_level | 10/10 全 5 饱和 | **8 条=1、仅 `6004924`=5**（恢复区分） |
| flicker `6004924` | tq=3.5 漏检 | **tq=2 命中** |
| `5000831` semantic_mismatch | pa=1 命中 | pa=1 命中，evidence 更准（认出小象、指出缺挣扎动作） |
| `prompt_alignment` vs 人工对齐分层 | AUC=1.0 | AUC=0.84（`0000037` 被严格判 pa=1：“仅两人剪影，非 Bush/White”） |
| 解析失败样本 | 1/30 | **0/30** |

**结论：主体一致性不是换更大 VLM 就能解决。** 8B 的 evidence 把“一致”理解为身份/服装/物体类别不变（“戴眼镜男性衬衫领带一致”“同一只脚穿黑鞋无变化”），对 12 帧低分辨率里的面部局部变形不敏感；同一批标签上 T2.1 CLIP 帧间相似度已有 AUC 0.875。建议：主体漂移交给 T2.1（或专用帧间对比观测：并排帧/人脸裁剪/明确局部变形也扣分），8B 用于语义/闪烁/伪影判断或 P2 教师模型。
- 详情：[`results/reports/p1_vlm_dev10_qwen3vl8b.md`](results/reports/p1_vlm_dev10_qwen3vl8b.md)

### 全量 60 条主评估（`--vlm-semantic`，2026-12-20，RTX 3080 Ti）

`VIDEOQC_VLM_MODEL=/model/ModelScope/Qwen/Qwen3-VL-8B-Instruct python scripts/run_p1_report.py --vlm-semantic` 跑完全部 60 条，耗时 **2449.3s（约 40.8 分钟，均 40.8s/条）**，0 次显存不足，0 次解析失败；报告：[`results/reports/p1_report.md`](results/reports/p1_report.md) / [`p1_scores.json`](results/reports/p1_scores.json)。

| 指标 | 全量 60 条结果 |
|---|---|
| T3.2 覆盖 | 59/60（`vf_test_7003885` 缺 prompt）；`prompt_alignment` 分布：1 分 18、2 分 10、3 分 7、4 分 2、5 分 22 |
| T3.2 `semantic_mismatch` flag | **28/59（47.5%）**；全部 VLM 标签：semantic_mismatch 28、low_quality 6、text_error 5、flicker 3、subject_drift 2 |
| T3.2 与人工对齐 | Spearman ρ=**0.266**（p=0.042）；人工 align≤2 平均 pa=2.54 vs >2 平均 3.31；VLM 判 semantic 但人工 align≥3 有 **12** 条，未判但人工 align≤2 有 **8** 条 |
| T2.1 `subject_drift` flag | **24/60（40.0%）**；与人工 temporal_consistency ρ=0.605、visual_quality ρ=0.479、alignment ρ=0.135；总分≤10 阳性率 58% vs >10 28% |
| T1/T4 像素 flag | flicker 9（T1.4 7 + T1.2 2）、frozen 1（`6004924`）、low_quality 0；39/60 条至少 1 个 flag |
| 与其他人工分 | flow_warp_error vs temporal_consistency ρ=-0.556；jitter ρ=-0.527；flicker ρ=-0.452；ssim ρ=0.444；sharpness vs visual_quality ρ=-0.466 |

**重要修正（全量揭示了 dev10 小样本过拟合）**：
- dev10 上 Qwen3-VL-8B 的 semantic_mismatch P/R/F1=1.0 只适用于那 10 条；**全量 60 条下它把 47.5% 判为语义不匹配、与人工对齐分仅弱相关（ρ=0.266）**，且分数仍坍缩到 1/5 两档（1 分 18、5 分 22）；`flag_below=2.5` 阈值**不能直接当硬门禁**，只能作候选筛选/弱特征，需扩标后重新校准或改多采样一致性/更细 rubric。
- T2.1 全量 `subject_drift` 阳性率 40%（24/60），阈值 0.976 也来自 n=10、全量偏激进；但连续分数与人工 temporal_consistency（ρ=0.605）/visual_quality（ρ=0.479）方向合理，适合作为 GBDT 特征而非硬阈值。
- 唯一 `vf_test_7003885` 无 prompt → T3.1/T3.2 标 `not_applicable`；T2.2 全量 60 条无参考图 → `not_applicable`。

### VBench 16 维指标测试（dev10，2026-12-21，RTX 3080 Ti）

在远程 3080Ti 上安装官方 `Vchitect/VBench`（隔离 venv `/root/vbench_env`，timm 1.0.12）与全部所需权重（DINO/CLIP B32+L14/LAION-Aesthetic/MUSIQ-SPAQ/AMT-S/ViCLIP/UMT），对 dev10 跑通 VBench 16 维，结果见 [`results/reports/vbench_dev10.md`](results/reports/vbench_dev10.md)：

- **11 维官方实现**：`subject_consistency` 0.912、`background_consistency` 0.935、`temporal_flickering` 0.926、`motion_smoothness` 0.946、`dynamic_degree` 0.70（7/10 动态）、`aesthetic_quality` 0.518、`imaging_quality` 0.598、`appearance_style` 0.244、`temporal_style` 0.148、`overall_consistency` 0.205、`human_action` 0.10；官方 11 维合计约 74s（权重已缓存）。
- **5 维语义代理**（官方依赖 GRiT/Tag2Text+detectron2，当前 py3.12/torch2.13 不可装，改用 Qwen2.5-VL-3B 4-bit 逐帧判定）：`object_class` 0.736（9/10）、`multiple_objects` 0.083（3/10）、`color` 0.938（1/10）、`scene` 0.615（6/10）、`spatial_relationship` **N/A**（dev10 prompt 无显式空间关系，0/10 适用）。
- **结论**：`subject_consistency`/`background_consistency`/`temporal_flickering`/`motion_smoothness` 四项都把 `6004924`（subject_drift+flicker）排在 10 条最低（0.562/0.776/0.672/0.696），`8000234` 的主体一致性 0.830 第二低；但 `5000831`/`4000159`（semantic_mismatch）在帧一致性上接近 0.95–0.99，仍无法捕获语义错配。`human_action` 因 prompt 非 Kinetics-400 模板而不可靠；`temporal_flickering` 在运动视频上会混入正常运动。脚本：`scripts/run_vbench_official.py`、`scripts/run_vbench_proxy.py`、`scripts/merge_vbench_report.py`。

## 目录结构

```
videoqc/
├── videoqc/
│   ├── cli.py            # 命令行入口（--version / --list-metrics / score）
│   ├── schema.py         # DimensionScore / ClipReport / normalize / weighted_total
│   ├── io.py             # ffprobe/ffmpeg 解码、抽帧（无 torch 依赖）
│   ├── pipeline.py       # P1 打分管线：解码 → 指标 → 归一化/flag → ClipReport
│   ├── metrics/          # T1–T6 指标层（temporal/quality/motion/identity/semantic/encoders/text 全部已实现）
│   ├── judge/            # VLM rubric 与本地 Qwen3-VL-8B 语义打分（T3.2 已接入主评估，默认关闭）
│   ├── reward/           # features.py / gbdt.py / calibrate.py（P3 Track A：GBDT + 校准；Track B 见 scripts/train_vlm_lora.py）
│   ├── data/             # degrade.py 降质生成 + build_dataset.py 变体目录/划分/偏好对（P2）
│   ├── bon/              # select.py 多策略选择（P4）
│   └── serve/            # app.py FastAPI/标准库兼容服务 + gradio_app.py（P5）
├── configs/metrics.yaml  # 区间 / 阈值 / 启发式权重 / 抽帧与光流配置
├── docs/                 # retrospective.md / metric_definitions.md / metric_glossary.md / reading_notes.md / annotation_guide.md / dataset_card.md / report.md / bon_rules.md
│   └── papers/           # 单篇论文精读 01_VBench.md … 09_Qwen3-VL.md（每篇：背景 / 方法 / 结果数据 / 意义与局限 / 对 VideoQC 的启发）
├── scripts/
│   ├── fetch_videofeedback_subset.py  # P1 数据小样本：远程 ZIP 按需读取 + manifest
│   ├── run_p1_report.py               # 批量打分 -> Markdown/JSON 报告
│   ├── run_t2t3_dev.py                # T2/T3 dev10 验证 -> p1_t2t3_dev10.{md,json}
│   ├── run_vlm_dev.py                 # T3.2 VLM rubric dev10 -> p1_vlm_dev10.{md,json}
│   ├── run_vbench_official.py         # VBench 11 维官方实现（dev10，远程 3080Ti）
│   ├── run_vbench_proxy.py            # VBench 5 维语义代理（Qwen2.5-VL-3B 逐帧，dev10）
│   ├── merge_vbench_report.py         # 合并 VBench 16 维 -> vbench_dev10.{md,json}
│   ├── build_p2_dataset.py            # P2：246×16 降质候选 + P1 打分 -> points/prefs/splits
│   ├── make_p2_variants.py            # P2：只生成降质变体（纯 CPU，供 Track B 用）
│   ├── run_teacher_p2.py              # P2：teacher 弱标签校验 + 10% 抽检清单（VLM 后端需 GPU）
│   ├── make_contact_sheets.py         # P2：抽帧拼图（agent 据此做 VLM 标注）
│   ├── cross_validate_teacher.py      # P2：Qwen3-VL rubric vs agent 标注一致性
│   ├── train_reward.py                # P3：特征融合 GBDT + 消融 + 校准 -> reward_p3_{vlm,human}.{md,json}
│   ├── train_vlm_lora.py              # P3 Track B：Qwen3-VL-4B 4-bit QLoRA（pairwise BT loss）
│   ├── train_image_grpo.py            # P6：SDXL mini GRPO（组内优势 + PPO 裁剪 + KL，只训 UNet LoRA）
│   ├── eval_grpo_adapter.py           # P6：同 prompt 同 seed 对比 base / adapter + contact sheet
│   └── run_bon.py                     # P4：Best-of-N N–质量曲线 + 过优化 -> bon_{vlm,human}.* + 图 + docs/bon_rules.md
├── tests/                # 不依赖 GPU 的单元测试（125 项；T2/T3、T3.2、VideoScore 单测用 mock）
├── data/                 # raw（gitignore）/ processed/clips.jsonl（manifest 入库）
└── results/              # reports/（P1 全链路 + reward_p3 + bon + p2_build_summary）+ figures/（BoN 曲线）+ models/（joblib gitignore，json 入 GI）+ leaderboard.md
```

## 路线图

| 阶段 | 内容 | 状态 |
|---|---|---|
| P0 | 仓库骨架 + 指标定义 + 10 条人工初判 | ✅ 完成（`docs/reading_notes.md` 已含 9 篇论文笔记（含 Qwen2.5-VL / Qwen3-VL 技术报告）；单篇精读见 `docs/papers/01_VBench.md` … `09_Qwen3-VL.md`） |
| P1 | 指标层 + CLI + 报告 | 🟢 完成：T1/T4/T6 + T2.1/T3.1（CLIP）+ T3.2（Qwen3-VL-4B 语义检测）+ **VideoScore-v1.1 fallback gate** + **T5.1 OCR CER**（tesseract，仅 prompt 含文字时适用）；**246 条全量已跑通**（`p1_scores_all246.json`，VLM 246/246、VS 246/246）；旧 60 条子集 v0.8 decision accept 32/retry 23/reject 5，binary accuracy 0.800、bad 召回 20/24；12 条争议样本已复核（[`dispute_review_v1.md`](results/reports/dispute_review_v1.md)）；`artifact_level` 确认不可用（已停止推导 `low_quality`）；剩余：阈值按 246 条重校准 |
| P2 | 偏好数据 + 标注规范 + teacher 标注 | ✅ 完成：原片扩到 **246 条**，**3936 pointwise / 17622 pairwise**（246×16）；**VLM teacher 全覆盖**（本 agent 逐张审阅 contact sheet，246 条 verdict+rubric 标注 → [`p2_vlm_annotation_report.md`](results/reports/p2_vlm_annotation_report.md)）；按 prompt 划分 train 1824/val 608/test 608 + 未见生成器 896；`docs/dataset_card.md §3` |
| P3 | Reward 模型（GBDT + QLoRA）+ 校准 | ✅ 完成：**246 条原片 + 3936 候选 / 17622 偏好对**，GBDT test AUC **0.811** / unseen **0.805**、pairwise **0.853 / 0.845**、Platt/isotonic + ECE + 阈值；4 组消融 + logreg 对照；**双标签口径对照**（vlm vs human，见 [`reward_p3_vlm.md`](results/reports/reward_p3_vlm.md) / [`reward_p3_human.md`](results/reports/reward_p3_human.md)）；**Track B**：Qwen3-VL-4B 4-bit QLoRA 两版（v1 1200 对/1ep 原片 AUC 0.596；v2 7954 对/2ep 全候选 test 0.787 / unseen 0.824），脚本 [`train_vlm_lora.py`](scripts/train_vlm_lora.py) |
| P4 | Best-of-N + reward hacking 实验 | ✅ 完成：246 clip × 16 候选，N∈{1,2,4,8,16} × 5 策略（random/clip_i/reward/reward_pixel/oracle）；compute-optimal N≈4；弱 reward 过优化拐点；**human 口径下候选池无区分度（反证 VLM 标签必要性）**；规则表 [`docs/bon_rules.md`](docs/bon_rules.md)；报告 [`bon_vlm.md`](results/reports/bon_vlm.md) + 图 |
| P5 | FastAPI/Gradio + 榜单 + 报告 | 🟡 完成：`serve/app.py`（FastAPI + 标准库兼容，/health、/v1/score、/v1/score/batch）、`gradio_app.py`、[`leaderboard.md`](results/leaderboard.md)、[`docs/report.md`](docs/report.md)；本机无 fastapi/gradio，仅用单测冒烟标准库 HTTP 服务 |
| P6 | 图像端 mini GRPO（在线 RL） | ✅ 完成：SDXL base + UNet LoRA r=4，200 步 / 43 分钟 / 8.6GB：reward 0.620→0.637，KL 全程未触发裁剪；同 seed 前后对比 **人眼 6/8 改善**但训练用 aesthetic 反降 0.0152（把拉丝伪影当锐利）；[`train_image_grpo.py`](scripts/train_image_grpo.py) / [`eval_grpo_adapter.py`](scripts/eval_grpo_adapter.py)、25 例纯逻辑单测；见 [`retrospective.md`](docs/retrospective.md) §8 |

## 数据来源与许可

- VideoFeedback（`TIGER-Lab/VideoFeedback`，Apache-2.0）：test/annotated 60 条子集，路径 `data/raw/videofeedback/`（不入库），manifest 见 `data/processed/clips.jsonl`，说明见 [`docs/dataset_card.md`](docs/dataset_card.md)。
- 拉取脚本默认使用 `https://hf-mirror.com` 镜像；视频仅本地评测使用，不再分发。

## 与 EdgeDiff 的迁移

- `edgediff/eval/metrics.py::temporal_jitter` → `videoqc/metrics/temporal.py::temporal_jitter`（已迁移）
- `frame_consistency` → `metrics/identity.py::frame_frame_similarity`（T2.1，已迁移；CLIP ViT-B/32 dev10 验证）
- `clip_text_image` → `metrics/semantic.py::clip_i_frames`（T3.1，已迁移；dev10 未检出动作级 semantic_mismatch，待 T3.2 补足）
- 详见 `docs/metric_definitions.md §6`

## 许可

MIT（见 `LICENSE`）；第三方数据集/模型许可见各自数据卡与 README。
