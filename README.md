# VideoQC

视频生成质量评分与偏好奖励模型工具（本地运行、低 API 成本）。

> **当前状态：P1 首条链路已跑通（2026-12-19）**
> 已从开源数据集 **VideoFeedback**（Apache-2.0）拉取 12 条视频 → 写 manifest → CPU 指标打分 → 自动报告；
> T1/T4/T6 像素域指标已实现；T2/T3/T5（CLIP/DINO/VLM/OCR）待 3090 机器补齐。详见 [`results/reports/p1_report.md`](results/reports/p1_report.md)。

## 这是什么

给一段视频（可选 prompt / 参考图），输出多维质量分、失败原因与建议动作；后续训练小 reward 模型对多个候选排序（Best-of-N）。
完整计划见仓库外的 `VideoQC_项目执行方案.md`；指标口径见 [`docs/metric_definitions.md`](docs/metric_definitions.md)。

## 硬件假设

- 主力：**RTX 3090 12G**（sm_86，可用约 11.5GB），峰值 ≤ 10GB；
- 辅助：Mac（CPU/MPS）跑数据处理、像素域指标、报告；重模型（CLIP/DINO/VLM/OCR）放 3090；
- API 费用：$0（可选闭源对比另计）。

## 快速开始

```bash
# 1) 安装（本地 CPU 指标需要 scikit-image / scipy；系统需有 ffmpeg / ffprobe）
pip install -e ".[metrics]"
# macOS 如缺 ffmpeg: brew install ffmpeg

# 2) 拉取开源数据集小样本（默认走 hf-mirror.com，远程 ZIP 按需读取，只下选中的 12 条）
python scripts/fetch_videofeedback_subset.py --n 12 --seed 42
# -> data/raw/videofeedback/videos/*.mp4   （视频不入库）
# -> data/processed/clips.jsonl            （manifest，入库）

# 3) 单条打分
python -m videoqc score data/raw/videofeedback/videos/1001366.mp4 \
    --prompt "logo design for vegitable and fruits selling company" --json /tmp/one.json

# 4) 批量跑 P1 报告
python scripts/run_p1_report.py
# -> results/reports/p1_report.md + results/reports/p1_scores.json

# 5) 测试（不依赖 GPU；skimage/scipy 缺失时相关用例自动跳过）
python -m unittest discover -s tests
```

命令行概览：

```bash
python -m videoqc --version
python -m videoqc --list-metrics   # 列出 T1.1–T6.1 与实现状态
```

## P1 实测（12 条 VideoFeedback 小样本，CPU 档）

数据：`TIGER-Lab/VideoFeedback` test/annotated 分层抽样 12 条（人工总分 8–20，覆盖 8 个生成模型来源）。

| 指标 | n | mean | min | max |
|---|---|---|---|---|
| T1.1 frame_ssim | 12 | 0.6553 | 0.1972 | 0.9608 |
| T1.2 flow_warp_error | 12 | 0.0220 | 0.0067 | 0.0593 |
| T1.3 temporal_jitter | 12 | 16.1107 | 2.48 | 50.38 |
| T1.4 flicker | 12 | 1.4490 | 0.166 | 5.047 |
| T4.1 sharpness | 12 | 690.8922 | 41.943 | 2259.471 |
| T4.2 frozen_ratio | 12 | 0.0611 | 0.0 | 0.3333 |
| T4.3 exposure (mean_luma) | 12 | 96.6642 | 46.72 | 160.26 |

**首批观察（n=12，仅验证链路与方向，不作结论）**

1. 时序指标方向与人工 `temporal_consistency` 一致：`temporal_jitter` ρ=−0.668（p=0.018）、`flow_warp_error` ρ=−0.563、`frame_ssim` ρ=+0.567；
2. **`sharpness` 与人工 `visual_quality` 负相关（ρ=−0.773）**：噪声/压缩伪影会抬高 Laplacian 方差 → 不能单独当质量分，只能作特征；
3. 2 条视频触发 `frozen` flag；T2/T3/T5 在报告中标 `unavailable`，待 3090 补齐；
4. 12 条样本只用于跑通流程与检查方向，阈值校准仍需 ≥100 条数据。

## 目录结构

```
videoqc/
├── videoqc/
│   ├── cli.py            # 命令行入口（--version / --list-metrics / score）
│   ├── schema.py         # DimensionScore / ClipReport / normalize / weighted_total
│   ├── io.py             # ffprobe/ffmpeg 解码、抽帧（无 torch 依赖）
│   ├── pipeline.py       # P1 打分管线：解码 → 指标 → 归一化/flag → ClipReport
│   ├── metrics/          # T1–T6 指标层（temporal/quality/motion 已实现；identity/semantic/text 待 GPU）
│   ├── judge/            # VLM rubric 与本地 Qwen-VL 打分（P2）
│   ├── reward/           # GBDT + VLM LoRA + 校准（P3）
│   ├── data/             # 降质候选生成器（P2）
│   ├── bon/              # Best-of-N 选择与过优化实验（P4）
│   └── serve/            # FastAPI / Gradio（P5）
├── configs/metrics.yaml  # 区间 / 阈值 / 启发式权重 / 抽帧与光流配置
├── docs/                 # metric_definitions.md / reading_notes.md / annotation_guide.md / dataset_card.md
├── scripts/
│   ├── fetch_videofeedback_subset.py  # P1 数据小样本：远程 ZIP 按需读取 + manifest
│   └── run_p1_report.py               # 批量打分 -> Markdown/JSON 报告
├── tests/                # 不依赖 GPU 的单元测试（20 项）
├── data/                 # raw（gitignore）/ processed/clips.jsonl（manifest 入库）
└── results/reports/      # p1_report.md + p1_scores.json
```

## 路线图

| 阶段 | 内容 | 状态 |
|---|---|---|
| P0 | 仓库骨架 + 指标定义 + 阅读笔记骨架 | ✅ 完成（笔记待填） |
| P1 | 指标层 + CLI + 报告 | 🟡 进行中：CPU 指标（T1/T4/T6）+ 12 条 VideoFeedback 已跑通；待补 T2/T3/T5（GPU/模型）与 ≥100 条样本 |
| P2 | 偏好数据 + 标注规范 + teacher 标注 | ⬜ 未开始 |
| P3 | Reward 模型（GBDT + 2B QLoRA）+ 校准 | ⬜ 未开始 |
| P4 | Best-of-N + reward hacking 实验 | ⬜ 未开始 |
| P5 | FastAPI/Gradio + 榜单 + 报告 | ⬜ 未开始 |

## 数据来源与许可

- VideoFeedback（`TIGER-Lab/VideoFeedback`，Apache-2.0）：test/annotated 12 条子集，路径 `data/raw/videofeedback/`（不入库），manifest 见 `data/processed/clips.jsonl`，说明见 [`docs/dataset_card.md`](docs/dataset_card.md)。
- 拉取脚本默认使用 `https://hf-mirror.com` 镜像；视频仅本地评测使用，不再分发。

## 与 EdgeDiff 的迁移

- `edgediff/eval/metrics.py::temporal_jitter` → `videoqc/metrics/temporal.py::temporal_jitter`（已迁移）
- `frame_consistency` → `metrics/identity.py::frame_frame_similarity`（T2.1，待 GPU）
- `clip_text_image` → `metrics/semantic.py::clip_i_frames`（T3.1，待 GPU）
- 详见 `docs/metric_definitions.md §6`

## 许可

MIT（见 `LICENSE`）；第三方数据集/模型许可见各自数据卡与 README。
