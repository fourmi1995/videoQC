# VideoQC

视频生成质量评分与偏好奖励模型工具（本地运行、低 API 成本）。

> **当前状态：P0 骨架（v0.1，2026-12-19）**
> 已完成仓库骨架与 `docs/metric_definitions.md` 指标定义；指标实现见 P1（`videoqc/metrics/` 中的 `TODO(P1-x)`）。

## 这是什么

给一段视频（可选 prompt / 参考图），输出多维质量分、失败原因与建议动作；后续训练小 reward 模型对多个候选排序（Best-of-N）。
完整计划见仓库外的 `VideoQC_项目执行方案.md`；指标口径见 [`docs/metric_definitions.md`](docs/metric_definitions.md)。

## 硬件假设

- 主力：**RTX 3090 12G**（sm_86，可用约 11.5GB），峰值目标 ≤ 10GB；
- 辅助：Mac（CPU/MPS）跑数据处理、CLIP/OCR、报告；
- API 费用：$0（可选闭源对比另计）。

## 快速开始（当前骨架）

```bash
# 不安装也可直接用（包在 src 根目录下）
python -m videoqc --version
python -m videoqc --list-metrics
python -m videoqc score dummy.mp4     # P1 未实现，返回码 2 并提示 TODO

# 安装为可编辑包（可选）
pip install -e .
videoqc --list-metrics

# 跑测试（纯 stdlib，不需要 GPU）
python -m pytest -q tests
# 或
python -m unittest discover -s tests
```

## 目录结构

```
videoqc/
├── videoqc/
│   ├── cli.py            # 命令行入口（--version / --list-metrics / score）
│   ├── schema.py         # DimensionScore / ClipReport / normalize / weighted_total
│   ├── metrics/          # T1–T6 指标层（P1 实现；temporal_jitter 已迁移）
│   ├── judge/            # VLM rubric 与本地 Qwen-VL 打分（P2）
│   ├── reward/           # GBDT + VLM LoRA + 校准（P3）
│   ├── data/             # 降质候选生成器（P2）
│   ├── bon/              # Best-of-N 选择与过优化实验（P4）
│   └── serve/            # FastAPI / Gradio（P5）
├── configs/metrics.yaml  # 区间 / 阈值 / 启发式权重（初值 TBD）
├── docs/                 # metric_definitions.md / reading_notes.md / annotation_guide.md / dataset_card.md
├── scripts/              # 辅助脚本
├── tests/                # 不依赖 GPU 的单元测试
├── data/                 # raw / processed（.gitignore，仅保留 .gitkeep）
└── results/              # reports / figures（.gitignore）
```

## 路线图（与 VideoQC_项目执行方案.md 对齐）

| 阶段 | 内容 | 状态 |
|---|---|---|
| P0 | 仓库骨架 + 指标定义 + 阅读笔记骨架 | ✅ 骨架完成（笔记待填） |
| P1 | 指标层实现 + CLI + 100 条视频报告 | ⬜ 未开始 |
| P2 | 偏好数据 + 标注规范 + teacher 标注 | ⬜ 未开始 |
| P3 | Reward 模型（GBDT + 2B QLoRA）+ 校准 | ⬜ 未开始 |
| P4 | Best-of-N + reward hacking 实验 | ⬜ 未开始 |
| P5 | FastAPI/Gradio + 榜单 + 报告 | ⬜ 未开始 |

## 与 EdgeDiff 的迁移

- `edgediff/eval/metrics.py::temporal_jitter` → `videoqc/metrics/temporal.py::temporal_jitter`（已迁移）
- `frame_consistency` → `metrics/identity.py::frame_frame_similarity`（T2.1，待 P1）
- `clip_text_image` → `metrics/semantic.py::clip_i_frames`（T3.1，待 P1）
- 详见 `docs/metric_definitions.md §6`

## 许可

MIT（见 `LICENSE`）；字体与第三方模型/数据集许可见各自数据卡。
