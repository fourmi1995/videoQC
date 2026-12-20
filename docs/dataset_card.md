# VideoQC 数据集卡片（Dataset Card）

> 状态：P1 60 条子集已就绪；P0 人工初判 10 条已完成；T2.1/T3.1 dev10 验证完成 · 更新：2026-12-19

## 1. 当前数据集：`videofeedback-p1-subset-v0`

| 项 | 内容 |
|---|---|
| 名称 | `videofeedback-p1-subset-v0`（VideoQC P1 子集，60 条） |
| 来源 | `TIGER-Lab/VideoFeedback`（Hugging Face；arXiv:2406.15252），split=`test`，config=`annotated` |
| 许可 | **Apache-2.0**（按 HF 数据卡） |
| 样本量 | **60 条视频**（680 条 test 中按 5 维人工总分分层抽样，seed=42） |
| 人工总分范围 | 7–20（5 维各 1–4 分；覆盖低/中/高质量） |
| 生成模型来源 | 10 个：lavie_base(10)、ms(10)、lvdm(7)、pika(7)、vc2(7)、t2vz(6)、fastsvd(5)、hotshot(5)、zs_576w(2)、anidiff(1) |
| 字段 | `prompt`、5 维人工分（visual quality / temporal consistency / dynamic degree / text-to-video alignment / factual consistency）、`frame_files`、`source_model`、`video_link` |
| 视频文件 | `data/raw/videofeedback/videos/{id}.mp4`（约 18MB 合计；**不入 git**） |
| manifest | `data/processed/clips.jsonl`（入库，路径相对仓库根） |
| 拉取方式 | `python scripts/fetch_videofeedback_subset.py --n 60 --seed 42 --workers 8`（hf-mirror + 远程 ZIP 按需读取 + 并发 8 线程；59 条约 27s） |
| 获取时间 | 2026-12-19 |
| 用途 | P1 指标链路验证 / 方向 sanity check；**不用于训练**（60 条仍偏少） |
| 人工初判子集 | 10 条（低 3 / 中 4 / 高 3，含 5 条 auto frozen 复核），见 `data/processed/p0_human_init.jsonl`、`results/reports/p0_human_init_summary.md`；verdict usable 4 / fixable 2 / bad 4 |

## 2. 已知局限

- 60 条来自 680 条 test 的分层抽样（每个质量分层 1 条），只够看方向与分布，不足以定阈值或训练 reward；
- 视频来自 2024 年 10 个生成模型，画质/分辨率跨度大（256×256–768×432，2–3 秒，平均约 0.3MB/条），与当前模型分布可能不同；
- 人工分是 5 维 1–4 分，不是 pairwise 偏好；P2 需另构造偏好对；
- 元数据中的原始外链（tigerai.ca）在当前网络不可达，实际视频取自 HF 镜像中的 `test/videos_annotated.zip`；
- T2.1/T2.2/T3.1 需 `torch + transformers + CLIP 权重`（可选启用；缺依赖时报告标 `unavailable`）；dev10 用 CLIP ViT-B/32 验证，见 `results/reports/p1_t2t3_dev10.md`；T3.2 已实现（Qwen2.5-VL-3B 4-bit，默认关闭），dev10 区分度不足（见 `results/reports/p1_vlm_dev10.md`）；T5（OCR）仍未实现；
- `frozen_ratio > 0.10` 在 60 条上触发 21 条（fastsvd/ms 等低运动视频多）；P0 人工初判 5/5 全误报后暂调至 `0.50`，`exposure` 暗场阈值也按 4003452 放宽（见 `docs/metric_definitions.md` v0.5 变更记录）。

## 3. 后续规划（P2/P4）

- P2 扩样本：再抽 100–200 条 VideoFeedback（或按需）、加自造降质变体，构造 pointwise(≥200) / pairwise(≥500)；
- 划分：按 prompt 划分 train/val/test；保留「未见生成器」测试集；
- 数据源扩展时每条都补：来源、许可、采样脚本、checksum。

## 4. 使用与合规

- 仅本地研究/评测使用；不将原视频重新分发；
- 引用：VideoFeedback / VideoScore（arXiv:2406.15252）；数据集链接 https://huggingface.co/datasets/TIGER-Lab/VideoFeedback；
- 若后续引入新数据集：先核对许可（优先 Apache/CC），再写入本卡片。
