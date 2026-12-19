# VideoQC 数据集卡片（Dataset Card）

> 状态：P1 小样本已就绪 · 更新：2026-12-19

## 1. 当前数据集：`videofeedback-p1-subset-v0`

| 项 | 内容 |
|---|---|
| 名称 | `videofeedback-p1-subset-v0`（VideoQC P1 小样本） |
| 来源 | `TIGER-Lab/VideoFeedback`（Hugging Face；arXiv:2406.15252），split=`test`，config=`annotated` |
| 许可 | **Apache-2.0**（按 HF 数据卡） |
| 样本量 | **12 条视频**（680 条 test 中按 5 维人工总分分层抽样，seed=42） |
| 人工总分范围 | 8–20（5 维各 1–4 分；覆盖低/中/高质量） |
| 生成模型来源 | 8 个：t2vz、zs_576w、pika、anidiff、ms、hotshot、fastsvd 等 |
| 字段 | `prompt`、5 维人工分（visual quality / temporal consistency / dynamic degree / text-to-video alignment / factual consistency）、`frame_files`、`source_model`、`video_link` |
| 视频文件 | `data/raw/videofeedback/videos/{id}.mp4`（约 3 MB 合计；**不入 git**） |
| manifest | `data/processed/clips.jsonl`（入库，路径相对仓库根） |
| 拉取方式 | `python scripts/fetch_videofeedback_subset.py --n 12 --seed 42`（hf-mirror + 远程 ZIP 按需读取） |
| 获取时间 | 2026-12-19 |
| 用途 | P1 指标链路验证 / 方向 sanity check；**不用于训练**（样本太少） |

## 2. 已知局限

- 只有 12 条（每个质量分层抽 1 条），相关系数只能看方向，不能当结论；
- 视频来自 2024 年 11 个生成模型，画质/分辨率跨度大（256×256–768×432，2–3 秒），与当前模型分布可能不同；
- 人工分是 5 维 1–4 分，不是 pairwise 偏好；P2 需另构造偏好对；
- 元数据中的原始外链（tigerai.ca）在当前网络不可达，实际视频取自 HF 镜像中的 `test/videos_annotated.zip`；
- T2/T3/T5 指标在本地 CPU 档不可用，报告里标 `unavailable`。

## 3. 后续规划（P2/P4）

- P2 扩样本：再抽 100+ 条 VideoFeedback（或按需）、加自造降质变体，构造 pointwise(≥200) / pairwise(≥500)；
- 划分：按 prompt 划分 train/val/test；保留「未见生成器」测试集；
- 数据源扩展时每条都补：来源、许可、采样脚本、checksum。

## 4. 使用与合规

- 仅本地研究/评测使用；不将原视频重新分发；
- 引用：VideoFeedback / VideoScore（arXiv:2406.15252）；数据集链接 https://huggingface.co/datasets/TIGER-Lab/VideoFeedback；
- 若后续引入新数据集：先核对许可（优先 Apache/CC），再写入本卡片。
