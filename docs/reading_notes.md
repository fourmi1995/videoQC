# VideoQC 阅读笔记（Reading Notes）

> 状态：P0-4 待填（模板已就绪）· 更新：2026-12-19
> 每篇按「要解决的问题 → 核心公式/直觉 → 我们的实验怎么验证」三行写。

## 1. VBench / VBench-2.0
- 要解决的问题：
- 核心维度与指标：
- 对 VideoQC 的启发（哪些维度抄/哪些不抄，为什么）：
- 对应实验：

## 2. VideoScore / VideoFeedback
- 要解决的问题：
- 数据集与标注协议：
- 对 VLM judge / 偏好数据的启发：
- 对应实验：

## 3. Flow Matching / Rectified Flow
- 公式与直觉：
- 与 DDPM 的关系：
- 对「视频质量为何与采样步数相关」的解释：
- 对应实验：

## 4. RLHF / DPO（Bradley-Terry 偏好建模）
- 损失与推导要点：
- pointwise vs pairwise：
- 对 reward 模型损失选择的启发：
- 对应实验：

## 5. Best-of-N / rejection sampling / reward hacking
- compute-optimal N 的直觉：
- over-optimization 现象与度量：
- 对闸门阈值/重试策略的启发：
- 对应实验：

## 6. 其它（LLM-as-judge bias / 校准）
- 关键论文与结论：
- 对应实现：
