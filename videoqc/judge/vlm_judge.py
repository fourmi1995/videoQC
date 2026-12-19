"""本地 Qwen-VL judge（P2 实现）。

12GB 约束：使用 Qwen-VL 2B/3B 4-bit（不要 7B 全精度），视频抽稀到 8–16 帧。
细节见 VideoQC_项目执行方案.md §0.5 与 docs/annotation_guide.md。
"""

from __future__ import annotations

from typing import Any


def score_frames(
    frames,
    prompt: str,
    *,
    model: str = "Qwen3-VL-2B-Instruct-4bit",
    rubric: dict | None = None,
    n_samples: int = 1,
) -> dict[str, Any]:
    """对抽帧 + prompt 做 rubric 打分，返回各维度 1–5 分与失败标签。TODO(P2-3)。

    建议实现要点：
      - 多 prompt / 多次采样取中位数降低方差；pairwise 时随机 A/B 顺序；
      - 返回 {"scores": {...}, "failure_labels": [...], "rationale": str, "model": str}。
    """
    raise NotImplementedError("TODO(P2-3): 本地 Qwen-VL rubric 打分，见 docs/annotation_guide.md")
