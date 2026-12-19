"""降质候选生成器（P2-2）：不重新生成，直接对已有 clip 做可控降质。

用法设想：
  clipped = apply_degradation(frames, "frame_shuffle")
  clipped = apply_degradation(frames, "low_res", scale=0.5)
"""

from __future__ import annotations

DEGRADATIONS: tuple[str, ...] = (
    "fewer_steps",      # 若保留生成配置：减少采样步数重生成（可选）
    "low_res",          # 降低分辨率后还原尺寸
    "noise",            # 高斯噪声 / 视频压缩噪声
    "truncate",         # 截断帧序列
    "frame_shuffle",    # 相邻帧乱序 / 交换
    "frozen",           # 冻结部分帧（重复帧）
    "wrong_prompt",     # 元数据层替换 prompt（不改视频）
)


def apply_degradation(frames, name: str, **kwargs):
    """按 name 对帧序列做降质变换，返回新的帧列表。TODO(P2-2)。"""
    raise NotImplementedError(
        f"TODO(P2-2): degrade={name!r} 尚未实现；可用列表: {', '.join(DEGRADATIONS)}"
    )
