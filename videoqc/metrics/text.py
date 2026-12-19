"""T5 文字渲染指标（OCR CER/WER，可选）。

定义见 docs/metric_definitions.md §3.5。
"""

from __future__ import annotations


def ocr_cer(frames, expected_text: str) -> float:
    """T5.1 抽帧 OCR 结果与期望文字的字符错误率 CER（越小越好，0 为完全正确）。TODO(P1-4)。

    仅在 prompt / 期望文案包含文字时适用；否则返回 None 并标 not_applicable。
    """
    raise NotImplementedError("TODO(P1-4): OCR CER，见 metric_definitions T5.1")
