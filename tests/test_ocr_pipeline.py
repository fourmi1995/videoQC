"""T5.1 OCR CER 的 pipeline 集成测试（合成带文字视频 + 注入 backend）。"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HAVE_FFMPEG = bool(shutil.which("ffmpeg"))


def _make_text_video(td: str, text: str = "IN THIS TEMPLE") -> Path:
    """生成 12 帧、白底黑字的视频（字够大，tesseract 可识别）。"""
    from PIL import Image, ImageDraw, ImageFont

    mp4 = Path(td) / "text.mp4"
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 48)
    except Exception:  # noqa: BLE001
        font = ImageFont.load_default()
    frames = []
    for _ in range(12):
        img = Image.new("RGB", (640, 360), "white")
        ImageDraw.Draw(img).text((40, 150), text, fill="black", font=font)
        frames.append(np.asarray(img))
    proc = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x360", "-r", "6", "-i", "-",
            "-c:v", "mpeg4", "-q:v", "2", str(mp4),
        ],
        input=b"".join(f.tobytes() for f in frames),
        capture_output=True,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "ignore")[:300]
    return mp4


@unittest.skipUnless(HAVE_FFMPEG, "需要 ffmpeg")
class TestOcrPipeline(unittest.TestCase):
    def test_not_applicable_without_text_in_prompt(self) -> None:
        from videoqc.pipeline import score_video

        with tempfile.TemporaryDirectory() as td:
            mp4 = _make_text_video(td)
            rep = score_video(mp4, prompt="a statue sitting on a chair").to_dict()
        t51 = rep["dimensions"]["T5.1_ocr_cer"]
        self.assertEqual(t51["flag"], "not_applicable")
        self.assertIsNone(t51["raw"])
        self.assertIn("未给出要渲染的文字", t51["details"]["reason"])

    def test_not_applicable_without_prompt(self) -> None:
        from videoqc.pipeline import score_video

        with tempfile.TemporaryDirectory() as td:
            mp4 = _make_text_video(td)
            rep = score_video(mp4, prompt=None).to_dict()
        self.assertEqual(rep["dimensions"]["T5.1_ocr_cer"]["flag"], "not_applicable")

    def test_ocr_backend_injected_into_pipeline(self) -> None:
        """pipeline 走真实 OCR 路径时，用 mock 替换 tesseract 保证跨机稳定。"""
        from videoqc.pipeline import score_video

        with tempfile.TemporaryDirectory() as td:
            mp4 = _make_text_video(td)
            with patch("videoqc.metrics.text._tesseract_ocr", return_value="IN THIS TEMPLE"):
                rep = score_video(mp4, prompt='a sign with the words "In this temple"').to_dict()
        t51 = rep["dimensions"]["T5.1_ocr_cer"]
        self.assertEqual(t51["raw"], 0.0)
        self.assertEqual(t51["normalized"], 1.0)
        self.assertIsNone(t51["flag"])
        self.assertFalse(t51["details"]["text_missing"])
        self.assertEqual(t51["details"]["backend"], "tesseract")

    def test_missing_text_flags_text_error(self) -> None:
        from videoqc.pipeline import score_video

        with tempfile.TemporaryDirectory() as td:
            mp4 = _make_text_video(td)
            with patch("videoqc.metrics.text._tesseract_ocr", return_value=""):
                rep = score_video(mp4, prompt='a sign with the words "In this temple"').to_dict()
        t51 = rep["dimensions"]["T5.1_ocr_cer"]
        self.assertEqual(t51["raw"], 1.0)
        self.assertEqual(t51["normalized"], 0.0)
        self.assertEqual(t51["flag"], "text_error")
        self.assertTrue(t51["details"]["text_missing"])


if __name__ == "__main__":
    unittest.main()
