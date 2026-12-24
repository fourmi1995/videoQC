"""T5.1 OCR CER 的纯逻辑单测（不依赖 tesseract，用注入 backend）。"""

from __future__ import annotations

import unittest

import numpy as np

from videoqc.metrics.text import (
    char_error_rate,
    edit_distance,
    extract_expected_text,
    normalize_text,
    ocr_cer,
    word_error_rate,
)


class TestExtractExpectedText(unittest.TestCase):
    def test_quoted_text(self) -> None:
        p = "A statue with the words “In this temple, as in the hearts”"
        self.assertEqual(extract_expected_text(p), "In this temple, as in the hearts")

    def test_ascii_quotes(self) -> None:
        self.assertEqual(extract_expected_text('a sign saying "OPEN 24H"'), "OPEN 24H")

    def test_quoted_without_text_cue_is_ignored(self) -> None:
        """描述性文案里的引用（无 words/text 线索）不算渲染目标。"""
        p = "Working with Sora is the first time I’ve felt unchained as a filmmaker"
        self.assertIsNone(extract_expected_text(p))

    def test_labeled_text(self) -> None:
        self.assertEqual(extract_expected_text("logo with letters: covers shrift"), "covers shrift")

    def test_chinese_label(self) -> None:
        self.assertEqual(extract_expected_text("海报上写着：开业大吉"), "开业大吉")

    def test_none_when_no_text_clue(self) -> None:
        self.assertIsNone(extract_expected_text("a cat walking on grass"))
        self.assertIsNone(extract_expected_text(""))
        self.assertIsNone(extract_expected_text(None))


class TestEditDistanceAndRates(unittest.TestCase):
    def test_edit_distance(self) -> None:
        self.assertEqual(edit_distance("kitten", "sitting"), 3)
        self.assertEqual(edit_distance("", "abc"), 3)
        self.assertEqual(edit_distance("abc", "abc"), 0)

    def test_normalize_strips_punct_and_case(self) -> None:
        self.assertEqual(normalize_text("In THIS temple, forever!"), "in this temple forever")

    def test_cer_perfect_and_total_miss(self) -> None:
        self.assertEqual(char_error_rate("IN THIS TEMPLE", "In this temple"), 0.0)
        self.assertEqual(char_error_rate("", "In this temple"), 1.0)

    def test_cer_partial(self) -> None:
        # ref 归一化后 "abcd"（4 字符），预测 "abce" 差 1 → 0.25
        self.assertAlmostEqual(char_error_rate("abce", "abcd"), 0.25, places=4)

    def test_wer(self) -> None:
        self.assertEqual(word_error_rate("in this temple", "In this temple"), 0.0)
        self.assertAlmostEqual(word_error_rate("in a temple", "in this temple"), 1 / 3, places=4)


class TestOcrCer(unittest.TestCase):
    def _frames(self, n: int = 4):
        return [np.full((32, 64, 3), 255, dtype=np.uint8) for _ in range(n)]

    def test_min_cer_across_frames(self) -> None:
        # 第 0 帧识别错，第 2 帧正确 → 取最小 CER = 0
        texts = iter(["IN A TEMPLE", "IN THIS TEMPLE"])
        calls = {"n": 0}

        def backend(img):
            calls["n"] += 1
            return "IN A TEMPLE" if calls["n"] == 1 else ("IN THIS TEMPLE" if calls["n"] == 3 else "")

        res = ocr_cer(self._frames(), "In this temple", ocr_backend=backend, upscale=1)
        self.assertEqual(res["cer"], 0.0)
        self.assertFalse(res["text_missing"])
        self.assertEqual(res["best_frame"], 2)
        self.assertEqual(res["detected_frames"], [0, 2])
        self.assertEqual(res["backend"], "custom")

    def test_all_frames_miss_marks_text_missing(self) -> None:
        res = ocr_cer(self._frames(3), "In this temple", ocr_backend=lambda img: "", upscale=1)
        self.assertEqual(res["cer"], 1.0)
        self.assertTrue(res["text_missing"])
        self.assertIsNone(res["best_frame"])

    def test_backend_exception_does_not_break(self) -> None:
        def boom(img):
            raise RuntimeError("ocr crashed")

        res = ocr_cer(self._frames(2), "abc", ocr_backend=boom, upscale=1)
        self.assertEqual(res["cer"], 1.0)
        self.assertTrue(res["text_missing"])

    def test_empty_expected_raises(self) -> None:
        with self.assertRaises(ValueError):
            ocr_cer(self._frames(1), "", ocr_backend=lambda img: "x")

    def test_low_confidence_treated_as_missing(self) -> None:
        """tesseract 在无文字画面会吐低置信度噪声，应判为未检出。"""
        res = ocr_cer(
            self._frames(2), "In this temple", ocr_backend=lambda img: ("garbage", 12.0), upscale=1
        )
        self.assertEqual(res["cer"], 1.0)
        self.assertTrue(res["text_missing"])

    def test_high_confidence_tuple_backend(self) -> None:
        res = ocr_cer(
            self._frames(2), "In this temple", ocr_backend=lambda img: ("IN THIS TEMPLE", 92.5), upscale=1
        )
        self.assertEqual(res["cer"], 0.0)
        self.assertFalse(res["text_missing"])
        self.assertEqual(res["mean_conf"], 92.5)


if __name__ == "__main__":
    unittest.main()
