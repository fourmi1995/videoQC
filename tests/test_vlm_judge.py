"""T3.2 VLM rubric 的纯逻辑单测（不加载 3B 模型）+ pipeline 集成（mock）。"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from videoqc.judge.vlm_judge import (
    _aggregate_labels,
    _aggregate_scores,
    build_prompt,
    derive_failure_labels,
    parse_judge_output,
)
from videoqc.judge.rubric import RUBRIC

try:
    import scipy  # noqa: F401
    import skimage  # noqa: F401

    HAVE_CV = True
except Exception:  # noqa: BLE001
    HAVE_CV = False


class TestDefaultsAndConfig(unittest.TestCase):
    def test_default_model_is_qwen3_vl_8b(self) -> None:
        from videoqc.judge import vlm_judge

        self.assertEqual(vlm_judge.DEFAULT_VLM_MODEL, "Qwen/Qwen3-VL-8B-Instruct")

    def test_config_v05_thresholds(self) -> None:
        from videoqc.pipeline import load_config

        cfg = load_config("configs/metrics.yaml")
        self.assertEqual(cfg["version"], "0.8")
        self.assertEqual(cfg["metrics"]["T3.2_vlm_rubric"]["flag_below"], 2.5)
        self.assertEqual(cfg["metrics"]["T2.1_frame_frame_similarity"]["flag_below"], 0.976)
        vlm = cfg["vlm_judge"]
        self.assertEqual(vlm["n_samples"], 1)
        self.assertEqual(vlm["max_frames"], 8)
        self.assertTrue(vlm["evidence_first"])
        self.assertFalse(vlm["enabled"])


class TestPromptAndParse(unittest.TestCase):
    def test_build_prompt_contains_prompt_rubric_and_labels(self) -> None:
        text = build_prompt("a red ball rolling on grass", 8, RUBRIC)
        self.assertIn("a red ball rolling on grass", text)
        self.assertIn("8 帧", text)
        self.assertIn("prompt_alignment", text)
        self.assertIn("semantic_mismatch", text)
        self.assertIn("subject_drift", text)
        self.assertIn("JSON", text)

    def test_build_prompt_evidence_first(self) -> None:
        text = build_prompt("a cat jumps", 12, RUBRIC, evidence_first=True)
        self.assertIn("先证据、后打分", text)
        self.assertIn('"evidence"', text)
        self.assertIn("12 帧", text)
        self.assertIn("subject", text)

    def test_build_prompt_without_prompt_drops_alignment(self) -> None:
        """源数据无 prompt（hotshot 部分样本）时只评画面三维，不评 prompt 对齐。"""
        text = build_prompt("", 8, RUBRIC, evidence_first=True)
        self.assertIn("没有提供目标 prompt", text)
        self.assertNotIn("prompt_alignment: ", text.split("2) 对照 evidence")[-1])
        self.assertIn("subject_consistency", text)
        self.assertNotIn("semantic_mismatch）", text)

    def test_parse_evidence_field(self) -> None:
        raw = '{"evidence": {"prompt": "只有海", "subject": "主体变了"}, "scores": {"subject_consistency": 2}, "failure_labels": [], "rationale": "x"}'
        d = parse_judge_output(raw, RUBRIC)
        self.assertTrue(d["parse_ok"])
        self.assertEqual(d["evidence"]["subject"], "主体变了")
        self.assertEqual(d["scores"], {"subject_consistency": 2.0})

    def test_parse_valid_json_with_fence(self) -> None:
        raw = """```json
{"scores": {"prompt_alignment": 2, "subject_consistency": 4, "temporal_quality": 3,
 "text_rendering": null, "artifact_level": 2}, "failure_labels": ["semantic_mismatch", "unknown_x"],
 "rationale": "缺少动作"}
```"""
        d = parse_judge_output(raw, RUBRIC)
        self.assertTrue(d["parse_ok"])
        self.assertEqual(d["scores"]["prompt_alignment"], 2)
        self.assertEqual(d["scores"]["subject_consistency"], 4)
        self.assertNotIn("text_rendering", d["scores"])
        self.assertEqual(d["failure_labels"], ["semantic_mismatch"])
        self.assertEqual(d["rationale"], "缺少动作")

    def test_parse_with_leading_text_and_clamp(self) -> None:
        raw = '分析如下： {"scores": {"prompt_alignment": 9, "other": 3}, "failure_labels": "flicker, frozen", "rationale": "x"} 完毕'
        d = parse_judge_output(raw, RUBRIC)
        self.assertTrue(d["parse_ok"])
        self.assertEqual(d["scores"], {"prompt_alignment": 5.0})
        self.assertEqual(d["failure_labels"], ["flicker", "frozen"])

    def test_parse_invalid_returns_false(self) -> None:
        d = parse_judge_output("not a json at all", RUBRIC)
        self.assertFalse(d["parse_ok"])
        self.assertEqual(d["scores"], {})
        self.assertEqual(d["failure_labels"], [])
        self.assertIn("not a json", d["raw_output"])


class TestAggregation(unittest.TestCase):
    def test_scores_median_and_labels_majority(self) -> None:
        s = _aggregate_scores(
            [
                {"prompt_alignment": 2, "subject_consistency": 4},
                {"prompt_alignment": 3, "subject_consistency": 4},
                {"prompt_alignment": 1, "subject_consistency": 2},
            ],
            RUBRIC,
        )
        self.assertEqual(s["prompt_alignment"], 2)
        self.assertEqual(s["subject_consistency"], 4)
        labels = _aggregate_labels([["flicker"], ["flicker", "frozen"], []], 3)
        self.assertEqual(labels, ["flicker"])
        self.assertEqual(_aggregate_labels([["flicker"], ["frozen"]], 2), [])

    def test_derive_failure_labels(self) -> None:
        # artifact_level 不再推导 low_quality（evidence-first 全量 100% 自相矛盾，见 vlm_judge.py 注释）
        self.assertEqual(
            derive_failure_labels(
                {"prompt_alignment": 2, "subject_consistency": 1, "temporal_quality": 5, "artifact_level": 4}
            ),
            ["semantic_mismatch", "subject_drift"],
        )
        self.assertEqual(
            derive_failure_labels(
                {"prompt_alignment": 5, "subject_consistency": 5, "temporal_quality": 5, "artifact_level": 1}
            ),
            [],
        )


@unittest.skipUnless(HAVE_CV and shutil.which("ffmpeg"), "需要 ffmpeg + scikit-image/scipy")
class TestVlmPipelineIntegration(unittest.TestCase):
    def _make_video(self, td: str) -> Path:
        mp4 = Path(td) / "toy.mp4"
        frames = np.zeros((8, 64, 64, 3), dtype=np.uint8)
        for i in range(8):
            x = 8 + i * 4
            frames[i, 16:48, x : x + 8] = 200
        proc = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x64", "-r", "8", "-i", "-",
                "-c:v", "mpeg4", "-q:v", "3", str(mp4),
            ],
            input=frames.tobytes(),
            capture_output=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "ignore")[:300])
        return mp4

    def test_t32_disabled_by_default_and_enabled_with_mock(self) -> None:
        from videoqc.pipeline import score_video

        fake = {
            "model": "fake-vlm",
            "scores": {"prompt_alignment": 4, "subject_consistency": 5, "temporal_quality": 4,
                       "artifact_level": 4},
            "mean_score": 4.25,
            "failure_labels": [],
            "rationale": "基本符合",
            "frames_used": 8,
            "n_samples": 1,
            "parse_ok": True,
            "elapsed_s": 0.1,
        }
        with tempfile.TemporaryDirectory() as td:
            mp4 = self._make_video(td)
            # 默认关闭：T3.2 标 unavailable（不加载模型）
            with patch("videoqc.metrics.encoders.embed_images", side_effect=RuntimeError("no clip")):
                rep_off = score_video(mp4, prompt="a white square moving").to_dict()
            t32_off = rep_off["dimensions"]["T3.2_vlm_rubric"]
            self.assertEqual(t32_off["flag"], "unavailable")
            self.assertIn("未启用", t32_off["details"]["reason"])

            # vlm=True + mock score_frames
            with patch("videoqc.metrics.encoders.embed_images", side_effect=RuntimeError("no clip")), patch(
                "videoqc.judge.vlm_judge.score_frames", return_value=fake
            ) as m:
                rep_on = score_video(mp4, prompt="a white square moving", vlm=True).to_dict()
            m.assert_called_once()
            t32 = rep_on["dimensions"]["T3.2_vlm_rubric"]
            self.assertEqual(t32["raw"], 4.0)
            self.assertAlmostEqual(t32["normalized"], 0.75, places=4)
            self.assertIsNone(t32["flag"])
            self.assertEqual(t32["details"]["failure_labels"], [])
            self.assertEqual(rep_on["meta"]["models"]["vlm"], "fake-vlm")
            # 主评估默认参数：8 帧 / 1 采样 / evidence-first / max_new_tokens 自动
            kw = m.call_args.kwargs
            self.assertEqual(kw["max_frames"], 8)
            self.assertEqual(kw["n_samples"], 1)
            self.assertTrue(kw["evidence_first"])
            self.assertIsNone(kw["max_new_tokens"])

            # 语义检测：prompt_alignment≤2 → semantic_mismatch flag（config flag_below=2.5）
            fake_sem = dict(fake, scores=dict(fake["scores"], prompt_alignment=1), failure_labels=["semantic_mismatch"], semantic_mismatch=True)
            with patch("videoqc.metrics.encoders.embed_images", side_effect=RuntimeError("no clip")), patch(
                "videoqc.judge.vlm_judge.score_frames", return_value=fake_sem
            ):
                rep_sem = score_video(mp4, prompt="a white square moving", vlm=True).to_dict()
            t32_sem = rep_sem["dimensions"]["T3.2_vlm_rubric"]
            self.assertEqual(t32_sem["raw"], 1.0)
            self.assertEqual(t32_sem["flag"], "semantic_mismatch")
            self.assertIn("semantic_mismatch", rep_sem["dimensions"]["T3.2_vlm_rubric"]["details"]["failure_labels"])

    def test_videoscore_auto_scored_into_meta_and_gate(self) -> None:
        from videoqc.pipeline import score_video

        fake_vs = {
            "model": "fake-videoscore",
            "scores": {"VQ": 1.2, "TC": 1.1, "DD": 1.0, "TVA": 1.0, "FC": 1.0},
            "mean": 1.06,
            "num_frames": 48,
            "elapsed_s": 0.1,
        }
        with tempfile.TemporaryDirectory() as td:
            mp4 = self._make_video(td)
            with patch("videoqc.metrics.encoders.embed_images", side_effect=RuntimeError("no clip")), patch(
                "videoqc.judge.videoscore.score_videoscore", return_value=fake_vs
            ):
                rep = score_video(mp4, prompt="a white square moving", videoscore=True).to_dict()
            self.assertEqual(rep["meta"]["videoscore_mean"], 1.06)
            self.assertEqual(rep["meta"]["videoscore"]["model"], "fake-videoscore")
            self.assertNotEqual(rep["decision"], "accept")
            self.assertTrue(any("VideoScore fallback" in a for a in rep["suggested_actions"]))

    def test_videoscore_disabled_by_default(self) -> None:
        from videoqc.pipeline import score_video

        with tempfile.TemporaryDirectory() as td:
            mp4 = self._make_video(td)
            with patch("videoqc.metrics.encoders.embed_images", side_effect=RuntimeError("no clip")):
                rep = score_video(mp4, prompt="a white square moving").to_dict()
            self.assertIsNone(rep["meta"]["videoscore_mean"])
            self.assertIsNone(rep["meta"]["videoscore"])

    def test_videoscore_failure_degrades_gracefully(self) -> None:
        from videoqc.pipeline import score_video

        with tempfile.TemporaryDirectory() as td:
            mp4 = self._make_video(td)
            with patch("videoqc.metrics.encoders.embed_images", side_effect=RuntimeError("no clip")), patch(
                "videoqc.judge.videoscore.score_videoscore", side_effect=RuntimeError("no cuda")
            ):
                rep = score_video(mp4, prompt="a white square moving", videoscore=True).to_dict()
            self.assertIsNone(rep["meta"]["videoscore_mean"])
            self.assertIn("no cuda", rep["meta"]["videoscore"]["error"])


if __name__ == "__main__":
    unittest.main()
