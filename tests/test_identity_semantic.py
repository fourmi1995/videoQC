"""T2 / T3 指标单元测试（mock embedding，不依赖 torch / CLIP 权重）。"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from videoqc.metrics import identity, semantic

try:
    import scipy  # noqa: F401
    import skimage  # noqa: F401

    HAVE_CV = True
except Exception:  # noqa: BLE001
    HAVE_CV = False


def _unit(*vecs) -> np.ndarray:
    arr = np.asarray(vecs, dtype=np.float32)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


class TestFrameFrameSimilarity(unittest.TestCase):
    def test_known_cosines(self) -> None:
        emb = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * 3
        with patch.object(identity.encoders, "embed_images", return_value=emb) as m:
            r = identity.frame_frame_similarity(frames)
        m.assert_called_once()
        # adj: cos(e0,e1)=1, cos(e1,e2)=0 -> mean 0.5 / min 0 / std 0.5
        self.assertAlmostEqual(r["adj_mean"], 0.5, places=5)
        self.assertAlmostEqual(r["adj_min"], 0.0, places=5)
        self.assertAlmostEqual(r["adj_std"], 0.5, places=5)
        # all pairs: 1, 0, 0 -> mean 1/3 / min 0
        self.assertAlmostEqual(r["all_mean"], 1.0 / 3.0, places=5)
        self.assertAlmostEqual(r["all_min"], 0.0, places=5)
        self.assertEqual(r["pairs"], 3)
        self.assertEqual(r["frames"], 3)
        self.assertEqual(r["feature"], "clip")

    def test_all_pairs_sampled_at_most_32(self) -> None:
        emb = np.ones((20, 4), dtype=np.float32)
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        r = identity.frame_frame_similarity(None, embeddings=emb)
        self.assertEqual(r["all_pairs_total"], 190)
        self.assertEqual(r["pairs"], 32)
        self.assertAlmostEqual(r["adj_mean"], 1.0, places=5)
        self.assertAlmostEqual(r["all_min"], 1.0, places=5)

    def test_less_than_two_frames(self) -> None:
        emb = _unit([1.0, 0.0])
        r1 = identity.frame_frame_similarity(None, embeddings=emb)
        self.assertIsNone(r1["adj_mean"])
        self.assertEqual(r1["pairs"], 0)
        r0 = identity.frame_frame_similarity(None, embeddings=np.zeros((0, 4), dtype=np.float32))
        self.assertIsNone(r0["adj_mean"])
        self.assertEqual(r0["frames"], 0)

    def test_reference_similarity(self) -> None:
        frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * 2
        f_emb = _unit([1.0, 0.0], [0.0, 1.0])
        r_emb = _unit([1.0, 1.0])
        with patch.object(identity.encoders, "embed_images", side_effect=[f_emb, r_emb]) as m:
            r = identity.reference_similarity(frames, np.zeros((4, 4, 3), dtype=np.uint8))
        self.assertEqual(m.call_count, 2)
        self.assertAlmostEqual(r, 1.0 / np.sqrt(2.0), places=5)

    def test_reference_similarity_none(self) -> None:
        self.assertIsNone(identity.reference_similarity([], None))


class TestClipI(unittest.TestCase):
    def test_details_with_shared_embeddings(self) -> None:
        emb = _unit([1.0, 0.0], [0.0, 1.0], [1.0, 1.0])
        t_emb = _unit([1.0, 0.0])[0]
        with patch.object(semantic.encoders, "embed_text", return_value=t_emb) as mt:
            with patch.object(semantic.encoders, "embed_images", side_effect=AssertionError("不应重复算图像")):
                d = semantic.clip_i_details(None, "a cat", embeddings=emb)
        mt.assert_called_once()
        sims = [1.0, 0.0, 1.0 / np.sqrt(2.0)]
        self.assertAlmostEqual(d["mean"], float(np.mean(sims)), places=5)
        self.assertAlmostEqual(d["min"], 0.0, places=5)
        self.assertAlmostEqual(d["max"], 1.0, places=5)
        self.assertAlmostEqual(d["first"], 1.0, places=5)
        self.assertEqual(d["frames"], 3)

    def test_clip_i_frames_returns_mean(self) -> None:
        emb = _unit([1.0, 0.0], [0.0, 1.0])
        t_emb = _unit([1.0, 0.0])[0]
        with patch.object(semantic.encoders, "embed_text", return_value=t_emb):
            v = semantic.clip_i_frames(None, "a cat", embeddings=emb)
        self.assertAlmostEqual(v, 0.5, places=5)

    def test_empty_prompt(self) -> None:
        emb = _unit([1.0, 0.0])
        d = semantic.clip_i_details(None, "   ", embeddings=emb)
        self.assertIsNone(d["mean"])
        with self.assertRaises(ValueError):
            semantic.clip_i_frames(None, "", embeddings=emb)


@unittest.skipUnless(HAVE_CV and shutil.which("ffmpeg"), "需要 ffmpeg + scikit-image/scipy")
class TestPipelineClipIntegration(unittest.TestCase):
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

    def test_pipeline_wires_t2_t3(self) -> None:
        from videoqc.pipeline import score_video

        # 8 帧：第 1..7 帧相同，第 8 帧正交 -> adj 均值 = 6/7，最小 0
        emb = np.zeros((8, 4), dtype=np.float32)
        emb[:, 0] = 1.0
        emb[-1] = [0.0, 1.0, 0.0, 0.0]
        t_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            mp4 = self._make_video(td)
            with patch("videoqc.metrics.encoders.embed_images", return_value=emb), patch(
                "videoqc.metrics.encoders.embed_text", return_value=t_emb
            ):
                report = score_video(mp4, prompt="a moving white square")
            d = report.to_dict()
            t21 = d["dimensions"]["T2.1_frame_frame_similarity"]
            t22 = d["dimensions"]["T2.2_reference_similarity"]
            t31 = d["dimensions"]["T3.1_clip_i"]
            self.assertNotEqual(t21["flag"], "unavailable")
            self.assertAlmostEqual(t21["raw"], 6.0 / 7.0, places=4)
            self.assertAlmostEqual(t21["details"]["adj_min"], 0.0, places=5)
            self.assertIsNotNone(t21["normalized"])
            self.assertEqual(t22["flag"], "not_applicable")
            self.assertAlmostEqual(t31["raw"], 0.875, places=4)
            self.assertIsNotNone(t31["normalized"])
            from videoqc.metrics import encoders

            self.assertEqual(d["meta"]["models"]["clip"], encoders.model_name("clip"))
            self.assertNotIn("T2.1_frame_frame_similarity", d["meta"]["unavailable"])
            self.assertNotIn("T3.1_clip_i", d["meta"]["unavailable"])
            # T5.1 已实现：prompt 无文字线索时标 not_applicable，不再落 unavailable
            self.assertNotIn("T5.1_ocr_cer", d["meta"]["unavailable"])
            self.assertEqual(d["dimensions"]["T5.1_ocr_cer"]["flag"], "not_applicable")


if __name__ == "__main__":
    unittest.main()
