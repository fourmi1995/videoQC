"""P1 本地 CPU 指标测试（numpy/scikit-image/scipy 缺失时跳过）。"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import scipy  # noqa: F401
    import skimage  # noqa: F401

    HAVE_CV = True
except Exception:  # noqa: BLE001
    HAVE_CV = False

from videoqc.io import subsample_indices


def _frames_const(h: int = 16, w: int = 16, k: int = 4, value: float = 0.0) -> list[np.ndarray]:
    return [np.full((h, w, 3), value, dtype=np.float32) for _ in range(k)]


@unittest.skipUnless(HAVE_CV, "需要 numpy / scikit-image / scipy")
class TestTemporalMetrics(unittest.TestCase):
    def test_temporal_jitter(self) -> None:
        from videoqc.metrics.temporal import temporal_jitter

        frames = [np.zeros((8, 8, 3), dtype=np.float32), np.full((8, 8, 3), 10.0, dtype=np.float32)]
        self.assertAlmostEqual(temporal_jitter(frames), 10.0, places=3)

    def test_frame_ssim_identical(self) -> None:
        from videoqc.metrics.temporal import frame_ssim

        frames = [np.full((32, 32, 3), 120, dtype=np.float32) for _ in range(3)]
        self.assertAlmostEqual(frame_ssim(frames), 1.0, places=4)

    def test_flicker(self) -> None:
        from videoqc.metrics.temporal import flicker

        frames = [np.full((8, 8, 3), 50.0, dtype=np.float32), np.full((8, 8, 3), 60.0, dtype=np.float32)]
        self.assertAlmostEqual(flicker(frames), 10.0, places=3)

    def test_flow_warp_error_small_for_shift(self) -> None:
        from videoqc.metrics.temporal import flow_analysis

        a = np.zeros((48, 64, 3), dtype=np.float32)
        a[12:36, 24:40] = 255.0
        b = np.roll(a, 2, axis=1)
        res = flow_analysis([a, b], max_side=64, max_pairs=2)
        self.assertEqual(res["pairs"], 1)
        self.assertLess(res["flow_warp_error"], 0.02)
        self.assertGreater(res["mag_mean"], 0.1)


@unittest.skipUnless(HAVE_CV, "需要 numpy / scikit-image / scipy")
class TestQualityMetrics(unittest.TestCase):
    def test_sharpness_and_frozen(self) -> None:
        from videoqc.metrics.quality import frozen_frame_ratio, sharpness

        self.assertEqual(frozen_frame_ratio(_frames_const(k=3)), 1.0)
        checker = np.indices((32, 32)).sum(axis=0) % 2 * 255.0
        frame = np.stack([checker] * 3, axis=-1).astype(np.float32)
        self.assertGreater(sharpness([frame]), 0.0)

    def test_exposure(self) -> None:
        from videoqc.metrics.quality import exposure_flag, exposure_stats

        black = exposure_stats(_frames_const(k=2, value=0.0))
        self.assertEqual(black["mean_luma"], 0.0)
        self.assertEqual(black["dark_ratio"], 1.0)
        self.assertEqual(exposure_flag(black), "low_quality")

        white = exposure_stats(_frames_const(k=2, value=255.0))
        self.assertEqual(white["bright_ratio"], 1.0)
        self.assertEqual(exposure_flag(white), "low_quality")

        mid = exposure_stats(_frames_const(k=2, value=120.0))
        self.assertIsNone(exposure_flag(mid))


class TestIoUtils(unittest.TestCase):
    def test_subsample_indices(self) -> None:
        idx = subsample_indices(24, 16)
        self.assertEqual(len(idx), 16)
        self.assertEqual(idx[0], 0)
        self.assertEqual(idx[-1], 23)
        self.assertEqual(subsample_indices(5, 16), [0, 1, 2, 3, 4])


@unittest.skipUnless(HAVE_CV and shutil.which("ffmpeg"), "需要 ffmpeg + scikit-image/scipy")
class TestPipelineEndToEnd(unittest.TestCase):
    def test_score_synthetic_video(self) -> None:
        from videoqc.pipeline import score_video

        with tempfile.TemporaryDirectory() as td:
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
            report = score_video(mp4, prompt="a moving white square")
            d = report.to_dict()
            self.assertEqual(d["meta"]["frames_used"], 8)
            self.assertIn("T1.3_temporal_jitter", d["dimensions"])
            self.assertIn("T1.2_flow_warp_error", d["dimensions"])
            t21 = d["dimensions"]["T2.1_frame_frame_similarity"]
            if t21["flag"] == "unavailable":
                # 无 torch/CLIP 权重的环境：降级为 unavailable
                self.assertIsNone(t21["raw"])
            else:
                self.assertIsNotNone(t21["raw"])
                self.assertIsNotNone(t21["normalized"])
            self.assertIsNotNone(d["dimensions"]["T1.3_temporal_jitter"]["normalized"])

    def test_videoscore_gate_uses_passed_mean(self) -> None:
        """v0.8 gate 曾因 meta 未定义直接抛 UnboundLocalError 卡死全链路。"""
        from videoqc.pipeline import score_video

        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "toy.mp4"
            frames = np.zeros((8, 64, 64, 3), dtype=np.uint8)
            for i in range(8):
                frames[i, 16:48, 8 + i * 4 : 16 + i * 4] = 200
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
            d = score_video(mp4, prompt="a moving white square", videoscore_mean=1.5).to_dict()
            self.assertEqual(d["meta"]["videoscore_mean"], 1.5)
            self.assertNotEqual(d["decision"], "accept")


if __name__ == "__main__":
    unittest.main()
