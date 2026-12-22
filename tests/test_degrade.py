"""降质候选生成器（P2-2）测试。"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from videoqc.data.degrade import (
    DEGRADATIONS,
    FRAME_LEVEL,
    add_noise,
    apply_degradation,
    frame_shuffle,
    freeze,
    low_res,
    truncate,
    write_mp4,
)


def _toy_frames(k: int = 8, h: int = 48, w: int = 48) -> np.ndarray:
    arr = np.zeros((k, h, w, 3), dtype=np.uint8)
    for i in range(k):
        arr[i, :, :, 0] = i * 20
        arr[i, 8:24, 8 + i * 2 : 16 + i * 2] = 200
    return arr


class TestDegrade(unittest.TestCase):
    def test_low_res_keeps_shape_and_changes_content(self) -> None:
        f = _toy_frames()
        out = low_res(f, scale=0.25)
        self.assertEqual(out.shape, f.shape)
        self.assertEqual(out.dtype, np.uint8)
        self.assertFalse(np.array_equal(out, f))

    def test_noise_reproducible_with_seed(self) -> None:
        f = _toy_frames()
        a = add_noise(f, sigma=15, seed=7)
        b = add_noise(f, sigma=15, seed=7)
        c = add_noise(f, sigma=15, seed=8)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))
        self.assertEqual(add_noise(f, sigma=0).tobytes(), f.tobytes())

    def test_truncate(self) -> None:
        f = _toy_frames(8)
        self.assertEqual(truncate(f, 0.5).shape[0], 4)
        self.assertEqual(truncate(f, 1.0).shape[0], 8)
        with self.assertRaises(ValueError):
            truncate(f, 0.0)

    def test_frame_shuffle_adjacent_and_random(self) -> None:
        f = _toy_frames(6)
        adj = frame_shuffle(f, adjacent=True)
        self.assertEqual(adj.shape, f.shape)
        self.assertTrue(np.array_equal(adj[0], f[1]))
        self.assertTrue(np.array_equal(adj[1], f[0]))
        self.assertTrue(np.array_equal(adj[2], f[3]))
        rnd = frame_shuffle(f, seed=3, adjacent=False)
        self.assertTrue(np.array_equal(frame_shuffle(f, seed=3, adjacent=False), rnd))
        self.assertEqual(sorted(rnd.reshape(6, -1)[:, 0].tolist()), sorted(f.reshape(6, -1)[:, 0].tolist()))

    def test_freeze(self) -> None:
        f = _toy_frames(8)
        out = freeze(f, ratio=0.5, hold_index=2)
        self.assertEqual(out.shape, f.shape)
        self.assertTrue(np.array_equal(out[4], f[2]))
        self.assertTrue(np.array_equal(out[7], f[2]))
        self.assertTrue(np.array_equal(out[0], f[0]))

    def test_apply_degradation_dispatch_and_errors(self) -> None:
        f = _toy_frames()
        for name in FRAME_LEVEL:
            out = apply_degradation(f, name)
            if name == "truncate":
                self.assertEqual(out.shape[0], 4)
            else:
                self.assertEqual(out.shape, f.shape)
        with self.assertRaises(ValueError):
            apply_degradation(f, "fewer_steps")
        with self.assertRaises(ValueError):
            apply_degradation(f, "nope")
        self.assertIn("wrong_prompt", DEGRADATIONS)

    @unittest.skipUnless(shutil.which("ffmpeg"), "需要 ffmpeg")
    def test_write_mp4(self) -> None:
        f = _toy_frames()
        with tempfile.TemporaryDirectory() as td:
            out = write_mp4(f, Path(td) / "deg.mp4", fps=8)
            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
