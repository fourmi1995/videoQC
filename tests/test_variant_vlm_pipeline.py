"""分片合并与变体 VLM 注入的纯逻辑单测（不依赖 GPU / 真实缓存）。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.inject_variant_vlm import build_dim


class TestBuildDim(unittest.TestCase):
    def test_prompt_clip_uses_prompt_alignment(self) -> None:
        dim = build_dim(
            {
                "scores": {
                    "prompt_alignment": 2,
                    "subject_consistency": 3,
                    "temporal_quality": 4,
                    "artifact_level": 2,
                },
                "composite": 2.75,
                "failure_labels": ["semantic_mismatch"],
            }
        )
        assert dim is not None
        self.assertEqual(dim["raw"], 2.0)
        self.assertAlmostEqual(dim["normalized"], 0.25, places=4)
        self.assertEqual(dim["flag"], "semantic_mismatch")
        self.assertTrue(dim["details"]["has_prompt"])

    def test_no_prompt_falls_back_to_mean(self) -> None:
        dim = build_dim(
            {"scores": {"subject_consistency": 4, "temporal_quality": 5, "artifact_level": 1}, "composite": 4.5}
        )
        assert dim is not None
        self.assertEqual(dim["raw"], 4.5)
        self.assertIsNone(dim["flag"])
        self.assertFalse(dim["details"]["has_prompt"])

    def test_empty_scores_returns_none(self) -> None:
        self.assertIsNone(build_dim({"scores": {}}))
        self.assertIsNone(build_dim({"error": "CUDA OOM"}))


class TestMergeShards(unittest.TestCase):
    def test_union_and_counts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            a = root / "s0.json"
            b = root / "s1.json"
            a.write_text(json.dumps({"config": {"n_samples": 1}, "scores": {"c1": {"composite": 4.0}}}), encoding="utf-8")
            b.write_text(
                json.dumps({"scores": {"c2": {"composite": 3.0}, "c3": {"error": "boom"}}}), encoding="utf-8"
            )
            out = root / "full.json"
            from scripts import merge_variant_vlm_shards as m

            argv = ["merge", "--inputs", str(a), str(b), "--out", str(out)]
            import sys

            old = sys.argv
            sys.argv = argv
            try:
                m.main()
            finally:
                sys.argv = old
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["n"], 3)
            self.assertEqual(data["n_error"], 1)
            self.assertEqual(data["conflicts"], 0)
            self.assertEqual(set(data["scores"]), {"c1", "c2", "c3"})


if __name__ == "__main__":
    unittest.main()
