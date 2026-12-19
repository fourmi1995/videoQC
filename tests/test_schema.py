"""P0 骨架测试：schema 归一化与聚合（不依赖 GPU / 大模型）。"""

from __future__ import annotations

import unittest

from videoqc.schema import (
    SCHEMA_VERSION,
    ClipReport,
    DimensionScore,
    clamp01,
    normalize,
    weighted_total,
)


class TestNormalize(unittest.TestCase):
    def test_higher_is_better(self) -> None:
        self.assertEqual(normalize(0.0, 0.0, 10.0, "higher_is_better"), 0.0)
        self.assertEqual(normalize(5.0, 0.0, 10.0, "higher_is_better"), 0.5)
        self.assertEqual(normalize(10.0, 0.0, 10.0, "higher_is_better"), 1.0)
        self.assertEqual(normalize(999.0, 0.0, 10.0, "higher_is_better"), 1.0)  # clamp
        self.assertEqual(normalize(-5.0, 0.0, 10.0, "higher_is_better"), 0.0)

    def test_lower_is_better_inverts(self) -> None:
        self.assertEqual(normalize(0.0, 0.0, 0.1, "lower_is_better"), 1.0)
        self.assertEqual(normalize(0.05, 0.0, 0.1, "lower_is_better"), 0.5)
        self.assertEqual(normalize(0.1, 0.0, 0.1, "lower_is_better"), 0.0)

    def test_none_and_bad_interval(self) -> None:
        self.assertIsNone(normalize(None, 0.0, 1.0, "higher_is_better"))
        with self.assertRaises(ValueError):
            normalize(1.0, 1.0, 1.0, "higher_is_better")

    def test_clamp01(self) -> None:
        self.assertEqual(clamp01(-1.0), 0.0)
        self.assertEqual(clamp01(0.42), 0.42)
        self.assertEqual(clamp01(2.0), 1.0)


class TestWeightedTotal(unittest.TestCase):
    def _dims(self) -> dict[str, DimensionScore]:
        return {
            "a": DimensionScore(name="a", raw=0.9, normalized=0.8),
            "b": DimensionScore(name="b", raw=0.2, normalized=None, flag="unavailable"),
        }

    def test_weighted_total_skips_missing(self) -> None:
        total = weighted_total(self._dims(), {"a": 1.0, "b": 1.0})
        self.assertEqual(total, 0.8)

    def test_require_all_returns_none_on_missing(self) -> None:
        self.assertIsNone(weighted_total(self._dims(), {"a": 1.0, "b": 1.0}, require_all=True))

    def test_no_dimensions(self) -> None:
        self.assertIsNone(weighted_total({}, {"a": 1.0}))


class TestReport(unittest.TestCase):
    def test_report_to_dict(self) -> None:
        r = ClipReport(video_path="a.mp4", prompt="test")
        r.dimensions["T1.1"] = DimensionScore(name="T1.1", raw=0.9, normalized=0.85)
        d = r.to_dict()
        self.assertEqual(d["version"], SCHEMA_VERSION)
        self.assertEqual(d["dimensions"]["T1.1"]["normalized"], 0.85)
        self.assertEqual(d["decision"], "unknown")


if __name__ == "__main__":
    unittest.main()
