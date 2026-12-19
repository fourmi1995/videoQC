"""CLI 与 rubric 骨架测试。"""

from __future__ import annotations

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout

from videoqc.cli import METRICS, main


class TestCli(unittest.TestCase):
    def test_list_metrics(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--list-metrics"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("T1.1", out)
        self.assertIn("T5.1", out)
        # title + header + rows + blank + note
        self.assertEqual(out.count("\n"), len(METRICS) + 4)
        self.assertIn("videoqc", out)

    def test_score_missing_file_returns_1(self) -> None:
        buf = io.StringIO()
        with redirect_stderr(buf):
            rc = main(["score", "definitely-not-exists.mp4"])
        self.assertEqual(rc, 1)
        self.assertIn("文件不存在", buf.getvalue())


class TestRubric(unittest.TestCase):
    def test_rubric_has_core_dimensions(self) -> None:
        from videoqc.judge.rubric import FAILURE_LABELS, RUBRIC

        for key in ("prompt_alignment", "subject_consistency", "temporal_quality", "artifact_level"):
            self.assertIn(key, RUBRIC)
            self.assertIn("question", RUBRIC[key])
        self.assertIn("flicker", FAILURE_LABELS)


if __name__ == "__main__":
    unittest.main()
