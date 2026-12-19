"""Best-of-N 基础选择函数测试。"""

from __future__ import annotations

import unittest

from videoqc.bon.select import select_top_k


class TestSelectTopK(unittest.TestCase):
    def test_orders_desc_and_ties_by_id(self) -> None:
        scores = {"c": 0.5, "a": 0.9, "b": 0.5}
        self.assertEqual(select_top_k(scores, 1), ["a"])
        self.assertEqual(select_top_k(scores, 2), ["a", "b"])
        self.assertEqual(select_top_k(scores, 10), ["a", "b", "c"])
        self.assertEqual(select_top_k(scores, 0), [])


if __name__ == "__main__":
    unittest.main()
