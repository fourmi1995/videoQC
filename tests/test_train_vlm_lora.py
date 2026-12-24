"""Track B LoRA 的纯逻辑单测（不加载模型）。"""

from __future__ import annotations

import unittest

from scripts.train_vlm_lora import _auc, _pairwise_acc


class TestAuc(unittest.TestCase):
    def test_perfect_and_inverted(self) -> None:
        self.assertEqual(_auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]), 1.0)
        self.assertEqual(_auc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]), 0.0)

    def test_single_class_returns_none(self) -> None:
        self.assertIsNone(_auc([1, 1], [0.5, 0.4]))

    def test_ties_use_average_rank(self) -> None:
        # 全并列时 AUC 应为 0.5
        self.assertEqual(_auc([1, 0], [0.5, 0.5]), 0.5)


class TestPairwiseAcc(unittest.TestCase):
    def _by_id(self, spec: dict) -> dict:
        return {
            cid: {"clip_id": cid.split("__")[0], "labels": {"teacher_quality": q}}
            for cid, q in spec.items()
        }

    def test_agreement_counts_only_differing_quality(self) -> None:
        rows = [
            {"cand_id": "c1__original", "score": 4.0},
            {"cand_id": "c1__blur_3", "score": 2.0},
            {"cand_id": "c1__frozen_050", "score": 1.0},
        ]
        by_id = self._by_id({"c1__original": 4, "c1__blur_3": 3, "c1__frozen_050": 2})
        res = _pairwise_acc(rows, by_id)
        assert res is not None
        self.assertEqual(res["n"], 3)
        self.assertEqual(res["acc"], 1.0)

    def test_single_candidate_clip_skipped(self) -> None:
        rows = [{"cand_id": "c1__original", "score": 4.0}]
        self.assertIsNone(_pairwise_acc(rows, self._by_id({"c1__original": 4})))


if __name__ == "__main__":
    unittest.main()
