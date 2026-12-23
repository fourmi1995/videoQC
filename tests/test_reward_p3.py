"""P2 数据构建与 reward 模块基础测试（features / gbdt / calibrate / 划分与偏好对）。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from videoqc.data.build_dataset import (
    VARIANT_CATALOG,
    assign_splits,
    build_pair_rows,
    human_usable,
    ladder_labels,
    load_vlm_annotations,
    parent_quality_5,
    rubric_composite,
    vlm_labels,
    vlm_quality_5,
)
from videoqc.reward.calibrate import (
    apply_calibrator,
    best_threshold,
    expected_calibration_error,
    fit_calibrator,
)
from videoqc.reward.features import canonical_feature_names, extract_features, group_of
from videoqc.reward.gbdt import predict_gbdt, predict_rows, train_gbdt


def _toy_report(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    ssim = float(rng.uniform(0.8, 0.99))
    return {
        "video_path": "x.mp4",
        "prompt": "a red cube rotating on a table",
        "dimensions": {
            "T1.1_frame_ssim": {"raw": ssim, "normalized": ssim, "flag": None, "details": {"frames": 16}},
            "T1.2_flow_warp_error": {"raw": 0.02, "normalized": 0.8, "flag": None, "details": {"mag_mean": 0.1, "static_ratio": 1.0}},
            "T3.1_clip_i": {"raw": 0.3, "normalized": 0.5, "flag": None, "details": {"min": 0.25, "max": 0.35, "std": 0.01}},
            "T3.2_vlm_rubric": {
                "raw": 4, "normalized": 0.75, "flag": None,
                "details": {"scores": {"prompt_alignment": 4, "subject_consistency": 4, "temporal_quality": 3, "artifact_level": 2}},
            },
            "T4.1_sharpness": {"raw": 900.0, "normalized": 0.9, "flag": None, "details": {}},
            "T5.1_ocr_cer": {"raw": None, "normalized": None, "flag": "unavailable", "details": {}},
        },
        "decision": "accept",
        "score": 0.8,
        "meta": {
            "video": {"width": 512, "height": 320, "fps": 8.0, "duration_s": 2.0, "nb_frames": 16},
            "frames_used": 16,
            "frame_size_hw": [320, 512],
            "videoscore_mean": 2.5,
            "videoscore": {"scores": {"VQ": 2.6, "TC": 2.4, "DD": 2.2, "TVA": 2.5, "FC": 2.3}},
        },
    }


def _toy_point(seed: int = 0, clip: str = "c0", penalty: int = 0, variant: str = "original") -> dict:
    labels = ladder_labels(13, penalty)
    return {
        "cand_id": f"{clip}__{variant}",
        "clip_id": clip,
        "variant": variant,
        "penalty": penalty,
        "prompt": "a red cube rotating on a table",
        "source_model": "pika",
        "split": "train",
        "human_score_sum": 13,
        "labels": labels,
        "report": _toy_report(seed),
    }


class TestBuildDataset(unittest.TestCase):
    def test_quality_ladder_is_monotone(self) -> None:
        for hs in (7, 10, 11, 13, 15, 20):
            base = parent_quality_5(hs)
            qs = [ladder_labels(hs, p)["teacher_quality"] for p in range(0, 6)]
            self.assertEqual(qs[0], base)
            self.assertTrue(all(qs[i] >= qs[i + 1] for i in range(len(qs) - 1)))
        self.assertEqual(ladder_labels(13, 0)["teacher_usable"], human_usable(13))
        self.assertEqual(ladder_labels(7, 0)["teacher_usable"], 0)
        self.assertIn("wrong_prompt", {s.variant for s in VARIANT_CATALOG})
        self.assertEqual(len(VARIANT_CATALOG), 15)

    def test_splits_by_prompt_no_leak_and_unseen(self) -> None:
        clips = [{"clip_id": f"c{i:03d}", "source_model": "pika" if i % 5 else "fastsvd"} for i in range(40)]
        splits = assign_splits(clips, seed=7)
        self.assertEqual(set(splits), {c["clip_id"] for c in clips})
        self.assertEqual(len(splits), 40)
        unseen = [c["clip_id"] for c in clips if c["source_model"] == "fastsvd"]
        for cid in unseen:
            self.assertEqual(splits[cid], "test_unseen")
        # 同一个 clip 的变体只能落在同一 split（以 clip_id 为键）
        self.assertEqual(len(set(splits.values())), 4)

    def test_pairs_random_position_and_winner(self) -> None:
        points = []
        for penalty, variant in [(0, "original"), (1, "low_res_050"), (3, "frozen_070")]:
            p = _toy_point(seed=penalty, penalty=penalty, variant=variant)
            points.append(p)
        prefs = build_pair_rows(points, seed=42)
        kinds = {p["pair_kind"] for p in prefs}
        self.assertEqual(kinds, {"original_vs_variant", "variant_variant"})
        self.assertEqual(len(prefs), 3)  # 原片 vs 2 变体 + 2 变体之间 1 对
        winners = [p["winner"] for p in prefs]
        self.assertTrue(set(winners) <= {"a", "b"})
        for p in prefs:
            qa = next(x for x in points if x["cand_id"] == p["cand_a"])["labels"]["teacher_quality"]
            qb = next(x for x in points if x["cand_id"] == p["cand_b"])["labels"]["teacher_quality"]
            self.assertNotEqual(qa, qb)
            expected = p["cand_a"] if qa > qb else p["cand_b"]
            self.assertEqual(p["winner_cand"], expected)
            self.assertEqual(p["winner"], "a" if expected == p["cand_a"] else "b")
        # 位置随机：两方向都应出现（小样本用更多点验证）
        points_many = [(_toy_point(seed=i, clip=f"c{i % 5}", penalty=i % 4, variant=f"v{i % 4}")) for i in range(60)]
        big = build_pair_rows(points_many, seed=1)
        a_count = sum(1 for p in big if p["winner"] == "a")
        self.assertTrue(0.2 < a_count / len(big) < 0.8)

    def test_vlm_labels_preferred_over_ladder(self) -> None:
        """VLM 标注优先：原片 usable 由 verdict 决定，变体按 penalty 递减。"""
        ann = {
            "clip_id": "c0",
            "verdict": "usable",
            "primary_labels": ["subject_drift"],
            "rubric_scores": {
                "prompt_alignment": 4, "subject_consistency": 3,
                "temporal_quality": 4, "text_rendering": None, "artifact_level": 2,
            },
        }
        comp = rubric_composite(ann["rubric_scores"])
        self.assertAlmostEqual(comp, round((4 + 3 + 4) / 3 * 0.75 + 4 * 0.25, 4), places=4)
        self.assertEqual(vlm_quality_5(ann), round(comp))
        lab0 = vlm_labels(ann, 0)
        self.assertEqual(lab0["teacher_source"], "vlm_agent")
        self.assertEqual(lab0["teacher_usable"], 1)
        self.assertEqual(lab0["vlm_verdict"], "usable")
        self.assertEqual(lab0["vlm_primary_labels"], ["subject_drift"])
        lab2 = vlm_labels(ann, 2)
        self.assertEqual(lab2["teacher_source"], "vlm_agent_ladder")
        self.assertEqual(lab2["teacher_quality"], max(1, lab0["teacher_quality"] - 2))
        self.assertEqual(lab2["teacher_usable"], int(lab2["teacher_quality"] >= 3))
        # 无标注 → 回退阶梯
        fb = vlm_labels(None, 0, human_score_sum=13)
        self.assertEqual(fb["teacher_source"], "human_sum_ladder")
        self.assertEqual(fb["teacher_quality"], parent_quality_5(13))
        # verdict=bad 的原片即使 rubric 尚可也判不可用
        bad = dict(ann, verdict="bad")
        self.assertEqual(vlm_labels(bad, 0)["teacher_usable"], 0)

    def test_load_vlm_annotations(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ann.jsonl"
            p.write_text(
                json.dumps({"_note": "header"}) + "\n"
                + json.dumps({"clip_id": "a", "verdict": "usable"}) + "\n"
                + json.dumps({"clip_id": "b", "verdict": "bad"}) + "\n",
                encoding="utf-8",
            )
            got = load_vlm_annotations(p)
            self.assertEqual(set(got), {"a", "b"})
            self.assertEqual(got["b"]["verdict"], "bad")
            self.assertEqual(load_vlm_annotations(Path(td) / "missing.jsonl"), {})


class TestFeatures(unittest.TestCase):
    def test_extract_and_groups(self) -> None:
        f = extract_features(_toy_report(0))
        self.assertIn("T1.1_norm", f)
        self.assertIn("T3.1_raw", f)
        self.assertAlmostEqual(f["T3.2_prompt_alignment"], 4.0)
        self.assertAlmostEqual(f["VS_mean"], 2.5)
        self.assertEqual(f["prompt_has_motion_hint"], 1.0)
        self.assertEqual(group_of("T3.1_norm"), "clip")
        self.assertEqual(group_of("T3.2_prompt_alignment"), "vlm")
        self.assertEqual(group_of("VS_VQ"), "vs")
        self.assertEqual(group_of("T1.1_norm"), "pixel")
        self.assertNotIn("T5.1_norm", f)
        self.assertIn("T1.1_norm", canonical_feature_names())

    def test_feature_groups_filter(self) -> None:
        f = extract_features(_toy_report(0))
        only_pixel = {k: v for k, v in f.items() if group_of(k) == "pixel"}
        self.assertIn("T1.1_norm", only_pixel)
        self.assertNotIn("T3.1_norm", only_pixel)
        self.assertNotIn("VS_VQ", only_pixel)


class TestCalibrate(unittest.TestCase):
    def test_platt_and_isotonic_decode(self) -> None:
        rng = np.random.default_rng(0)
        scores = rng.normal(size=500)
        labels = (scores + rng.normal(scale=0.8, size=500) > 0).astype(int)
        for method in ("platt", "isotonic"):
            cal = fit_calibrator(scores.tolist(), labels.tolist(), method=method)
            self.assertEqual(cal["method"], method)
            self.assertEqual(cal["n"], 500)
            p_mid = apply_calibrator(cal, 0.0)
            p_hi = apply_calibrator(cal, 5.0)
            p_lo = apply_calibrator(cal, -5.0)
            self.assertTrue(0.0 <= p_lo <= p_mid <= p_hi <= 1.0)
            self.assertLess(p_lo, p_hi)
            json.dumps(cal)  # 必须可 JSON 序列化
        # 常数退化（单一类别）
        cal = fit_calibrator([0.1, 0.2, 0.3], [1, 1, 1], method="platt")
        self.assertAlmostEqual(apply_calibrator(cal, 999.0), 1.0, places=4)

    def test_ece_and_threshold(self) -> None:
        probs = [0.05] * 20 + [0.95] * 20
        labels = [0] * 20 + [1] * 20
        ece = expected_calibration_error(probs, labels, n_bins=10)
        self.assertLess(ece["ece"], 0.06)
        scores = np.linspace(0, 1, 40)
        good = (scores > 0.5).astype(int)
        cal = fit_calibrator(scores.tolist(), good.tolist(), method="platt")
        ps = [apply_calibrator(cal, float(s)) for s in scores]
        th = best_threshold(ps, good.tolist())
        self.assertIsNotNone(th["threshold"])
        self.assertGreater(th["value"], 0.95)


class TestGbdt(unittest.TestCase):
    def test_train_predict_roundtrip(self) -> None:
        rows = []
        for i in range(40):
            base = 20 if i % 2 == 0 else 8
            penalty = i % 4
            labels = ladder_labels(base, penalty)
            r = _toy_point(seed=i, clip=f"c{i:02d}", penalty=penalty, variant=f"v{penalty}")
            r["report"] = _toy_report(i)
            # 伪造一个与标签相关的特征
            r["report"]["dimensions"]["T1.2_flow_warp_error"]["normalized"] = float(labels["teacher_quality"]) / 5.0
            r["labels"] = labels
            rows.append(r)
        bundle = train_gbdt("", label_key="usable", rows=rows, model_type="gbdt", n_estimators=20)
        self.assertEqual(bundle["n_train"], 40)
        p = predict_gbdt(bundle, extract_features(rows[0]["report"], prompt=rows[0]["prompt"]))
        self.assertTrue(0.0 <= p <= 1.0)
        preds = predict_rows(bundle, rows[:5])
        self.assertEqual(preds.shape, (5,))
        self.assertTrue(np.all((preds >= 0) & (preds <= 1)))
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "m.joblib"
            from videoqc.reward.gbdt import load_bundle, save_bundle

            save_bundle(bundle, out)
            self.assertTrue(out.exists())
            self.assertTrue(out.with_suffix(".json").exists())
            loaded = load_bundle(out)
            p2 = predict_gbdt(loaded, extract_features(rows[0]["report"], prompt=rows[0]["prompt"]))
            self.assertAlmostEqual(p, p2, places=6)
            meta = json.loads(out.with_suffix(".json").read_text())
            self.assertEqual(meta["label_key"], "usable")
        # logreg 分支也能训练
        bundle_lr = train_gbdt("", label_key="usable", rows=rows, model_type="logreg", n_estimators=20)
        p3 = predict_rows(bundle_lr, rows[:5])
        self.assertTrue(np.all((p3 >= 0) & (p3 <= 1)))


if __name__ == "__main__":
    unittest.main()
