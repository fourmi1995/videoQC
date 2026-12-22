"""Reward 概率校准（Platt scaling / isotonic）与阈值选择（P3-3）。

约定：
  - 输入 `scores` 为任意实数 reward 分（越大越可用），`labels` ∈ {0, 1}；
  - `fit_calibrator` 返回**纯 JSON 可序列化**的参数 dict（可写入 results/models/*.json）；
  - `apply_calibrator` 把原始 reward 映射为校准后的可用概率 p_usable ∈ [0, 1]；
  - ECE 采用等频分箱（n_bins，不足时自动合并），另附 Brier 与可靠性曲线。
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def _as_arrays(scores: Sequence[float], labels: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if s.shape != y.shape:
        raise ValueError(f"scores 与 labels 长度不一致: {s.shape} vs {y.shape}")
    if s.size == 0:
        raise ValueError("scores 不能为空")
    return s, (y > 0.5).astype(np.float64)


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    z = np.asarray(z, dtype=np.float64)
    out = np.where(z >= 0, 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60))), np.exp(np.clip(z, -60, 60)) / (1.0 + np.exp(np.clip(z, -60, 60))))
    if out.ndim == 0:
        return float(out)
    return out


def expected_calibration_error(
    probs: Sequence[float],
    labels: Sequence[int],
    n_bins: int = 10,
) -> dict[str, Any]:
    """等频分箱 ECE（Expected Calibration Error）与可靠性曲线。

    返回 {"ece", "mce", "brier", "n", "bins": [{"lo","hi","mean_prob","mean_label","n"}]}。
    """
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if p.shape != y.shape:
        raise ValueError("probs 与 labels 长度不一致")
    n = int(p.size)
    if n == 0:
        return {"ece": None, "mce": None, "brier": None, "n": 0, "bins": []}
    y = (y > 0.5).astype(np.float64)
    p = np.clip(p, 0.0, 1.0)
    order = np.argsort(p, kind="stable")
    chunks = np.array_split(order, min(int(n_bins), n))
    bins: list[dict[str, Any]] = []
    ece = 0.0
    mce = 0.0
    for idx in chunks:
        if idx.size == 0:
            continue
        mp = float(p[idx].mean())
        ml = float(y[idx].mean())
        w = float(idx.size) / n
        gap = abs(mp - ml)
        ece += w * gap
        mce = max(mce, gap)
        bins.append(
            {
                "lo": round(float(p[idx].min()), 4),
                "hi": round(float(p[idx].max()), 4),
                "mean_prob": round(mp, 4),
                "mean_label": round(ml, 4),
                "n": int(idx.size),
            }
        )
    return {
        "ece": round(float(ece), 4),
        "mce": round(float(mce), 4),
        "brier": round(float(np.mean((p - y) ** 2)), 4),
        "n": n,
        "bins": bins,
    }


def fit_platt(scores: Sequence[float], labels: Sequence[int]) -> dict[str, Any]:
    """Platt scaling：在原始分上拟合单变量逻辑回归 p = sigmoid(a * s + b)。

    用 sklearn LogisticRegression（L2 极弱正则，防止完全可分时系数爆炸）求解；
    若样本全为同一类，退化为常数概率。
    """
    s, y = _as_arrays(scores, labels)
    cls = np.unique(y)
    if cls.size < 2:
        p = float(y.mean()) if y.size else 0.5
        return {"method": "platt", "a": 0.0, "b": float(math.log(max(p, 1e-6) / max(1 - p, 1e-6))), "constant": p}

    from sklearn.linear_model import LogisticRegression

    mu = float(s.mean())
    sd = float(s.std()) or 1.0
    z = ((s - mu) / sd).reshape(-1, 1)
    lr = LogisticRegression(C=1e3, solver="lbfgs", max_iter=1000)
    lr.fit(z, (y > 0.5).astype(int))
    coef = float(lr.coef_[0][0])
    intercept = float(lr.intercept_[0])
    a = coef / sd
    b = intercept - coef * mu / sd
    return {"method": "platt", "a": round(a, 6), "b": round(b, 6), "constant": None}


def fit_isotonic(scores: Sequence[float], labels: Sequence[int]) -> dict[str, Any]:
    """Isotonic regression（单调递增分段线性映射），输出节点数组（可 JSON 序列化）。"""
    s, y = _as_arrays(scores, labels)
    cls = np.unique(y)
    if cls.size < 2:
        p = float(y.mean()) if y.size else 0.5
        return {"method": "isotonic", "x": [float(s.min()), float(s.max())], "y": [p, p], "constant": p}
    from sklearn.isotonic import IsotonicRegression

    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(s, y)
    return {
        "method": "isotonic",
        "x": [round(float(v), 6) for v in iso.X_thresholds_],
        "y": [round(float(v), 6) for v in iso.y_thresholds_],
        "constant": None,
    }


def fit_calibrator(
    scores: Sequence[float],
    labels: Sequence[int],
    method: str = "platt",
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """拟合校准器（platt / isotonic），返回可序列化参数 + 原始/校准后 ECE。"""
    s, y = _as_arrays(scores, labels)
    m = str(method).lower()
    if m in ("platt", "sigmoid", "logistic"):
        cal = fit_platt(s, y)
    elif m in ("isotonic", "iso"):
        cal = fit_isotonic(s, y)
    else:
        raise ValueError(f"未知校准方法: {method!r}（可选 platt / isotonic）")

    raw_probs = np.clip(s, 0.0, 1.0)
    calibrated = [apply_calibrator(cal, float(v)) for v in s]
    cal["raw_ece"] = expected_calibration_error(raw_probs, y, n_bins)["ece"]
    cal["ece"] = expected_calibration_error(calibrated, y, n_bins)["ece"]
    cal["n"] = int(s.size)
    cal["pos_rate"] = round(float(y.mean()), 4)
    return cal


def apply_calibrator(calibrator: dict[str, Any], score: float) -> float:
    """把原始 reward 分映射为校准后的可用概率 ∈ [0, 1]。

    支持三种 method：
      - "identity"：原样（夹到 0–1，仅用于把原始分当概率的基线对照）；
      - "platt"：sigmoid(a * score + b)；
      - "isotonic"：在 (x, y) 节点上分段线性插值，越界 clamp。
    """
    m = str(calibrator.get("method", "platt")).lower()
    if calibrator.get("constant") is not None:
        return float(calibrator["constant"])
    s = float(score)
    if m == "identity":
        return float(min(1.0, max(0.0, s)))
    if m == "platt":
        a = float(calibrator.get("a", 1.0))
        b = float(calibrator.get("b", 0.0))
        return float(_sigmoid(a * s + b))
    if m == "isotonic":
        xs = calibrator.get("x") or []
        ys = calibrator.get("y") or []
        if not xs or not ys:
            return 0.5
        return float(min(1.0, max(0.0, np.interp(s, np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)))))
    raise ValueError(f"未知校准方法: {m!r}")


def best_threshold(
    probs: Sequence[float],
    labels: Sequence[int],
    *,
    metric: str = "balanced_accuracy",
) -> dict[str, Any]:
    """在给定校准概率上搜索二分类最佳阈值（默认 balanced accuracy），返回阈值与指标。"""
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    y = (np.asarray(labels, dtype=np.float64).reshape(-1) > 0.5).astype(int)
    if p.size == 0 or p.shape != y.shape:
        return {"threshold": None, "metric": metric, "value": None}
    cands = np.unique(np.round(np.concatenate([p, [0.5]]), 4))
    best: dict[str, Any] = {"threshold": 0.5, "metric": metric, "value": -1.0}
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    for t in cands:
        pred = (p >= t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        tpr = tp / n_pos if n_pos else 0.0
        tnr = tn / n_neg if n_neg else 0.0
        if metric == "balanced_accuracy":
            val = 0.5 * (tpr + tnr)
        elif metric == "f1":
            val = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        elif metric == "youden":
            val = tpr + tnr - 1.0
        else:
            raise ValueError(f"未知 metric: {metric!r}")
        if val > best["value"] + 1e-12 or (abs(val - best["value"]) <= 1e-12 and t < best["threshold"]):
            best = {
                "threshold": round(float(t), 4),
                "metric": metric,
                "value": round(float(val), 4),
                "tpr": round(float(tpr), 4),
                "tnr": round(float(tnr), 4),
                "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            }
    return best


def binary_metrics(probs: Sequence[float], labels: Sequence[int], threshold: float) -> dict[str, Any]:
    """给定阈值下的混淆矩阵指标（accept 精确率/召回率、误放率、误拒率）。"""
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    y = (np.asarray(labels, dtype=np.float64).reshape(-1) > 0.5).astype(int)
    pred = (p >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    n_pos = tp + fn
    n_neg = tn + fp
    return {
        "threshold": round(float(threshold), 4),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(tp / (tp + fp), 4) if (tp + fp) else None,
        "recall": round(tp / n_pos, 4) if n_pos else None,
        "specificity": round(tn / n_neg, 4) if n_neg else None,
        "false_accept_rate": round(fp / n_neg, 4) if n_neg else None,
        "false_reject_rate": round(fn / n_pos, 4) if n_pos else None,
        "balanced_accuracy": round(0.5 * ((tp / n_pos) if n_pos else 0.0) + 0.5 * ((tn / n_neg) if n_neg else 0.0), 4),
        "accuracy": round((tp + tn) / max(1, p.size), 4),
    }


__all__ = [
    "expected_calibration_error",
    "fit_calibrator",
    "fit_platt",
    "fit_isotonic",
    "apply_calibrator",
    "best_threshold",
    "binary_metrics",
]
