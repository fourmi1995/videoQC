"""Track A：特征融合 GBDT / 逻辑回归基线（P3-1）。

职责：
  - 从 pointwise 候选（points.jsonl）的 `report` 提取特征（`reward.features.extract_features`）；
  - 训练二分类器（默认 HistGradientBoostingClassifier，可切 GradientBoostingClassifier / LogisticRegression）；
  - 支持特征分组消融（pixel / clip / vlm / vs）与缺失特征中位数填充；
  - 保存/加载模型包（joblib：estimator + 特征名 + 填充中位数 + 训练配置）；
  - `predict_gbdt(model, features)` 输出 0–1 可用概率（排序分）。

模型包（bundle）是 dict：
  {"kind": "gbdt"|"logreg"|"gbr", "features": [...], "medians": {...}, "estimator": <fitted>,
   "groups": [...], "label_key": "teacher_usable", "seed": 42, "train_metrics": {...}}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .features import canonical_feature_names, extract_features, group_of


def _joblib():
    import joblib

    return joblib


def points_to_matrix(
    points: Sequence[Mapping[str, Any]],
    *,
    groups: Iterable[str] | None = None,
    feature_names: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """把 pointwise 候选转成特征矩阵 (N, F)；缺失值为 NaN（由训练/推理时统一填充）。"""
    if feature_names is None:
        base = list(canonical_feature_names(groups))
        # extract_features 可能产出 canonical 之外的新特征；按首次出现顺序补齐，保证训练/推理列一致
        extra: set[str] = set()
        allow = set(groups) if groups is not None else None
        for p in points:
            for k in extract_features(p["report"], prompt=p.get("prompt")).keys():
                if allow is None or group_of(k) in allow:
                    extra.add(k)
        feature_names = list(base) + sorted(extra - set(base))
    names = list(feature_names)
    mat = np.full((len(points), len(names)), np.nan, dtype=np.float64)
    idx = {n: i for i, n in enumerate(names)}
    for r, p in enumerate(points):
        feats = extract_features(p["report"], prompt=p.get("prompt"))
        for k, v in feats.items():
            j = idx.get(k)
            if j is not None and v is not None:
                mat[r, j] = float(v)
    return mat, names


def _medians(X: np.ndarray) -> np.ndarray:
    """列中位数（全 NaN 列填 0），用于缺失特征填充。"""
    med = np.nanmedian(X, axis=0) if X.size else np.zeros(X.shape[1])
    med = np.where(np.isnan(med), 0.0, med)
    return med.astype(np.float64)


def _fill(X: np.ndarray, medians: Sequence[float]) -> np.ndarray:
    Xf = np.asarray(X, dtype=np.float64).copy()
    med = np.asarray(medians, dtype=np.float64)
    inds = np.where(np.isnan(Xf))
    if len(inds[0]):
        Xf[inds] = med[inds[1]]
    return Xf


def create_estimator(model_type: str = "gbdt", *, seed: int = 42, n_estimators: int = 300,
                     max_depth: int | None = 3, learning_rate: float = 0.05,
                     class_weight: str | None = None) -> Any:
    """创建分类器：gbdt=HistGradientBoosting，gb=GradientBoosting，logreg=逻辑回归。"""
    mt = str(model_type).lower()
    if mt in ("gbdt", "hgb", "hist"):
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            max_iter=int(n_estimators),
            max_depth=max_depth,
            learning_rate=float(learning_rate),
            min_samples_leaf=8,
            l2_regularization=0.1,
            class_weight=class_weight,
            random_state=int(seed),
        )
    if mt in ("gb", "gradient_boosting"):
        from sklearn.ensemble import GradientBoostingClassifier

        return GradientBoostingClassifier(
            n_estimators=int(n_estimators),
            max_depth=max_depth or 3,
            learning_rate=float(learning_rate),
            subsample=0.9,
            random_state=int(seed),
        )
    if mt in ("logreg", "lr", "logistic"):
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        return Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(C=1.0, max_iter=2000, class_weight=class_weight, random_state=int(seed))),
            ]
        )
    raise ValueError(f"未知 model_type: {model_type!r}（可选 gbdt / gb / logreg）")


def fit_estimator(
    X: np.ndarray,
    y: Sequence[int],
    *,
    model_type: str = "gbdt",
    seed: int = 42,
    sample_weight: Sequence[float] | None = None,
    n_estimators: int = 300,
    max_depth: int | None = 3,
    learning_rate: float = 0.05,
    class_weight: str | None = None,
) -> tuple[Any, np.ndarray]:
    """在已填充矩阵上拟合分类器；返回 (estimator, medians)。"""
    med = _medians(X)
    Xf = _fill(X, med)
    est = create_estimator(
        model_type, seed=seed, n_estimators=n_estimators, max_depth=max_depth,
        learning_rate=learning_rate, class_weight=class_weight,
    )
    y_arr = np.asarray(y, dtype=int)
    if sample_weight is not None and len(set(y_arr.tolist())) >= 2:
        est.fit(Xf, y_arr, **({"sample_weight": np.asarray(sample_weight, dtype=float)} if not hasattr(est, "steps") else {"lr__sample_weight": np.asarray(sample_weight, dtype=float)}))
    elif len(set(y_arr.tolist())) >= 2:
        est.fit(Xf, y_arr)
    else:
        # 只有单一类别时也拟合（返回常数概率由 predict_gbdt 兜底）
        est.fit(Xf, y_arr)
    return est, med


def _predict_proba(estimator: Any, Xf: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(Xf)
        classes = list(getattr(estimator, "classes_", [0, 1]))
        if 1 in classes:
            return proba[:, classes.index(1)].astype(np.float64)
        return np.zeros(Xf.shape[0], dtype=np.float64)
    raw = np.asarray(estimator.decision_function(Xf), dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(raw, -60, 60)))


def train_gbdt(
    features_path: str | Path,
    label_key: str = "usable",
    out_path: str | Path | None = None,
    *,
    groups: Iterable[str] | None = None,
    model_type: str = "gbdt",
    seed: int = 42,
    n_estimators: int = 300,
    max_depth: int | None = 3,
    learning_rate: float = 0.05,
    class_weight: str | None = None,
    rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """在标注数据（points.jsonl 或已加载 rows）上训练 GBDT/逻辑回归，返回模型包 bundle。

    `label_key` 是 labels dict 里的键并映射到外层：支持 `usable`（=labels.teacher_usable）、
    `quality`（≥3 → 1）；也支持直接传 `rows` 避免重复读盘。
    """
    if rows is None:
        rows = []
        for line in Path(features_path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "_note" in obj and "cand_id" not in obj:
                continue
            rows.append(obj)
    if not rows:
        raise ValueError("训练数据为空")

    key = str(label_key)
    if key in ("usable", "teacher_usable"):
        y = [int(r["labels"]["teacher_usable"]) for r in rows]
    elif key in ("quality", "teacher_quality"):
        y = [int(r["labels"]["teacher_quality"]) for r in rows]
    else:
        y = [int(r["labels"][key]) for r in rows]

    X, names = points_to_matrix(rows, groups=groups)
    est, med = fit_estimator(
        X, y, model_type=model_type, seed=seed,
        n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
        class_weight=class_weight,
    )
    bundle: dict[str, Any] = {
        "kind": str(model_type),
        "label_key": key,
        "features": names,
        "medians": [float(v) for v in med],
        "estimator": est,
        "groups": list(groups) if groups is not None else ["pixel", "clip", "vlm", "vs"],
        "seed": int(seed),
        "n_train": len(rows),
        "n_features": len(names),
    }
    if out_path:
        save_bundle(bundle, out_path)
    return bundle


def save_bundle(bundle: Mapping[str, Any], out_path: str | Path) -> Path:
    """保存模型包：joblib（estimator + numpy 中位数）+ 同名 .json 元信息。"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in bundle.items() if k != "estimator"}
    payload["estimator"] = bundle["estimator"]
    _joblib().dump(payload, out)
    meta = {k: v for k, v in bundle.items() if k in ("kind", "label_key", "features", "groups", "seed", "n_train", "n_features", "train_metrics")}
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def load_bundle(path: str | Path) -> dict[str, Any]:
    return dict(_joblib().load(Path(path)))


def predict_gbdt(model: Any, features: Mapping[str, float]) -> float:
    """输出 0–1 的可用概率 / 偏好分。

    `model` 可以是 `train_gbdt` 返回的 bundle，也可以是单独的 fitted estimator（则需传与训练一致的 dict）。
    """
    if isinstance(model, Mapping) and "features" in model and "estimator" in model:
        names = list(model["features"])
        med = np.asarray(model["medians"], dtype=np.float64)
        x = np.full((1, len(names)), np.nan, dtype=np.float64)
        for i, n in enumerate(names):
            v = features.get(n)
            if v is not None:
                x[0, i] = float(v)
        x = _fill(x, med)
        proba = _predict_proba(model["estimator"], x)
        return float(proba[0])
    # 直接传 estimator + dict：按 key 排序无法保证顺序，要求 features 已是对齐顺序的 dict 不现实 → 报错提示
    raise ValueError("predict_gbdt 需要 train_gbdt 返回的模型包（含 features/medians/estimator）")


def predict_rows(model: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """批量预测：rows 为 points 行（取 report+prompt），返回概率数组。"""
    names = list(model["features"])
    med = np.asarray(model["medians"], dtype=np.float64)
    X = np.full((len(rows), len(names)), np.nan, dtype=np.float64)
    idx = {n: i for i, n in enumerate(names)}
    for r, row in enumerate(rows):
        feats = extract_features(row["report"], prompt=row.get("prompt"))
        for k, v in feats.items():
            j = idx.get(k)
            if j is not None and v is not None:
                X[r, j] = float(v)
    Xf = _fill(X, med)
    return _predict_proba(model["estimator"], Xf)


__all__ = [
    "points_to_matrix",
    "create_estimator",
    "fit_estimator",
    "train_gbdt",
    "save_bundle",
    "load_bundle",
    "predict_gbdt",
    "predict_rows",
]
