"""Evaluation metrics, calibration, and leak-free preprocessing utilities."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


def make_numeric_pipeline() -> Pipeline:
    """Create median-imputer + robust-scaler pipeline (fit ONLY on training split)."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) for binary probabilities."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if mask.any():
            acc = y_true[mask].mean()
            conf = y_prob[mask].mean()
            ece += (mask.sum() / n) * abs(acc - conf)
    return float(round(ece, 6))


def reliability_curve(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> list[dict[str, Any]]:
    """Compute reliability diagram bins for forecast calibration inspection."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if mask.any():
            rows.append(
                {
                    "bin_low": round(float(lo), 2),
                    "bin_high": round(float(hi), 2),
                    "mean_predicted_prob": round(float(y_prob[mask].mean()), 4),
                    "observed_frequency": round(float(y_true[mask].mean()), 4),
                    "count": int(mask.sum()),
                }
            )
    return rows


def compact_pr_curve(
    y_true: np.ndarray, y_prob: np.ndarray, max_points: int = 40
) -> list[dict[str, float]]:
    """Compute downsampled Precision-Recall curve points for JSON storage & plotting."""
    y_true = np.asarray(y_true, dtype=int)
    if len(np.unique(y_true)) < 2:
        return []
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    idxs = np.linspace(0, len(prec) - 1, num=min(max_points, len(prec)), dtype=int)
    pts: list[dict[str, float]] = []
    for i in idxs:
        pts.append(
            {
                "recall": round(float(rec[i]), 4),
                "precision": round(float(prec[i]), 4),
                "threshold": round(float(thr[min(i, len(thr) - 1)]), 4) if len(thr) else 0.5,
            }
        )
    return pts


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    include_curves: bool = False,
) -> dict[str, Any]:
    """Compute comprehensive binary classification & calibration metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    y_pred = (y_prob >= threshold).astype(int)

    has_two = len(np.unique(y_true)) >= 2
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_two else None
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_two else None
    brier = float(brier_score_loss(y_true, y_prob))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    out: dict[str, Any] = {
        "n_samples": int(len(y_true)),
        "positive_rate": round(float(y_true.mean()), 6) if len(y_true) else 0.0,
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "roc_auc": round(roc_auc, 6) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 6) if pr_auc is not None else None,
        "brier_score": round(brier, 6),
        "ece": compute_ece(y_true, y_prob),
        "confusion_matrix": cm,
    }
    if include_curves:
        out["pr_curve"] = compact_pr_curve(y_true, y_prob)
        out["reliability_curve"] = reliability_curve(y_true, y_prob)
    return out


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    labels: list[int] | None = None,
) -> dict[str, Any]:
    """Compute multiclass classification metrics with explicit class labels."""
    if labels is None:
        labels = list(range(len(class_names)))
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    present = sorted(set(y_true.tolist()))
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return {
        "n_samples": int(len(y_true)),
        "classes_present_in_true": [class_names[i] for i in present if 0 <= i < len(class_names)],
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision_macro": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 6
        ),
        "recall_macro": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 6
        ),
        "f1_macro": round(
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6
        ),
        "f1_weighted": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 6
        ),
        "class_names": class_names,
        "confusion_matrix": cm,
    }


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE and RMSE for attack intensity forecasting."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {"mae": round(mae, 6), "rmse": round(rmse, 6)}
