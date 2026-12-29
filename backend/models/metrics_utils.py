"""Evaluation metrics, class imbalance, threshold optimization, and leak-free preprocessing."""
from __future__ import annotations

from typing import Any, Literal

import numpy as np
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler
from sklearn.utils.class_weight import compute_sample_weight


def _signed_log1p(X: np.ndarray) -> np.ndarray:
    """Apply sign-preserving log1p compression for heavy-tailed network features."""
    arr = np.asarray(X, dtype=np.float64)
    return np.sign(arr) * np.log1p(np.abs(arr))


def make_numeric_pipeline(
    drop_constant: bool = False,
    signed_log_transform: bool = False,
) -> Pipeline:
    """Create median-imputer + optional variance filter/log1p + robust-scaler pipeline.

    Default arguments preserve exact backward compatibility with existing saved models.
    ALWAYS fit ONLY on training splits to prevent data leakage.
    """
    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if drop_constant:
        steps.append(("var_filter", VarianceThreshold(threshold=0.0)))
    if signed_log_transform:
        steps.append(("signed_log1p", FunctionTransformer(_signed_log1p, feature_names_out="one-to-one")))
    steps.append(("scaler", RobustScaler()))
    return Pipeline(steps=steps)


def build_sample_weights(
    y: np.ndarray,
    strategy: Literal["none", "balanced", "sqrt_balanced"] = "balanced",
    max_weight: float = 5.0,
) -> np.ndarray | None:
    """Compute leak-free training sample weights for imbalanced classes."""
    if strategy == "none":
        return None
    y_arr = np.asarray(y, dtype=int)
    if len(y_arr) == 0:
        return None
    if strategy == "balanced":
        w = compute_sample_weight(class_weight="balanced", y=y_arr).astype(np.float32)
    elif strategy == "sqrt_balanced":
        raw = compute_sample_weight(class_weight="balanced", y=y_arr).astype(np.float64)
        w = np.sqrt(raw)
        mean_w = float(w.mean()) if w.size else 1.0
        w = (w / max(mean_w, 1e-8)).astype(np.float32)
    else:
        raise ValueError(f"Unsupported imbalance strategy: {strategy!r}")
    return np.clip(w, 0.2, float(max_weight)).astype(np.float32)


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


def compact_roc_curve(
    y_true: np.ndarray, y_prob: np.ndarray, max_points: int = 40
) -> list[dict[str, float]]:
    """Compute downsampled ROC curve points for JSON storage & plotting."""
    y_true = np.asarray(y_true, dtype=int)
    if len(np.unique(y_true)) < 2:
        return []
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    idxs = np.linspace(0, len(fpr) - 1, num=min(max_points, len(fpr)), dtype=int)
    pts: list[dict[str, float]] = []
    for i in idxs:
        t_val = float(thr[i])
        pts.append(
            {
                "fpr": round(float(fpr[i]), 4),
                "tpr": round(float(tpr[i]), 4),
                "threshold": round(t_val, 4) if np.isfinite(t_val) else 1.0,
            }
        )
    return pts


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: Literal["f1", "f2", "youden", "balanced_accuracy"] = "f1",
    min_threshold: float = 0.05,
    max_threshold: float = 0.95,
    num_candidates: int = 91,
) -> dict[str, float]:
    """Select an optimal binary decision threshold STRICTLY on a validation split.

    Never call this on the held-out test set for model/threshold selection.
    """
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if len(y_t) == 0 or len(np.unique(y_t)) < 2:
        return {"threshold": 0.5, "score": 0.0, "metric": metric}

    candidates = np.linspace(min_threshold, max_threshold, num_candidates)
    best_thr = 0.5
    best_score = -1.0

    for thr in candidates:
        pred = (y_p >= thr).astype(int)
        if metric == "f1":
            score = float(f1_score(y_t, pred, zero_division=0))
        elif metric == "f2":
            score = float(fbeta_score(y_t, pred, beta=2.0, zero_division=0))
        elif metric == "youden":
            tn, fp, fn, tp = confusion_matrix(y_t, pred, labels=[0, 1]).ravel()
            tpr = tp / max(tp + fn, 1)
            tnr = tn / max(tn + fp, 1)
            score = float(tpr + tnr - 1.0)
        elif metric == "balanced_accuracy":
            score = float(balanced_accuracy_score(y_t, pred))
        else:
            raise ValueError(f"Unsupported threshold metric: {metric!r}")
        if score > best_score:
            best_score = score
            best_thr = float(thr)

    return {
        "threshold": round(best_thr, 4),
        "score": round(best_score, 6),
        "metric": metric,
    }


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
    ll = float(log_loss(y_true, np.clip(y_prob, 1e-7, 1.0 - 1e-7), labels=[0, 1])) if len(y_true) else None
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    bal_acc = float(balanced_accuracy_score(y_true, y_pred)) if has_two else float(accuracy_score(y_true, y_pred))
    mcc = float(matthews_corrcoef(y_true, y_pred)) if has_two and len(np.unique(y_pred)) >= 2 else 0.0

    out: dict[str, Any] = {
        "n_samples": int(len(y_true)),
        "positive_rate": round(float(y_true.mean()), 6) if len(y_true) else 0.0,
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "balanced_accuracy": round(bal_acc, 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "specificity": round(float(specificity), 6),
        "fpr": round(float(fpr), 6),
        "fnr": round(float(fnr), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "mcc": round(mcc, 6),
        "roc_auc": round(roc_auc, 6) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 6) if pr_auc is not None else None,
        "brier_score": round(brier, 6),
        "log_loss": round(ll, 6) if ll is not None else None,
        "ece": compute_ece(y_true, y_prob),
        "confusion_matrix": cm.tolist(),
        "counts": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
    if include_curves:
        out["pr_curve"] = compact_pr_curve(y_true, y_prob)
        out["roc_curve"] = compact_roc_curve(y_true, y_prob)
        out["reliability_curve"] = reliability_curve(y_true, y_prob)
    return out


def compute_per_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    labels: list[int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute per-class precision, recall, F1, and support."""
    if labels is None:
        labels = list(range(len(class_names)))
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    prec = precision_score(y_t, y_p, labels=labels, average=None, zero_division=0)
    rec = recall_score(y_t, y_p, labels=labels, average=None, zero_division=0)
    f1 = f1_score(y_t, y_p, labels=labels, average=None, zero_division=0)
    report: dict[str, dict[str, Any]] = {}
    for idx, lbl in enumerate(labels):
        name = class_names[idx] if idx < len(class_names) else str(lbl)
        support = int((y_t == lbl).sum())
        report[name] = {
            "precision": round(float(prec[idx]), 6),
            "recall": round(float(rec[idx]), 6),
            "f1": round(float(f1[idx]), 6),
            "support": support,
        }
    return report


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    labels: list[int] | None = None,
    include_per_class: bool = False,
) -> dict[str, Any]:
    """Compute multiclass classification metrics with explicit class labels."""
    if labels is None:
        labels = list(range(len(class_names)))
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    present = sorted(set(y_true.tolist()))
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    out: dict[str, Any] = {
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
    if include_per_class:
        out["per_class"] = compute_per_class_metrics(y_true, y_pred, class_names, labels=labels)
    return out


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE and RMSE for attack intensity forecasting."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {"mae": round(mae, 6), "rmse": round(rmse, 6)}
