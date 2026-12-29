"""Forecast probability calibration utilities (fitted ONLY on validation split).

Supports:
  - Global scalar temperature scaling (backward compatible with existing checkpoints)
  - Per-horizon temperature scaling (different sharpness at t+1 vs t+5)
  - Platt scaling (affine logit transform: a * logit + b)
  - Prior-odds shift adjustment (Saerens-style Bayes shift diagnostic)
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def logit(p: np.ndarray) -> np.ndarray:
    """Numerically stable inverse sigmoid."""
    clipped = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def fit_temperature_scaling(val_logits: np.ndarray, val_targets: np.ndarray) -> float:
    """Find optimal scalar temperature T > 0 minimizing validation NLL (BCE)."""
    logits = np.asarray(val_logits, dtype=np.float64).ravel()
    targets = np.asarray(val_targets, dtype=np.float64).ravel()
    if len(logits) == 0 or len(np.unique(targets)) < 2:
        return 1.0

    def nll(temp: float) -> float:
        p = np.clip(sigmoid(logits / temp), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(targets * np.log(p) + (1.0 - targets) * np.log(1.0 - p)))

    res = minimize_scalar(nll, bounds=(0.2, 8.0), method="bounded")
    return float(round(res.x, 4)) if res.success else 1.0


def apply_temperature_scaling(
    logits: np.ndarray,
    temperature: float | list[float] | np.ndarray,
) -> np.ndarray:
    """Apply scalar or per-horizon validation temperature scaling to raw logits."""
    arr = np.asarray(logits, dtype=np.float64)
    if isinstance(temperature, (list, tuple, np.ndarray)):
        t_vec = np.maximum(np.asarray(temperature, dtype=np.float64), 1e-3)
        return sigmoid(arr / t_vec)
    t = max(float(temperature), 1e-3)
    return sigmoid(arr / t)


def fit_per_horizon_temperatures(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
) -> list[float]:
    """Fit one temperature T_k per forecast horizon k=1..K on validation logits."""
    logits = np.asarray(val_logits, dtype=np.float64)
    targets = np.asarray(val_targets, dtype=np.float64)
    if logits.ndim != 2 or targets.shape != logits.shape:
        raise ValueError("Expected 2D arrays of matching shape (N, K)")
    return [
        fit_temperature_scaling(logits[:, k], targets[:, k])
        for k in range(logits.shape[1])
    ]


def fit_platt_scaling(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
) -> tuple[float, float]:
    """Fit affine Platt calibration p = sigmoid(a * logit + b) on validation split."""
    logits = np.asarray(val_logits, dtype=np.float64).ravel()
    targets = np.asarray(val_targets, dtype=np.float64).ravel()
    if len(logits) == 0 or len(np.unique(targets)) < 2:
        return 1.0, 0.0

    def nll(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        p = np.clip(sigmoid(a * logits + b), 1e-7, 1.0 - 1e-7)
        # Small L2 shrinkage toward identity (a=1, b=0) to avoid overfitting small val sets
        reg = 1e-3 * ((a - 1.0) ** 2 + b ** 2)
        return float(-np.mean(targets * np.log(p) + (1.0 - targets) * np.log(1.0 - p)) + reg)

    res = minimize(nll, x0=np.array([1.0, 0.0]), bounds=[(0.1, 5.0), (-5.0, 5.0)], method="L-BFGS-B")
    if not res.success:
        return 1.0, 0.0
    return float(round(res.x[0], 4)), float(round(res.x[1], 4))


def apply_platt_scaling(logits: np.ndarray, a: float, b: float) -> np.ndarray:
    """Apply fitted Platt scaling parameters (a, b) to raw logits."""
    return sigmoid(float(a) * np.asarray(logits, dtype=np.float64) + float(b))


def adjust_for_prior_shift(
    probs: np.ndarray,
    source_prior: float,
    target_prior: float,
) -> np.ndarray:
    """Adjust probabilities for known class-prior shift via Bayes odds ratio.

    Only use as an offline diagnostic or when the operational target prior is
    genuinely estimated from recent unlabeled/delayed monitoring telemetry.
    """
    p_s = min(max(float(source_prior), 1e-5), 1.0 - 1e-5)
    p_t = min(max(float(target_prior), 1e-5), 1.0 - 1e-5)
    log_shift = np.log((p_t / (1.0 - p_t)) / (p_s / (1.0 - p_s)))
    return sigmoid(logit(probs) + log_shift)
