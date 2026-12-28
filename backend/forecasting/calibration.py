"""Forecast probability calibration (temperature scaling fitted ONLY on validation split)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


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


def apply_temperature_scaling(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply fitted validation temperature scaling to raw logits."""
    t = max(float(temperature), 1e-3)
    return sigmoid(np.asarray(logits, dtype=np.float64) / t)
