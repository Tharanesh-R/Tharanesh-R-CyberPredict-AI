"""Concept Drift & Emerging Attack Intelligence Monitor (pure NumPy/SciPy).

Implements:
  - Page-Hinkley sequential change detector
  - ADWIN-inspired adaptive two-window mean-shift detector
  - Feature-level two-sample KS-test & Population Stability Index (PSI)
  - Protocol distribution Jensen-Shannon divergence
  - Prediction-confidence degradation tracking

Drift severity levels: NORMAL | LOW_DRIFT | MODERATE_DRIFT | HIGH_DRIFT | CRITICAL_DRIFT
NOTE: Drift alone is NEVER treated as proof of an attack — it signals distribution shift.
"""
from __future__ import annotations

import collections
import json
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
from scipy.stats import ks_2samp

from backend.app.config import TRAINED_MODELS_DIR
from backend.storage.database import CyberPredictStore, get_store


def _classify_drift_severity(score: float) -> tuple[str, str]:
    if score >= 0.75:
        return "CRITICAL_DRIFT", "Freeze auto-promotion, collect drift samples, and trigger candidate model evaluation."
    if score >= 0.50:
        return "HIGH_DRIFT", "Collect drift-window samples and schedule candidate model retraining/evaluation."
    if score >= 0.30:
        return "MODERATE_DRIFT", "Monitor closely and gather additional labelled verification samples."
    if score >= 0.15:
        return "LOW_DRIFT", "Minor shift observed; keep collecting telemetry."
    return "NORMAL", "No action required."


def _compute_psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    if len(ref) < 10 or len(cur) < 10:
        return 0.0
    quantiles = np.linspace(0.0, 100.0, bins + 1)
    edges = np.unique(np.percentile(ref, quantiles))
    if len(edges) < 3:
        return 0.0
    ref_hist, _ = np.histogram(ref, bins=edges)
    cur_hist, _ = np.histogram(cur, bins=edges)
    ref_p = np.clip(ref_hist / max(ref_hist.sum(), 1), 1e-4, 1.0)
    cur_p = np.clip(cur_hist / max(cur_hist.sum(), 1), 1e-4, 1.0)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def _js_divergence(p: dict[str, float], q: dict[str, float]) -> float:
    keys = sorted(set(p) | set(q))
    if not keys:
        return 0.0
    pa = np.array([max(p.get(k, 0.0), 1e-9) for k in keys], dtype=np.float64)
    qa = np.array([max(q.get(k, 0.0), 1e-9) for k in keys], dtype=np.float64)
    pa /= pa.sum()
    qa /= qa.sum()
    m = 0.5 * (pa + qa)
    kl_pm = float(np.sum(pa * np.log2(pa / m)))
    kl_qm = float(np.sum(qa * np.log2(qa / m)))
    return float(min(max(0.5 * (kl_pm + kl_qm), 0.0), 1.0))


class PageHinkleyDetector:
    """Sequential mean-shift detector (Page, 1954)."""

    def __init__(self, delta: float = 0.005, threshold: float = 12.0, alpha: float = 0.99) -> None:
        self.delta = delta
        self.threshold = threshold
        self.alpha = alpha
        self.mean = 0.0
        self.sum_pos = 0.0
        self.min_pos = 0.0
        self.n = 0

    def update(self, value: float) -> tuple[bool, float]:
        self.n += 1
        if self.n == 1:
            self.mean = value
            return False, 0.0
        self.mean = self.alpha * self.mean + (1.0 - self.alpha) * value
        self.sum_pos += value - self.mean - self.delta
        self.min_pos = min(self.min_pos, self.sum_pos)
        stat = self.sum_pos - self.min_pos
        return stat > self.threshold, float(stat)

    def reset(self) -> None:
        self.mean = 0.0
        self.sum_pos = 0.0
        self.min_pos = 0.0
        self.n = 0


def adwin_mean_shift_score(values: list[float], min_window: int = 12) -> tuple[bool, float]:
    """ADWIN-inspired Hoeffding-bound test across candidate window splits."""
    n = len(values)
    if n < min_window * 2:
        return False, 0.0
    arr = np.asarray(values, dtype=np.float64)
    best_ratio = 0.0
    detected = False
    step = max(1, n // 20)
    for split in range(min_window, n - min_window + 1, step):
        w0 = arr[:split]
        w1 = arr[split:]
        diff = abs(float(np.mean(w0) - np.mean(w1)))
        m = 1.0 / (1.0 / len(w0) + 1.0 / len(w1))
        var = max(float(np.var(arr)), 1e-6)
        eps = float(np.sqrt((2.0 * var / m) * np.log(4.0 / 0.05)) + (2.0 / (3.0 * m)) * np.log(4.0 / 0.05))
        ratio = diff / max(eps, 1e-6)
        if ratio > best_ratio:
            best_ratio = ratio
        if diff > eps:
            detected = True
    return detected, round(float(min(best_ratio, 5.0)), 4)


class ConceptDriftMonitor:
    """Monitors feature, prediction, volume, confidence & protocol drift vs training reference."""

    def __init__(self, store: CyberPredictStore | None = None, model_version: str = "cicids-v1") -> None:
        self.store = store or get_store()
        self.model_version = model_version
        self._lock = threading.RLock()
        self._ph_conf = PageHinkleyDetector(delta=0.01, threshold=5.0)
        self._ph_rate = PageHinkleyDetector(delta=0.5, threshold=25.0)
        self._recent_probs: collections.deque[float] = collections.deque(maxlen=240)
        self._recent_confs: collections.deque[float] = collections.deque(maxlen=240)
        self._recent_pkts_s: collections.deque[float] = collections.deque(maxlen=240)
        self._recent_protos: collections.Counter[str] = collections.Counter()
        self._recent_scaled_features: collections.deque[np.ndarray] = collections.deque(maxlen=200)
        self._ref_bg: np.ndarray | None = None
        self._ref_cols: list[str] = []
        self._ref_protos: dict[str, float] = {"TCP": 0.85, "UDP": 0.14, "ICMP": 0.01}
        self._last_report: dict[str, Any] = {
            "severity": "NORMAL",
            "drift_score": 0.0,
            "recommended_action": "No action required.",
            "affected_features": [],
            "methods": {},
            "model_version": model_version,
            "samples_observed": 0,
            "note": "Drift alone is NOT proof of an attack.",
        }
        self._load_reference()

    def _load_reference(self) -> None:
        bg_path = TRAINED_MODELS_DIR / "detection_cicids" / "shap_background.npy"
        det_path = TRAINED_MODELS_DIR / "detection_cicids" / "binary_detector.joblib"
        if bg_path.exists():
            self._ref_bg = np.load(bg_path).astype(np.float64)
        if det_path.exists():
            try:
                import joblib

                self._ref_cols = list(joblib.load(det_path)["feature_columns"])
            except Exception:
                self._ref_cols = []

    def observe_flow(
        self,
        *,
        attack_prob: float,
        confidence: float,
        protocol: str,
        scaled_vector: np.ndarray | None = None,
    ) -> None:
        with self._lock:
            self._recent_probs.append(float(attack_prob))
            self._recent_confs.append(float(confidence))
            self._recent_protos[protocol] += 1
            self._ph_conf.update(1.0 - float(confidence))
            if scaled_vector is not None:
                self._recent_scaled_features.append(np.asarray(scaled_vector, dtype=np.float64))

    def observe_traffic_rate(self, packets_per_sec: float) -> None:
        with self._lock:
            self._recent_pkts_s.append(float(packets_per_sec))
            self._ph_rate.update(float(packets_per_sec))

    def evaluate(self, persist: bool = True) -> dict[str, Any]:
        with self._lock:
            n_feat = len(self._recent_scaled_features)
            n_prob = len(self._recent_probs)
            now = time.time()

            # 1. Feature-level KS + PSI drift vs training reference background
            drifted_features: list[dict[str, Any]] = []
            max_psi = 0.0
            if self._ref_bg is not None and n_feat >= 15:
                cur_mat = np.vstack(list(self._recent_scaled_features))
                n_cols = min(self._ref_bg.shape[1], cur_mat.shape[1])
                for j in range(n_cols):
                    ref_col = self._ref_bg[:, j]
                    if float(np.std(ref_col)) < 1e-6:
                        continue
                    cur_col = cur_mat[:, j]
                    stat, pval = ks_2samp(ref_col, cur_col)
                    psi = _compute_psi(ref_col, cur_col)
                    if psi > max_psi:
                        max_psi = psi
                    if psi >= 0.2 or (stat >= 0.35 and pval < 0.01):
                        fname = self._ref_cols[j] if j < len(self._ref_cols) else f"f{j}"
                        drifted_features.append(
                            {"feature": fname, "ks_stat": round(float(stat), 3), "psi": round(psi, 3)}
                        )
                drifted_features.sort(key=lambda x: (x["psi"], x["ks_stat"]), reverse=True)
                drifted_features = drifted_features[:12]

            # 2. ADWIN-inspired window shift on attack probabilities & traffic rate
            adwin_prob_flag, adwin_prob_ratio = adwin_mean_shift_score(list(self._recent_probs))
            adwin_rate_flag, adwin_rate_ratio = adwin_mean_shift_score(list(self._recent_pkts_s))

            # 3. Protocol JS divergence
            tot_p = sum(self._recent_protos.values())
            proto_js = 0.0
            if tot_p >= 10:
                cur_proto = {k: v / tot_p for k, v in self._recent_protos.items()}
                proto_js = _js_divergence(self._ref_protos, cur_proto)

            # 4. Page-Hinkley confidence degradation
            ph_conf_score = max(0.0, self._ph_conf.sum_pos - self._ph_conf.min_pos)
            ph_norm = min(ph_conf_score / max(self._ph_conf.threshold, 1.0), 1.0)

            # Composite normalized drift score [0, 1]
            feat_component = min(max_psi / 0.5, 1.0) if max_psi > 0 else 0.0
            adwin_component = min(max(adwin_prob_ratio, adwin_rate_ratio) / 2.0, 1.0)
            composite = float(
                np.clip(0.45 * feat_component + 0.25 * adwin_component + 0.20 * proto_js + 0.10 * ph_norm, 0.0, 1.0)
            )
            severity, action = _classify_drift_severity(composite)

            report = {
                "drift_id": f"DRF-{uuid.uuid4().hex[:8].upper()}",
                "timestamp": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
                "epoch_ts": now,
                "severity": severity,
                "drift_score": round(composite, 4),
                "detection_method": "KS+PSI+ADWIN+PageHinkley+JS",
                "model_version": self.model_version,
                "samples_observed": n_prob,
                "feature_samples_observed": n_feat,
                "affected_features": drifted_features,
                "methods": {
                    "feature_max_psi": round(max_psi, 4),
                    "adwin_prob_shift": {"detected": adwin_prob_flag, "ratio": adwin_prob_ratio},
                    "adwin_rate_shift": {"detected": adwin_rate_flag, "ratio": adwin_rate_ratio},
                    "protocol_js_divergence": round(proto_js, 4),
                    "page_hinkley_conf_stat": round(float(ph_conf_score), 4),
                },
                "window_summary": {
                    "mean_attack_prob": round(float(np.mean(self._recent_probs)), 4) if n_prob else None,
                    "mean_confidence": round(float(np.mean(self._recent_confs)), 4) if self._recent_confs else None,
                    "mean_packets_per_sec": round(float(np.mean(self._recent_pkts_s)), 2) if self._recent_pkts_s else None,
                    "protocol_counts": dict(self._recent_protos),
                },
                "recommended_action": action,
                "note": "Concept drift signals distribution shift only — it is NOT proof of an attack.",
            }
            self._last_report = report

            if persist and (n_prob >= 10 or len(self._recent_pkts_s) >= 24):
                self.store.execute(
                    """
                    INSERT INTO drift_events (
                        drift_id, timestamp, epoch_ts, severity, drift_score,
                        detection_method, model_version, affected_features_json,
                        window_summary_json, recommended_action
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        report["drift_id"],
                        report["timestamp"],
                        now,
                        severity,
                        report["drift_score"],
                        report["detection_method"],
                        self.model_version,
                        json.dumps(drifted_features),
                        json.dumps(report["window_summary"]),
                        action,
                    ),
                )
            return report

    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._last_report)

    def history(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.store.query_all(
            "SELECT * FROM drift_events ORDER BY epoch_ts DESC LIMIT ?",
            (max(1, min(int(limit), 200)),),
        )
        for r in rows:
            r["affected_features"] = json.loads(r.pop("affected_features_json") or "[]")
            r["window_summary"] = json.loads(r.pop("window_summary_json") or "{}")
        return rows
