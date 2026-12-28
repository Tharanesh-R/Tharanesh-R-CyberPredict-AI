"""Live CIC-IDS2017 flow inference wrapper with strict schema & OOD validation.

Uses the EXISTING trained models (binary_detector.joblib & stage_detector.joblib)
and exact saved training preprocessor without modifying or refitting them.
"""
from __future__ import annotations

import logging
from typing import Any

import joblib
import numpy as np

from backend.app.config import TRAINED_MODELS_DIR
from backend.live.flow_tracker import CICIDS_ZERO_BULK_FEATURES

logger = logging.getLogger(__name__)


class LiveFlowDetector:
    """Thread-safe scorer + Out-of-Distribution detector for live network flows."""

    def __init__(self) -> None:
        det_dir = TRAINED_MODELS_DIR / "detection_cicids"
        self.binary_bundle = joblib.load(det_dir / "binary_detector.joblib")
        self.stage_bundle = joblib.load(det_dir / "stage_detector.joblib")
        self.feature_cols: list[str] = list(self.binary_bundle["feature_columns"])
        self.preprocessor = self.binary_bundle["preprocessor"]
        self.binary_model = self.binary_bundle["model"]
        self.stage_model = self.stage_bundle["model"]
        self.stage_names: list[str] = list(self.stage_bundle["class_names"])

        # Calibrate OOD reference statistics strictly from saved training background sample
        bg_path = det_dir / "shap_background.npy"
        if bg_path.exists():
            bg = np.load(bg_path).astype(np.float64)
            # Only evaluate non-constant features (exclude always-zero bulk columns)
            self._bg_std = np.std(bg, axis=0)
            self._bg_mean = np.mean(bg, axis=0)
            self._active_mask = self._bg_std > 1e-6
            # Compute baseline mean |z| distribution on training background
            z_bg = np.abs((bg[:, self._active_mask] - self._bg_mean[self._active_mask]) / self._bg_std[self._active_mask])
            bg_scores = np.mean(np.clip(z_bg, 0.0, 20.0), axis=1)
            self._ood_p95 = float(np.percentile(bg_scores, 95))
            self._ood_p99 = float(np.percentile(bg_scores, 99))
            self._ood_ready = True
        else:
            self._ood_ready = False
            self._ood_p95 = 3.0
            self._ood_p99 = 5.0
            self._active_mask = np.ones(len(self.feature_cols), dtype=bool)
            self._bg_mean = np.zeros(len(self.feature_cols), dtype=np.float64)
            self._bg_std = np.ones(len(self.feature_cols), dtype=np.float64)

        self.compatibility_report = self._build_compatibility_report()

    def _build_compatibility_report(self) -> dict[str, Any]:
        missing_bulk = [c for c in CICIDS_ZERO_BULK_FEATURES if c in self.feature_cols]
        return {
            "binary_model": self.binary_bundle["model_name"],
            "stage_model": self.stage_bundle["model_name"],
            "expected_features": len(self.feature_cols),
            "computed_live_features": len(self.feature_cols) - len(missing_bulk),
            "zero_constant_cic_features": missing_bulk,
            "classifiable_rule": "Bidirectional TCP/UDP flows with >= 2 packets only; ICMP and 1-pkt flows are marked UNCLASSIFIED (never Normal).",
            "ood_enabled": self._ood_ready,
            "ood_p95_threshold": round(self._ood_p95, 3),
            "ood_p99_threshold": round(self._ood_p99, 3),
            "warning": (
                "Models were trained on CIC-IDS2017 (2017 lab traffic). Modern encrypted TLS 1.3, "
                "QUIC/UDP-443, and mobile hotspot Wi-Fi traffic may trigger out-of-distribution "
                "scores and false positives. Treat attack ratio as an unconfirmed model estimate."
            ),
        }

    def predict_batch(self, feature_dicts: list[dict[str, float]]) -> list[dict[str, Any]]:
        """Run exact schema-validated preprocessing, inference, and OOD check on a batch.

        Raises ValueError if any required CIC-IDS2017 feature is missing — never
        fabricates placeholder feature values.
        """
        if not feature_dicts:
            return []
        raw = np.zeros((len(feature_dicts), len(self.feature_cols)), dtype=np.float32)
        for row_i, fd in enumerate(feature_dicts):
            missing = [col for col in self.feature_cols if col not in fd]
            if missing:
                raise ValueError(
                    f"Missing {len(missing)} required CIC-IDS2017 model feature(s): {missing[:8]}"
                )
            for col_j, col_name in enumerate(self.feature_cols):
                val = fd[col_name]
                raw[row_i, col_j] = float(val) if val is not None and np.isfinite(val) else np.nan

        scaled = np.clip(self.preprocessor.transform(raw).astype(np.float32), -1e4, 1e4)
        bin_probs = self.binary_model.predict_proba(scaled)[:, 1]
        stg_probs = self.stage_model.predict_proba(scaled)

        # Compute OOD mean-|z| score relative to CIC-IDS2017 training background
        if self._ood_ready:
            z = np.abs(
                (scaled[:, self._active_mask].astype(np.float64) - self._bg_mean[self._active_mask])
                / self._bg_std[self._active_mask]
            )
            # Clip individual outlier features slightly so a single port/size doesn't hide distribution check
            ood_scores = np.mean(np.clip(z, 0.0, 20.0), axis=1)
        else:
            ood_scores = np.zeros(len(feature_dicts), dtype=np.float64)

        results: list[dict[str, Any]] = []
        for i in range(len(feature_dicts)):
            p_atk = float(bin_probs[i])
            is_atk = p_atk >= 0.5
            s_idx = int(np.argmax(stg_probs[i]))
            stage_name = self.stage_names[s_idx]
            stage_conf = float(stg_probs[i, s_idx])
            ood_val = float(ood_scores[i])
            is_ood = bool(ood_val > self._ood_p99)
            results.append(
                {
                    "classification": "ATTACK" if is_atk else "NORMAL",
                    "attack_probability": round(p_atk, 4),
                    "confidence": round(p_atk if is_atk else (1.0 - p_atk), 4),
                    "predicted_stage": stage_name if is_atk else "Benign",
                    "stage_confidence": round(stage_conf, 4),
                    "ood_score": round(ood_val, 3),
                    "ood_flag": is_ood,
                }
            )
        return results
