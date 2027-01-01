"""Live CIC-IDS2017 flow inference wrapper integrated with the shared ML registry contract.

Reuses Madhu's shared contract utilities in `backend/models/registry.py`
(`validate_feature_vector_schema`, `summarize_prediction_confidence`,
`compute_file_sha256`, `compute_schema_hash`) without duplicating or modifying
existing trained model artifacts (`binary_detector.joblib`, `stage_detector.joblib`).
"""
from __future__ import annotations

import logging
import threading
from typing import Any

import joblib
import numpy as np

from backend.app.config import TRAINED_MODELS_DIR
from backend.live.flow_tracker import CICIDS_ZERO_BULK_FEATURES
from backend.models.registry import (
    LIVE_CONTEXT,
    REGISTRY_SCHEMA_VERSION,
    compute_file_sha256,
    compute_schema_hash,
    summarize_prediction_confidence,
    validate_feature_vector_schema,
)

logger = logging.getLogger(__name__)


class LiveFlowDetector:
    """Thread-safe scorer + Out-of-Distribution detector following ML contract v2.0.0."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        det_dir = TRAINED_MODELS_DIR / "detection_cicids"
        self.binary_path = det_dir / "binary_detector.joblib"
        self.stage_path = det_dir / "stage_detector.joblib"

        self.binary_bundle = joblib.load(self.binary_path)
        self.stage_bundle = joblib.load(self.stage_path)
        self.feature_cols: list[str] = list(self.binary_bundle["feature_columns"])
        self.preprocessor = self.binary_bundle["preprocessor"]
        self.binary_model = self.binary_bundle["model"]
        self.stage_model = self.stage_bundle["model"]
        self.stage_names: list[str] = list(self.stage_bundle["class_names"])
        self.decision_threshold: float = float(self.binary_bundle.get("optimal_threshold", 0.5))
        self.binary_sha256: str = compute_file_sha256(self.binary_path) if self.binary_path.exists() else ""
        self.stage_sha256: str = compute_file_sha256(self.stage_path) if self.stage_path.exists() else ""
        self.schema_hash: str = compute_schema_hash(self.feature_cols)

        # Calibrate OOD reference statistics strictly from saved training background sample
        bg_path = det_dir / "shap_background.npy"
        if bg_path.exists():
            bg = np.load(bg_path).astype(np.float64)
            self._bg_std = np.std(bg, axis=0)
            self._bg_mean = np.mean(bg, axis=0)
            self._active_mask = self._bg_std > 1e-6
            z_bg = np.abs(
                (bg[:, self._active_mask] - self._bg_mean[self._active_mask])
                / self._bg_std[self._active_mask]
            )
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
        logger.info(
            "Loaded live CIC-IDS2017 detector schema_version=%s binary=%s stage=%s features=%d threshold=%.4f ood=%s",
            REGISTRY_SCHEMA_VERSION,
            self.binary_bundle["model_name"],
            self.stage_bundle["model_name"],
            len(self.feature_cols),
            self.decision_threshold,
            self._ood_ready,
        )

    def _build_compatibility_report(self) -> dict[str, Any]:
        missing_bulk = [c for c in CICIDS_ZERO_BULK_FEATURES if c in self.feature_cols]
        return {
            "schema_version": REGISTRY_SCHEMA_VERSION,
            "evaluation_context": LIVE_CONTEXT,
            "binary_model": self.binary_bundle["model_name"],
            "stage_model": self.stage_bundle["model_name"],
            "binary_model_sha256": self.binary_sha256[:16] if self.binary_sha256 else None,
            "stage_model_sha256": self.stage_sha256[:16] if self.stage_sha256 else None,
            "feature_schema_hash": self.schema_hash,
            "decision_threshold": round(self.decision_threshold, 4),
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
                "scores and false positives. Treat attack ratio as an unconfirmed live estimate."
            ),
        }

    def predict_batch(self, feature_dicts: list[dict[str, float]]) -> list[dict[str, Any]]:
        """Run contract-validated preprocessing, inference, OOD check, and confidence summary.

        Raises ValueError if any required CIC-IDS2017 feature is missing — never
        fabricates placeholder feature values.
        """
        if not feature_dicts:
            return []

        raw = np.zeros((len(feature_dicts), len(self.feature_cols)), dtype=np.float32)
        for row_i, fd in enumerate(feature_dicts):
            validate_feature_vector_schema(fd, self.feature_cols, allow_missing=False)
            for col_j, col_name in enumerate(self.feature_cols):
                val = fd[col_name]
                raw[row_i, col_j] = float(val) if val is not None and np.isfinite(val) else np.nan

        with self._lock:
            scaled = np.clip(self.preprocessor.transform(raw).astype(np.float32), -1e4, 1e4)
            bin_probs = self.binary_model.predict_proba(scaled)[:, 1]
            stg_probs = self.stage_model.predict_proba(scaled)

        if self._ood_ready:
            z = np.abs(
                (scaled[:, self._active_mask].astype(np.float64) - self._bg_mean[self._active_mask])
                / self._bg_std[self._active_mask]
            )
            ood_scores = np.mean(np.clip(z, 0.0, 20.0), axis=1)
        else:
            ood_scores = np.zeros(len(feature_dicts), dtype=np.float64)

        results: list[dict[str, Any]] = []
        for i in range(len(feature_dicts)):
            p_atk = float(bin_probs[i])
            is_atk = p_atk >= self.decision_threshold
            s_idx = int(np.argmax(stg_probs[i]))
            stage_name = self.stage_names[s_idx]
            stage_conf = float(stg_probs[i, s_idx])
            stage_prob_map = {
                self.stage_names[j]: round(float(stg_probs[i, j]), 4)
                for j in range(len(self.stage_names))
            }
            ood_val = float(ood_scores[i])
            is_ood = bool(ood_val > self._ood_p99)
            conf_summary = summarize_prediction_confidence(
                attack_probability=p_atk,
                threshold=self.decision_threshold,
                is_ood=is_ood,
                stage_probabilities=stage_prob_map,
                evaluation_context=LIVE_CONTEXT,
            )
            results.append(
                {
                    "classification": "ATTACK" if is_atk else "NORMAL",
                    "attack_probability": round(p_atk, 4),
                    "confidence": conf_summary["confidence_score"],
                    "decision_threshold": round(self.decision_threshold, 4),
                    "predicted_stage": stage_name if is_atk else "Benign",
                    "stage_confidence": round(stage_conf, 4),
                    "ood_score": round(ood_val, 3),
                    "ood_flag": is_ood,
                    "confidence_summary": conf_summary,
                    "evaluation_context": LIVE_CONTEXT,
                    "schema_version": REGISTRY_SCHEMA_VERSION,
                }
            )
        return results
