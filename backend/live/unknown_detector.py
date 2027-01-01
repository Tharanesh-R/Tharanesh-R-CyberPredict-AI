"""Dedicated Unknown Attack & Out-of-Distribution Detection subsystem (Layer 3).

Combines:
  1. Scikit-learn IsolationForest fitted ONLY on real CIC-IDS2017 benign flows.
  2. Feature-space diagonal z-score distance relative to benign training stats.

Strict semantic separation:
  NORMAL | KNOWN_ATTACK | UNKNOWN_SUSPICIOUS | UNCLASSIFIED | INSUFFICIENT_DATA

An anomaly score is NEVER treated as a confirmed attack label.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from backend.app.config import EXPERIMENTS_DIR, PROCESSED_CICIDS_DIR, RANDOM_SEED, TRAINED_MODELS_DIR
from backend.models.registry import (
    EXPERIMENTAL_CONTEXT,
    LIVE_CONTEXT,
    REGISTRY_SCHEMA_VERSION,
    build_model_metadata,
    compute_file_sha256,
    compute_schema_hash,
    save_model_metadata,
    validate_feature_vector_schema,
)

logger = logging.getLogger(__name__)

ANOMALY_MODEL_DIR = TRAINED_MODELS_DIR / "anomaly"
ANOMALY_ARTIFACT_PATH = ANOMALY_MODEL_DIR / "isolation_forest_cicids.joblib"
ANOMALY_EVAL_PATH = EXPERIMENTS_DIR / "unknown_anomaly_eval.json"


def classify_event_state(
    *,
    is_classifiable: bool,
    packet_count: int,
    supervised_label: str | None,
    rule_suspicious: bool,
    is_unknown_anomaly: bool,
) -> str:
    """Resolve mutually exclusive 5-state classification taxonomy."""
    if not is_classifiable:
        return "INSUFFICIENT_DATA" if packet_count < 2 else "UNCLASSIFIED"
    if supervised_label == "ATTACK":
        return "KNOWN_ATTACK"
    if is_unknown_anomaly or rule_suspicious:
        return "UNKNOWN_SUSPICIOUS"
    if supervised_label == "NORMAL":
        return "NORMAL"
    return "UNCLASSIFIED"


def compute_unknown_cluster_key(
    protocol: str,
    dst_port: int,
    top_features: list[dict[str, Any]],
) -> str:
    """Deterministic lightweight signature for grouping recurring unknown patterns."""
    port_bucket = "well_known" if dst_port < 1024 else ("registered" if dst_port < 49152 else "ephemeral")
    top_names = ",".join(sorted(str(f["feature"]) for f in top_features[:3]))
    raw = f"{protocol}|{port_bucket}|{top_names}"
    return "UNK-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8].upper()


def train_and_evaluate_unknown_detector(
    *,
    sample_csv: Path | None = None,
    artifact_path: Path = ANOMALY_ARTIFACT_PATH,
    eval_path: Path = ANOMALY_EVAL_PATH,
    max_benign_train: int = 5000,
    max_eval_per_class: int = 2000,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Train IsolationForest + z-distance detector strictly on CIC-IDS2017 benign flows
    and evaluate honestly on held-out benign vs held-out attack flows (chronological).
    """
    t0 = time.perf_counter()
    det_bundle_path = TRAINED_MODELS_DIR / "detection_cicids" / "binary_detector.joblib"
    if not det_bundle_path.exists():
        raise FileNotFoundError(f"Missing CIC-IDS2017 preprocessor bundle: {det_bundle_path}")

    det_bundle = joblib.load(det_bundle_path)
    feature_cols: list[str] = list(det_bundle["feature_columns"])
    preprocessor = det_bundle["preprocessor"]

    csv_path = sample_csv or (PROCESSED_CICIDS_DIR / "cicids2017_flows_sample.csv")
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing processed flow sample: {csv_path}")

    usecols = list(dict.fromkeys(feature_cols + ["binary_label", "stage", "session_id"]))
    df = pd.read_csv(csv_path, usecols=usecols, low_memory=False)
    benign_df = df[df["binary_label"] == 0]
    attack_df = df[df["binary_label"] == 1]

    # Chronological split: earlier sessions train benign baseline, later rows validate/evaluate
    n_ben = len(benign_df)
    split_train = int(n_ben * 0.60)
    split_val = int(n_ben * 0.80)
    ben_train_pool = benign_df.iloc[:split_train]
    ben_val_pool = benign_df.iloc[split_train:split_val]
    ben_test_pool = benign_df.iloc[split_val:]

    if len(ben_train_pool) > max_benign_train:
        ben_train = ben_train_pool.sample(n=max_benign_train, random_state=random_state)
    else:
        ben_train = ben_train_pool
    ben_val = ben_val_pool.sample(n=min(len(ben_val_pool), max_eval_per_class), random_state=random_state)
    ben_test = ben_test_pool.sample(n=min(len(ben_test_pool), max_eval_per_class), random_state=random_state)
    atk_test = attack_df.sample(n=min(len(attack_df), max_eval_per_class), random_state=random_state)

    def _transform(sub: pd.DataFrame) -> np.ndarray:
        raw = sub[feature_cols].to_numpy(dtype=np.float32)
        raw = np.where(np.isfinite(raw), raw, np.nan)
        return np.clip(preprocessor.transform(raw).astype(np.float32), -1e4, 1e4)

    X_train = _transform(ben_train)
    X_val = _transform(ben_val)
    X_test_b = _transform(ben_test)
    X_test_a = _transform(atk_test)

    # Fit benign-only IsolationForest (CPU/low-RAM friendly)
    iso = IsolationForest(
        n_estimators=120,
        max_samples=min(256, len(X_train)),
        contamination="auto",
        random_state=random_state,
        n_jobs=1,
    )
    iso.fit(X_train)

    # Fit robust benign mean/std for diagonal distance & feature explanations
    mean = np.mean(X_train.astype(np.float64), axis=0)
    std = np.std(X_train.astype(np.float64), axis=0)
    active_mask = std > 1e-6

    def _raw_scores(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Higher = more anomalous
        if_raw = -iso.decision_function(X)
        z = np.abs((X[:, active_mask].astype(np.float64) - mean[active_mask]) / std[active_mask])
        z_mean = np.mean(np.clip(z, 0.0, 20.0), axis=1)
        return if_raw, z_mean, z

    if_tr, z_tr, _ = _raw_scores(X_train)
    if_scale = float(np.std(if_tr)) + 1e-6
    z_scale = float(np.std(z_tr)) + 1e-6
    if_med = float(np.median(if_tr))
    z_med = float(np.median(z_tr))

    def _combined(if_r: np.ndarray, z_r: np.ndarray) -> np.ndarray:
        return 0.6 * ((if_r - if_med) / if_scale) + 0.4 * ((z_r - z_med) / z_scale)

    # Set anomaly threshold on benign validation split at 98th percentile (~2% nominal FPR target)
    if_v, z_v, _ = _raw_scores(X_val)
    val_scores = _combined(if_v, z_v)
    threshold = float(np.percentile(val_scores, 98.0))
    val_fpr = float(np.mean(val_scores > threshold))

    # Honest evaluation on held-out benign vs attack flows (unsupervised — never saw attacks!)
    if_tb, z_tb, _ = _raw_scores(X_test_b)
    if_ta, z_ta, _ = _raw_scores(X_test_a)
    sc_test = np.concatenate([_combined(if_tb, z_tb), _combined(if_ta, z_ta)])
    y_test = np.concatenate([np.zeros(len(X_test_b), dtype=int), np.ones(len(X_test_a), dtype=int)])
    y_pred = (sc_test > threshold).astype(int)

    tn = int(np.sum((y_test == 0) & (y_pred == 0)))
    fp = int(np.sum((y_test == 0) & (y_pred == 1)))
    fn = int(np.sum((y_test == 1) & (y_pred == 0)))
    tp = int(np.sum((y_test == 1) & (y_pred == 1)))
    fpr = float(fp / max(fp + tn, 1))
    fnr = float(fn / max(fn + tp, 1))

    # Per-stage recall to see which attack families stand out cleanly
    stage_recall: dict[str, float] = {}
    ta_scores = _combined(if_ta, z_ta)
    atk_stages = atk_test["stage"].astype(str).to_numpy()
    for st in sorted(set(atk_stages)):
        mask = atk_stages == st
        if np.sum(mask) > 0:
            stage_recall[st] = round(float(np.mean(ta_scores[mask] > threshold)), 4)

    metrics = {
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, sc_test)), 4),
        "pr_auc": round(float(average_precision_score(y_test, sc_test)), 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "specificity": round(1.0 - fpr, 4),
        "val_benign_fpr": round(val_fpr, 4),
        "threshold": round(threshold, 4),
        "n_train_benign": int(len(X_train)),
        "n_val_benign": int(len(X_val)),
        "n_test_benign": int(len(X_test_b)),
        "n_test_attack": int(len(X_test_a)),
        "stage_anomaly_recall": stage_recall,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "evaluation_context": EXPERIMENTAL_CONTEXT,
    }

    # Save versioned artifact + sidecar metadata
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_version": "iforest-zdist-v1.0.0",
        "model_name": "IsolationForest+ZDistance",
        "feature_columns": feature_cols,
        "feature_schema_hash": compute_schema_hash(feature_cols),
        "iso_forest": iso,
        "bg_mean": mean,
        "bg_std": std,
        "active_mask": active_mask,
        "if_med": if_med,
        "if_scale": if_scale,
        "z_med": z_med,
        "z_scale": z_scale,
        "threshold": threshold,
        "val_benign_fpr": val_fpr,
        "metrics": metrics,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(bundle, artifact_path)
    meta = build_model_metadata(
        model_id="cicids_unknown_isolation_forest",
        task="unknown_anomaly_detection",
        dataset="CIC-IDS2017",
        model_name="IsolationForest+ZDistance",
        artifact_path=artifact_path,
        feature_columns=feature_cols,
        protocol="benign_only_chronological_split",
        version="1.0.0",
        is_temporal_suitable=False,
        is_forecasting=False,
        random_seed=random_state,
        optimal_threshold=min(max(threshold, 0.0), 1.0),
        calibration_method="benign_p98_quantile",
        metrics_summary=metrics,
        notes=[
            "Trained strictly on benign CIC-IDS2017 flows (zero attack labels seen during fit).",
            "Anomaly flags represent UNKNOWN_SUSPICIOUS — never confirmed attacks.",
        ],
    )
    save_model_metadata(artifact_path, meta)
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Trained unknown anomaly detector: %s", metrics)
    return metrics


class UnknownAttackDetector:
    """Thread-safe Layer 3 IsolationForest + feature-distance unknown anomaly detector."""

    def __init__(self, artifact_path: Path = ANOMALY_ARTIFACT_PATH) -> None:
        self._lock = threading.RLock()
        self.artifact_path = artifact_path
        self.preprocessor: Any = None
        self.bundle: dict[str, Any] | None = None
        self.model_sha256: str | None = None
        self._load()

    def _load(self) -> None:
        det_bundle_path = TRAINED_MODELS_DIR / "detection_cicids" / "binary_detector.joblib"
        if not self.artifact_path.exists() or not det_bundle_path.exists():
            self.bundle = None
            return
        with self._lock:
            self.preprocessor = joblib.load(det_bundle_path)["preprocessor"]
            self.bundle = joblib.load(self.artifact_path)
            self.model_sha256 = compute_file_sha256(self.artifact_path)

    def reload(self) -> bool:
        self._load()
        return self.is_ready

    @property
    def is_ready(self) -> bool:
        return self.bundle is not None

    def status(self) -> dict[str, Any]:
        if self.bundle is None:
            return {
                "model": "IsolationForest+ZDistance",
                "implemented": False,
                "trained": False,
                "active": False,
                "status": "NOT_TRAINED",
                "description": (
                    "IsolationForest anomaly detector artifact not found. Run "
                    "`python -m backend.live.unknown_detector` to train on CIC-IDS2017 benign flows."
                ),
            }
        return {
            "model": self.bundle["model_name"],
            "model_version": self.bundle["model_version"],
            "schema_version": REGISTRY_SCHEMA_VERSION,
            "feature_schema_hash": self.bundle["feature_schema_hash"],
            "sha256": self.model_sha256[:16] if self.model_sha256 else None,
            "implemented": True,
            "trained": True,
            "active": True,
            "status": "ACTIVE",
            "threshold": round(float(self.bundle["threshold"]), 4),
            "val_benign_fpr": round(float(self.bundle.get("val_benign_fpr", 0.0)), 4),
            "evaluation_context": EXPERIMENTAL_CONTEXT,
            "metrics": self.bundle.get("metrics", {}),
            "description": (
                "Benign-only IsolationForest + diagonal z-score distance detector. Flags statistical "
                "outliers as UNKNOWN_SUSPICIOUS (never confirmed attacks)."
            ),
        }

    def score_batch(
        self,
        feature_dicts: list[dict[str, float]],
        protocols: list[str] | None = None,
        dst_ports: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        if not feature_dicts:
            return []
        if self.bundle is None or self.preprocessor is None:
            return [
                {
                    "status": "NOT_TRAINED",
                    "anomaly_score": None,
                    "is_anomaly": False,
                    "model_version": None,
                    "top_features": [],
                    "cluster_id": None,
                }
                for _ in feature_dicts
            ]

        b = self.bundle
        cols: list[str] = b["feature_columns"]
        raw = np.zeros((len(feature_dicts), len(cols)), dtype=np.float32)
        for i, fd in enumerate(feature_dicts):
            validate_feature_vector_schema(fd, cols, allow_missing=False)
            for j, c in enumerate(cols):
                v = fd[c]
                raw[i, j] = float(v) if v is not None and np.isfinite(v) else np.nan

        with self._lock:
            scaled = np.clip(self.preprocessor.transform(raw).astype(np.float32), -1e4, 1e4)
            if_raw = -b["iso_forest"].decision_function(scaled)

        mask = b["active_mask"]
        active_cols = [c for c, m in zip(cols, mask) if m]
        z = np.abs((scaled[:, mask].astype(np.float64) - b["bg_mean"][mask]) / b["bg_std"][mask])
        z_mean = np.mean(np.clip(z, 0.0, 20.0), axis=1)
        combined = 0.6 * ((if_raw - b["if_med"]) / b["if_scale"]) + 0.4 * ((z_mean - b["z_med"]) / b["z_scale"])
        thr = float(b["threshold"])

        out: list[dict[str, Any]] = []
        for i in range(len(feature_dicts)):
            score = float(combined[i])
            is_anom = bool(score > thr)
            # Top 4 z-score contributors for honest explainability
            row_z = z[i]
            top_idx = np.argsort(row_z)[::-1][:4]
            top_feats = [
                {"feature": active_cols[int(idx)], "z_score": round(float(row_z[int(idx)]), 2)}
                for idx in top_idx
                if row_z[int(idx)] > 0.5
            ]
            proto = protocols[i] if protocols and i < len(protocols) else "UNKNOWN"
            dport = dst_ports[i] if dst_ports and i < len(dst_ports) else 0
            cluster_id = compute_unknown_cluster_key(proto, dport, top_feats) if is_anom else None
            # Normalized [0, 1] confidence relative to decision margin
            conf = float(1.0 / (1.0 + np.exp(-abs(score - thr))))
            out.append(
                {
                    "status": "ACTIVE",
                    "model_version": b["model_version"],
                    "evaluation_context": LIVE_CONTEXT,
                    "anomaly_score": round(score, 4),
                    "threshold": round(thr, 4),
                    "iforest_raw": round(float(if_raw[i]), 4),
                    "z_distance_mean": round(float(z_mean[i]), 4),
                    "is_anomaly": is_anom,
                    "confidence": round(conf, 4),
                    "top_features": top_feats,
                    "cluster_id": cluster_id,
                    "verification_status": "UNVERIFIED",
                }
            )
        return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    res = train_and_evaluate_unknown_detector()
    print(json.dumps(res, indent=2))
