"""Autonomous Candidate Training, Validation, Gated Promotion & Rollback Pipeline.

Runs candidate training safely in a background thread/worker independent of live
detection, combines ONLY compatible verified samples (`VERIFIED_ATTACK` /
`VERIFIED_BENIGN`), validates all mandatory acceptance gates against an untouched
holdout set AND the incumbent model, and promotes atomically only if every gate passes.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from backend.app.config import TRAINED_MODELS_DIR
from backend.learning.dataset_adapters import DatasetAdapter
from backend.learning.registry_store import ModelLifecycleRegistry
from backend.models.registry import compute_file_sha256
from backend.storage.database import CyberPredictStore, get_store

logger = logging.getLogger(__name__)
CANDIDATES_DIR = TRAINED_MODELS_DIR / "candidates"


@dataclass
class AcceptancePolicy:
    min_precision: float = 0.90
    min_recall: float = 0.90
    min_f1: float = 0.92
    min_balanced_accuracy: float = 0.90
    min_mcc: float = 0.80
    max_fpr: float = 0.05
    max_fnr: float = 0.10
    max_brier: float = 0.08
    max_ece: float = 0.08
    max_latency_ms_per_sample: float = 5.0
    max_f1_regression: float = 0.005

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(probs[mask]) - np.mean(y_true[mask])))
    return float(ece)


def evaluate_binary_classifier(
    model: Any,
    preprocessor: Any,
    X_ho: Any,
    y_ho: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if isinstance(X_ho, np.ndarray):
        X_s = np.clip(preprocessor.transform(X_ho).astype(np.float32), -1e4, 1e4)
    else:
        X_s = preprocessor.transform(X_ho)
    probs = np.clip(model.predict_proba(X_s)[:, 1].astype(np.float64), 0.0, 1.0)
    lat_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(y_ho), 1)
    preds = (probs >= threshold).astype(int)

    tn = int(np.sum((y_ho == 0) & (preds == 0)))
    fp = int(np.sum((y_ho == 0) & (preds == 1)))
    fn = int(np.sum((y_ho == 1) & (preds == 0)))
    tp = int(np.sum((y_ho == 1) & (preds == 1)))
    fpr = float(fp / max(fp + tn, 1))
    fnr = float(fn / max(fn + tp, 1))

    has_both = len(set(y_ho.tolist())) == 2
    return {
        "precision": round(float(precision_score(y_ho, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_ho, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_ho, preds, zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_ho, preds)), 4),
        "mcc": round(float(matthews_corrcoef(y_ho, preds)), 4) if has_both else 0.0,
        "specificity": round(1.0 - fpr, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "roc_auc": round(float(roc_auc_score(y_ho, probs)), 4) if has_both else None,
        "pr_auc": round(float(average_precision_score(y_ho, probs)), 4) if has_both else None,
        "brier": round(float(brier_score_loss(y_ho, probs)), 4),
        "ece": round(compute_ece(y_ho, probs), 4),
        "latency_ms_per_sample": round(lat_ms, 4),
        "holdout_size": int(len(y_ho)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def check_acceptance_gates(
    cand_metrics: dict[str, Any],
    incumbent_metrics: dict[str, Any] | None,
    policy: AcceptancePolicy,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if cand_metrics["precision"] < policy.min_precision:
        reasons.append(f"precision {cand_metrics['precision']} < {policy.min_precision}")
    if cand_metrics["recall"] < policy.min_recall:
        reasons.append(f"recall {cand_metrics['recall']} < {policy.min_recall}")
    if cand_metrics["f1"] < policy.min_f1:
        reasons.append(f"f1 {cand_metrics['f1']} < {policy.min_f1}")
    if cand_metrics["balanced_accuracy"] < policy.min_balanced_accuracy:
        reasons.append(f"balanced_accuracy {cand_metrics['balanced_accuracy']} < {policy.min_balanced_accuracy}")
    if cand_metrics["mcc"] < policy.min_mcc:
        reasons.append(f"mcc {cand_metrics['mcc']} < {policy.min_mcc}")
    if cand_metrics["fpr"] > policy.max_fpr:
        reasons.append(f"fpr {cand_metrics['fpr']} > {policy.max_fpr}")
    if cand_metrics["fnr"] > policy.max_fnr:
        reasons.append(f"fnr {cand_metrics['fnr']} > {policy.max_fnr}")
    if cand_metrics["brier"] > policy.max_brier:
        reasons.append(f"brier {cand_metrics['brier']} > {policy.max_brier}")
    if cand_metrics["ece"] > policy.max_ece:
        reasons.append(f"ece {cand_metrics['ece']} > {policy.max_ece}")
    if cand_metrics["latency_ms_per_sample"] > policy.max_latency_ms_per_sample:
        reasons.append(f"latency {cand_metrics['latency_ms_per_sample']}ms > {policy.max_latency_ms_per_sample}ms")
    if incumbent_metrics is not None:
        if cand_metrics["f1"] + policy.max_f1_regression < incumbent_metrics["f1"]:
            reasons.append(
                f"f1 regression vs incumbent: {cand_metrics['f1']} < {incumbent_metrics['f1']}"
            )
    return len(reasons) == 0, reasons


class AutonomousLearningPipeline:
    """Thread-safe background candidate training, evaluation, and gated deployment engine."""

    def __init__(
        self,
        store: CyberPredictStore | None = None,
        registry: ModelLifecycleRegistry | None = None,
        policy: AcceptancePolicy | None = None,
    ) -> None:
        self.store = store or get_store()
        self.registry = registry or ModelLifecycleRegistry(store=self.store)
        self.policy = policy or AcceptancePolicy()
        self._lock = threading.RLock()
        self._active_thread: threading.Thread | None = None

    def _load_verified_samples(self, schema_hash: str, cols: list[str]) -> tuple[np.ndarray, np.ndarray, int]:
        """Pull ONLY explicitly verified samples with matching schema hash (never UNLABELLED!)."""
        rows = self.store.query_all(
            """
            SELECT verification_status, features_json FROM collected_samples
            WHERE feature_schema_hash = ?
              AND verification_status IN ('VERIFIED_ATTACK', 'VERIFIED_BENIGN')
              AND data_quality_status = 'VALID'
            """,
            (schema_hash,),
        )
        if not rows:
            return np.empty((0, len(cols)), dtype=np.float32), np.empty((0,), dtype=np.int64), 0
        xs: list[list[float]] = []
        ys: list[int] = []
        for r in rows:
            fd = json.loads(r["features_json"])
            if not all(c in fd for c in cols):
                continue
            xs.append([float(fd[c]) for c in cols])
            ys.append(1 if r["verification_status"] == "VERIFIED_ATTACK" else 0)
        if not xs:
            return np.empty((0, len(cols)), dtype=np.float32), np.empty((0,), dtype=np.int64), 0
        return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64), len(xs)

    def run_candidate_job(
        self,
        *,
        dataset_id: str = "cicids2017",
        auto_promote: bool = True,
        max_rows: int = 8000,
        policy: AcceptancePolicy | None = None,
        actor: str = "autonomous_pipeline",
        job_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute one full candidate training + validation + gated promotion cycle."""
        eff_policy = policy or self.policy
        jid = job_id or f"JOB-{uuid.uuid4().hex[:8].upper()}"
        started_iso = datetime.now(timezone.utc).isoformat()
        self.store.execute(
            """
            INSERT OR REPLACE INTO training_jobs (
                job_id, status, target, dataset_origin, started_at, progress_pct, message
            ) VALUES (?, 'RUNNING', 'binary_detector', ?, ?, 10.0, 'Loading dataset & incumbent')
            """,
            (jid, dataset_id, started_iso),
        )
        try:
            adapter = DatasetAdapter(dataset_id)
            X_tr, y_tr, X_ho, y_ho, cols, schema_hash = adapter.load_xy_split(max_rows=max_rows)
            inc_bundle = joblib.load(adapter.bundle_path)
            preprocessor = inc_bundle["preprocessor"]
            inc_model = inc_bundle["model"]

            # Append ONLY verified samples with matching schema hash (anti-poisoning guarantee!)
            n_verified = 0
            if dataset_id == "cicids2017":
                Xv, yv, n_verified = self._load_verified_samples(schema_hash, cols)
                if n_verified > 0:
                    X_tr = np.vstack([X_tr, Xv])
                    y_tr = np.concatenate([y_tr, yv])

            self.store.execute(
                "UPDATE training_jobs SET progress_pct = 40.0, message = 'Evaluating incumbent & training candidate' WHERE job_id = ?",
                (jid,),
            )

            inc_metrics = evaluate_binary_classifier(inc_model, preprocessor, X_ho, y_ho)

            X_tr_s = (
                np.clip(preprocessor.transform(X_tr).astype(np.float32), -1e4, 1e4)
                if isinstance(X_tr, np.ndarray)
                else preprocessor.transform(X_tr)
            )
            cand_model = HistGradientBoostingClassifier(
                max_iter=150,
                learning_rate=0.08,
                max_depth=8,
                class_weight="balanced",
                random_state=42,
            )
            cand_model.fit(X_tr_s, y_tr)

            self.store.execute(
                "UPDATE training_jobs SET progress_pct = 75.0, message = 'Running validation & acceptance gates' WHERE job_id = ?",
                (jid,),
            )

            cand_metrics = evaluate_binary_classifier(cand_model, preprocessor, X_ho, y_ho)
            passed, failures = check_acceptance_gates(cand_metrics, inc_metrics, eff_policy)

            CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
            cand_id = f"{dataset_id}_cand_{uuid.uuid4().hex[:8]}"
            artifact_path = CANDIDATES_DIR / f"{cand_id}.joblib"
            joblib.dump(
                {
                    "model_name": "HistGradientBoosting (candidate)",
                    "model": cand_model,
                    "preprocessor": preprocessor,
                    "feature_columns": cols,
                    "optimal_threshold": 0.5,
                    "dataset_origin": dataset_id,
                    "verified_samples_added": n_verified,
                },
                artifact_path,
            )
            sha = compute_file_sha256(artifact_path)
            status = "APPROVED" if passed else "REJECTED"
            parent_id = f"{dataset_id}_binary_detector"
            self.registry.register_model(
                {
                    "model_id": cand_id,
                    "version": datetime.now(timezone.utc).strftime("v%Y%m%d.%H%M%S"),
                    "model_family": "HistGradientBoosting",
                    "dataset_origin": dataset_id,
                    "feature_schema_hash": schema_hash,
                    "config": {"max_iter": 150, "max_depth": 8, "class_weight": "balanced"},
                    "metrics": cand_metrics,
                    "calibration": {"brier": cand_metrics["brier"], "ece": cand_metrics["ece"]},
                    "split_info": {"train_rows": int(len(y_tr)), "holdout_rows": int(len(y_ho)), "verified_samples_added": n_verified},
                    "sha256": sha,
                    "status": status,
                    "parent_model_id": parent_id,
                    "provenance": {"job_id": jid, "actor": actor, "policy": eff_policy.to_dict(), "failures": failures},
                    "artifact_path": str(artifact_path),
                }
            )

            promoted = False
            if passed and auto_promote and dataset_id == "cicids2017":
                self.registry.promote(
                    cand_id,
                    slot="cicids2017_binary",
                    actor=actor,
                    reason="Candidate passed all mandatory acceptance gates",
                    metrics_delta={
                        "f1_delta": round(cand_metrics["f1"] - inc_metrics["f1"], 4),
                        "fpr_delta": round(cand_metrics["fpr"] - inc_metrics["fpr"], 4),
                    },
                )
                promoted = True

            fin_iso = datetime.now(timezone.utc).isoformat()
            msg = (
                f"Candidate {cand_id} {'PROMOTED' if promoted else status}"
                + (f": {'; '.join(failures)}" if failures else "")
            )
            payload = {
                "job_id": jid,
                "status": "COMPLETED",
                "candidate_model_id": cand_id,
                "candidate_status": status,
                "promoted": promoted,
                "verified_samples_added": n_verified,
                "incumbent_metrics": inc_metrics,
                "candidate_metrics": cand_metrics,
                "gate_failures": failures,
                "message": msg,
            }
            self.store.execute(
                """
                UPDATE training_jobs
                SET status = 'COMPLETED', finished_at = ?, progress_pct = 100.0,
                    candidate_model_id = ?, promoted = ?, message = ?, metrics_json = ?
                WHERE job_id = ?
                """,
                (fin_iso, cand_id, 1 if promoted else 0, msg, json.dumps(payload), jid),
            )
            self.store.record_audit(actor, "CANDIDATE_TRAINING", cand_id, status, {"promoted": promoted, "failures": failures})
            return payload
        except Exception as exc:
            fin_iso = datetime.now(timezone.utc).isoformat()
            self.store.execute(
                "UPDATE training_jobs SET status = 'FAILED', finished_at = ?, error = ?, message = ? WHERE job_id = ?",
                (fin_iso, str(exc), f"Training failed: {exc}", jid),
            )
            logger.exception("Autonomous training job %s failed", jid)
            return {"job_id": jid, "status": "FAILED", "error": str(exc)}

    def start_background_job(self, *, dataset_id: str = "cicids2017", auto_promote: bool = False, actor: str = "api") -> dict[str, Any]:
        with self._lock:
            if self._active_thread is not None and self._active_thread.is_alive():
                raise RuntimeError("A training job is already running; duplicate jobs are prevented.")
            jid = f"JOB-{uuid.uuid4().hex[:8].upper()}"
            self._active_thread = threading.Thread(
                target=self.run_candidate_job,
                kwargs={"dataset_id": dataset_id, "auto_promote": auto_promote, "actor": actor, "job_id": jid},
                name=f"train-{jid}",
                daemon=True,
            )
            self._active_thread.start()
            return {"job_id": jid, "status": "QUEUED", "dataset_id": dataset_id, "auto_promote": auto_promote}

    def list_jobs(self, limit: int = 30) -> list[dict[str, Any]]:
        rows = self.store.query_all(
            "SELECT * FROM training_jobs ORDER BY started_at DESC LIMIT ?",
            (max(1, min(int(limit), 100)),),
        )
        for r in rows:
            r["promoted"] = bool(r.get("promoted"))
            r["metrics"] = json.loads(r.pop("metrics_json") or "{}")
        return rows
