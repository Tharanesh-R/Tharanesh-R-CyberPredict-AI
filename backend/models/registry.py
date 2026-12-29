"""Model versioning, metadata registry, and confidence reporting utilities.

Provides a lightweight, offline-safe JSON metadata registry for trained
CyberPredict AI models without altering or overwriting existing `.joblib`
or `.pt` model artifacts.

Every prediction/metadata payload explicitly tags `evaluation_context` so
experimental offline benchmark results (CIC-IDS2017 / ToN-IoT) are never
confused with validated real-world SOC performance.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.app.config import (
    EXPERIMENTS_DIR,
    STAGE_ORDER,
    TRAINED_MODELS_DIR,
)

REGISTRY_SCHEMA_VERSION = "2.0.0"
EXPERIMENTAL_CONTEXT = "experimental_offline_benchmark"
LIVE_CONTEXT = "live_uncalibrated_lab_estimate"

# Canonical CIC-IDS2017 flow schema expectation (coordinated with backend/live/flow_tracker.py)
CICIDS_EXPECTED_FLOW_FEATURES = 78


def compute_file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a local model artifact."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_schema_hash(feature_names: list[str]) -> str:
    """Compute a deterministic short hash of an ordered feature schema."""
    payload = "|".join(feature_names).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def binary_entropy(prob: float) -> float:
    """Compute Shannon binary entropy in bits (0.0 = certain, 1.0 = maximally uncertain)."""
    p = min(max(float(prob), 1e-7), 1.0 - 1e-7)
    return float(-(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)))


def multiclass_entropy(probs: list[float]) -> float:
    """Compute normalized Shannon entropy in [0, 1] for a class probability vector."""
    if not probs:
        return 0.0
    n = len(probs)
    if n <= 1:
        return 0.0
    ent = 0.0
    for raw in probs:
        p = min(max(float(raw), 1e-12), 1.0)
        ent -= p * math.log2(p)
    return float(min(max(ent / math.log2(n), 0.0), 1.0))


def classify_confidence_band(
    confidence: float,
    margin: float,
    is_ood: bool = False,
) -> str:
    """Map prediction confidence & margin into an honest qualitative band."""
    if is_ood:
        return "LOW_OOD"
    if confidence >= 0.90 and margin >= 0.35:
        return "HIGH"
    if confidence >= 0.70 and margin >= 0.15:
        return "MODERATE"
    if confidence >= 0.55 and margin >= 0.05:
        return "LOW"
    return "UNCERTAIN"


def summarize_prediction_confidence(
    attack_probability: float,
    threshold: float = 0.5,
    is_ood: bool = False,
    calibration_method: str = "uncalibrated",
    temperature: float | None = None,
    stage_probabilities: dict[str, float] | None = None,
    evaluation_context: str = EXPERIMENTAL_CONTEXT,
) -> dict[str, Any]:
    """Build a structured confidence & uncertainty summary for FastAPI responses."""
    p = min(max(float(attack_probability), 0.0), 1.0)
    thr = min(max(float(threshold), 0.0), 1.0)
    is_attack = p >= thr
    confidence = p if is_attack else (1.0 - p)
    margin = abs(p - thr)
    ent = binary_entropy(p)
    band = classify_confidence_band(confidence=confidence, margin=margin, is_ood=is_ood)

    out: dict[str, Any] = {
        "attack_probability": round(p, 6),
        "decision_threshold": round(thr, 4),
        "predicted_class": "ATTACK" if is_attack else "BENIGN",
        "confidence_score": round(confidence, 4),
        "threshold_margin": round(margin, 4),
        "predictive_entropy_bits": round(ent, 4),
        "confidence_band": band,
        "is_ood": bool(is_ood),
        "calibration_method": calibration_method,
        "temperature": round(float(temperature), 4) if temperature is not None else None,
        "evaluation_context": evaluation_context,
    }
    if stage_probabilities:
        out["stage_entropy_normalized"] = round(
            multiclass_entropy(list(stage_probabilities.values())), 4
        )
    if is_ood:
        out["warning"] = (
            "Input flow appears out-of-distribution relative to CIC-IDS2017 training data; "
            "treat probability and confidence band as unreliable."
        )
    return out


def build_model_metadata(
    model_id: str,
    task: str,
    dataset: str,
    model_name: str,
    artifact_path: Path,
    feature_columns: list[str],
    protocol: str,
    version: str = REGISTRY_SCHEMA_VERSION,
    class_names: list[str] | None = None,
    is_temporal_suitable: bool = False,
    is_forecasting: bool = False,
    random_seed: int = 42,
    optimal_threshold: float = 0.5,
    calibration_method: str = "uncalibrated",
    temperature: float | list[float] | None = None,
    metrics_summary: dict[str, Any] | None = None,
    hyperparameters: dict[str, Any] | None = None,
    notes: list[str] | None = None,
    evaluation_context: str = EXPERIMENTAL_CONTEXT,
) -> dict[str, Any]:
    """Construct a standardized JSON metadata manifest for a trained model artifact."""
    sha = compute_file_sha256(artifact_path) if artifact_path.exists() else None
    size_bytes = int(artifact_path.stat().st_size) if artifact_path.exists() else None
    return {
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "model_id": model_id,
        "version": version,
        "task": task,
        "dataset": dataset,
        "model_name": model_name,
        "protocol": protocol,
        "is_temporal_suitable": bool(is_temporal_suitable),
        "is_forecasting": bool(is_forecasting),
        "evaluation_context": evaluation_context,
        "artifact_file": artifact_path.name,
        "artifact_size_bytes": size_bytes,
        "artifact_sha256": sha,
        "feature_count": len(feature_columns),
        "feature_schema_hash": compute_schema_hash(feature_columns),
        "feature_columns": list(feature_columns),
        "class_names": list(class_names) if class_names is not None else None,
        "decision_threshold": round(float(optimal_threshold), 4),
        "calibration_method": calibration_method,
        "temperature": temperature,
        "random_seed": int(random_seed),
        "hyperparameters": hyperparameters or {},
        "metrics_summary": metrics_summary or {},
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.system(),
        },
        "disclaimer": (
            "Experimental metrics were measured strictly on offline academic benchmark splits "
            "(CIC-IDS2017 / ToN-IoT) and do not guarantee real-world SOC detection or forecasting accuracy."
        ),
        "notes": notes or [],
    }


def metadata_sidecar_path(artifact_path: Path) -> Path:
    """Return conventional sidecar metadata path `<artifact>.metadata.json`."""
    return artifact_path.with_suffix(artifact_path.suffix + ".metadata.json")


def save_model_metadata(artifact_path: Path, metadata: dict[str, Any]) -> Path:
    """Write versioned metadata JSON alongside a trained model artifact."""
    sidecar = metadata_sidecar_path(artifact_path)
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return sidecar


def load_model_metadata(artifact_path: Path) -> dict[str, Any] | None:
    """Load sidecar metadata JSON if present."""
    sidecar = metadata_sidecar_path(artifact_path)
    if not sidecar.exists():
        return None
    return json.loads(sidecar.read_text(encoding="utf-8"))


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def inspect_existing_models(
    trained_models_dir: Path = TRAINED_MODELS_DIR,
    experiments_dir: Path = EXPERIMENTS_DIR,
) -> dict[str, Any]:
    """Inventory all local model artifacts WITHOUT requiring heavy ML imports or retraining.

    Reads sidecar metadata when available and enriches with recorded experiment JSON
    provenance so `/api/models/registry` works fast and reliably on low-RAM hosts.
    """
    det_exp = _read_json_safe(experiments_dir / "phase3_detection_baselines.json")
    fc_exp = _read_json_safe(experiments_dir / "phase3_forecast_baselines.json")
    temp_exp = _read_json_safe(experiments_dir / "phase4_temporal_models.json")

    artifacts: list[dict[str, Any]] = []

    known_specs: list[tuple[Path, dict[str, Any]]] = [
        (
            trained_models_dir / "detection_cicids" / "binary_detector.joblib",
            {
                "model_id": "cicids_binary_detector",
                "task": "binary_intrusion_detection",
                "dataset": "CIC-IDS2017",
                "protocol": "static_70_15_15_stratified",
                "is_temporal_suitable": True,
                "is_forecasting": False,
                "model_name": det_exp.get("cicids2017", {}).get("static_binary", {}).get("best_model"),
                "feature_count": det_exp.get("cicids2017", {}).get("feature_count", CICIDS_EXPECTED_FLOW_FEATURES),
            },
        ),
        (
            trained_models_dir / "detection_cicids" / "stage_detector.joblib",
            {
                "model_id": "cicids_stage_detector",
                "task": "multiclass_stage_detection",
                "dataset": "CIC-IDS2017",
                "protocol": "static_70_15_15_stratified",
                "is_temporal_suitable": True,
                "is_forecasting": False,
                "class_names": STAGE_ORDER,
                "model_name": det_exp.get("cicids2017", {}).get("static_multiclass_stage", {}).get("best_model"),
                "feature_count": det_exp.get("cicids2017", {}).get("feature_count", CICIDS_EXPECTED_FLOW_FEATURES),
            },
        ),
        (
            trained_models_dir / "detection_ton_iot" / "binary_detector.joblib",
            {
                "model_id": "ton_iot_binary_detector",
                "task": "binary_intrusion_detection",
                "dataset": "ToN-IoT",
                "protocol": "static_70_15_15_stratified_only",
                "is_temporal_suitable": False,
                "is_forecasting": False,
                "model_name": det_exp.get("ton_iot", {}).get("static_binary", {}).get("best_model"),
                "feature_count": det_exp.get("ton_iot", {}).get("encoded_feature_count"),
            },
        ),
        (
            trained_models_dir / "detection_ton_iot" / "type_detector.joblib",
            {
                "model_id": "ton_iot_type_detector",
                "task": "multiclass_attack_type_detection",
                "dataset": "ToN-IoT",
                "protocol": "static_70_15_15_stratified_only",
                "is_temporal_suitable": False,
                "is_forecasting": False,
                "class_names": det_exp.get("ton_iot", {}).get("static_multiclass_type", {}).get("class_names"),
                "model_name": det_exp.get("ton_iot", {}).get("static_multiclass_type", {}).get("best_model"),
                "feature_count": det_exp.get("ton_iot", {}).get("encoded_feature_count"),
            },
        ),
        (
            trained_models_dir / "forecast_baselines" / "xgb_lag_forecaster.joblib",
            {
                "model_id": "cicids_xgb_lag_forecaster",
                "task": "multi_step_attack_forecasting",
                "dataset": "CIC-IDS2017",
                "protocol": "within_block_legacy_overwrite",
                "is_temporal_suitable": True,
                "is_forecasting": True,
                "model_name": "XGBoost (lagged)",
                "feature_count": fc_exp.get("feature_count"),
            },
        ),
        (
            trained_models_dir / "forecast_baselines" / "xgb_lag_forecaster_cross_day.joblib",
            {
                "model_id": "cicids_xgb_lag_forecaster_cross_day",
                "task": "multi_step_attack_forecasting",
                "dataset": "CIC-IDS2017",
                "protocol": "cross_day_F1",
                "is_temporal_suitable": True,
                "is_forecasting": True,
                "model_name": "XGBoost (lagged)",
                "feature_count": fc_exp.get("feature_count"),
            },
        ),
        (
            trained_models_dir / "forecast_baselines" / "xgb_lag_forecaster_within_block.joblib",
            {
                "model_id": "cicids_xgb_lag_forecaster_within_block",
                "task": "multi_step_attack_forecasting",
                "dataset": "CIC-IDS2017",
                "protocol": "within_block_F2",
                "is_temporal_suitable": True,
                "is_forecasting": True,
                "model_name": "XGBoost (lagged)",
                "feature_count": fc_exp.get("feature_count"),
            },
        ),
    ]

    for arch in ("gru", "gru_v2", "lstm", "transformer"):
        for proto in ("cross_day", "within_block"):
            ckpt = trained_models_dir / "temporal" / f"{arch}_{proto}.pt"
            if ckpt.exists() or arch != "gru_v2":
                exp_row = temp_exp.get(proto, {}).get("models", {}).get(arch, {})
                known_specs.append(
                    (
                        ckpt,
                        {
                            "model_id": f"temporal_{arch}_{proto}",
                            "task": "multi_step_attack_forecasting",
                            "dataset": "CIC-IDS2017",
                            "protocol": proto,
                            "is_temporal_suitable": True,
                            "is_forecasting": True,
                            "model_name": f"{arch.upper()}WorldModel",
                            "feature_count": temp_exp.get(proto, {}).get("input_features"),
                            "temperature": exp_row.get("temperature"),
                            "best_epoch": exp_row.get("best_epoch"),
                            "n_params": exp_row.get("n_params"),
                            "selected": (
                                temp_exp.get("selected_cross_day_model") == arch
                                if proto == "cross_day"
                                else temp_exp.get("selected_within_block_model") == arch
                            ),
                        },
                    )
                )

    for path, fallback in known_specs:
        if not path.exists():
            continue
        sidecar = load_model_metadata(path)
        if sidecar is not None:
            entry = dict(sidecar)
            entry["exists"] = True
            entry["has_sidecar_metadata"] = True
            entry["relative_path"] = str(path.relative_to(trained_models_dir.parent)) if path.is_relative_to(trained_models_dir.parent) else str(path)
        else:
            entry = {
                "schema_version": "legacy-pre-v2",
                **fallback,
                "exists": True,
                "has_sidecar_metadata": False,
                "evaluation_context": EXPERIMENTAL_CONTEXT,
                "artifact_file": path.name,
                "relative_path": str(path.relative_to(trained_models_dir.parent)) if path.is_relative_to(trained_models_dir.parent) else str(path),
                "artifact_size_bytes": int(path.stat().st_size),
                "artifact_sha256": compute_file_sha256(path),
            }
        artifacts.append(entry)

    return {
        "registry_schema_version": REGISTRY_SCHEMA_VERSION,
        "evaluation_context": EXPERIMENTAL_CONTEXT,
        "total_models": len(artifacts),
        "detection_models": [a for a in artifacts if not a.get("is_forecasting")],
        "forecasting_models": [a for a in artifacts if a.get("is_forecasting")],
        "disclaimer": (
            "All listed models were trained on offline benchmark datasets (CIC-IDS2017 / ToN-IoT). "
            "Experimental metrics do not represent verified real-world network performance."
        ),
    }


def validate_feature_vector_schema(
    feature_dict: dict[str, Any],
    expected_columns: list[str],
    allow_missing: bool = False,
) -> tuple[list[str], list[str]]:
    """Validate incoming feature dictionary keys against a model's required schema.

    Returns `(missing_columns, extra_columns)`. Raises `ValueError` when
    `allow_missing=False` and any required feature is absent.
    """
    present = set(feature_dict.keys())
    expected = set(expected_columns)
    missing = [c for c in expected_columns if c not in present]
    extra = sorted(present - expected)
    if missing and not allow_missing:
        raise ValueError(
            f"Missing {len(missing)} required feature(s): {missing[:10]}"
        )
    return missing, extra
