"""Unified Platform REST API routes for Adaptive Defence, Intelligence, Drift,
Continuous Learning, Model Lifecycle, Explainability Stability, and Audit Logs.

Preserves ALL existing `/api/*` and `/api/live/*` routes unchanged.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from backend.api.live_routes import StartLiveRequest, monitor as live_monitor
from backend.app.config import PROJECT_ROOT
from backend.drift.drift_detector import ConceptDriftMonitor
from backend.explainability.stability import ExplanationStabilityMonitor
from backend.forecasting.advanced_forecaster import AdvancedForecaster
from backend.intelligence.attack_intelligence import AttackIntelligenceEngine
from backend.intelligence.correlator import ThreatCorrelator
from backend.learning.data_collector import ContinuousDataCollector
from backend.learning.dataset_adapters import DatasetAdapter
from backend.learning.pipeline import AutonomousLearningPipeline
from backend.learning.registry_store import ModelLifecycleRegistry
from backend.live.interfaces import check_capture_backend, discover_interfaces
from backend.live.rules import RuleConfig
from backend.live.unknown_detector import UnknownAttackDetector
from backend.security.auth import auth_mode_summary, require_privileged_access
from backend.storage.database import get_store

logger = logging.getLogger(__name__)
platform_router = APIRouter(prefix="/api")

# Shared singleton runtime services (thread-safe)
store = get_store()
unknown_detector = UnknownAttackDetector()
correlator = ThreatCorrelator()
attack_intel = AttackIntelligenceEngine(store=store)
drift_monitor = ConceptDriftMonitor(store=store)
adv_forecaster = AdvancedForecaster()
data_collector = ContinuousDataCollector(store=store)
lifecycle_registry = ModelLifecycleRegistry(store=store)
learning_pipeline = AutonomousLearningPipeline(store=store, registry=lifecycle_registry)
stability_monitor = ExplanationStabilityMonitor()

# Attach platform services onto LiveTrafficMonitor cleanly (optional, zero break if omitted)
live_monitor.attach_platform_services(
    store=store,
    unknown_detector=unknown_detector,
    correlator=correlator,
    drift_monitor=drift_monitor,
    data_collector=data_collector,
)


class VerifySampleRequest(BaseModel):
    verification_status: str = Field(..., pattern="^(VERIFIED_ATTACK|VERIFIED_BENIGN|REJECTED_POISON)$")
    label: str = Field(..., min_length=1, max_length=64)
    provenance: str = Field(..., pattern="^(analyst_verified|trusted_feed|authorized_lab_ground_truth)$")


class StartCandidateTrainRequest(BaseModel):
    dataset_id: str = Field(default="cicids2017", pattern="^(cicids2017|ton_iot)$")
    auto_promote: bool = Field(default=False)


class RollbackRequest(BaseModel):
    slot: str = Field(default="cicids2017_binary", max_length=64)
    target_model_id: Optional[str] = Field(default=None, max_length=120)
    reason: str = Field(default="Operator-initiated rollback", max_length=240)


# ---- Monitoring Aliases & Extended Telemetry ----
@platform_router.get("/monitoring/status")
def monitoring_status() -> dict[str, Any]:
    snap = live_monitor.snapshot()
    snap["unknown_detector"] = unknown_detector.status()
    snap["drift"] = drift_monitor.status()
    snap["auth_mode"] = auth_mode_summary()
    return snap


@platform_router.get("/monitoring/interfaces")
def monitoring_interfaces() -> dict[str, Any]:
    return {"interfaces": discover_interfaces(), "capture_backend": check_capture_backend()}


@platform_router.post("/monitoring/start")
def monitoring_start(req: StartLiveRequest, actor: str = Depends(require_privileged_access)) -> dict[str, Any]:
    try:
        rc = RuleConfig(**req.rules.model_dump()) if req.rules is not None else None
        out = live_monitor.start(interface=req.interface, rolling_window_s=req.rolling_window_s, rule_config=rc, target_ip=req.target_ip)
        store.record_audit(actor, "MONITOR_START", str(out.get("interface")), "OK", {"window": req.rolling_window_s})
        return out
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@platform_router.post("/monitoring/stop")
def monitoring_stop(actor: str = Depends(require_privileged_access)) -> dict[str, Any]:
    out = live_monitor.stop()
    store.record_audit(actor, "MONITOR_STOP", str(out.get("interface")), "OK")
    return out


@platform_router.get("/monitoring/statistics")
def monitoring_statistics() -> dict[str, Any]:
    snap = live_monitor.snapshot()
    return {
        "observed": snap["observed"],
        "capture_health": snap.get("capture_health", {}),
        "ai_classification": snap["ai_classification"],
        "rule_detection": {
            "active_alert_count": snap["rule_detection"]["active_alert_count"],
            "cumulative_alert_count": snap["rule_detection"]["cumulative_alert_count"],
            "rolling_suspicious_flow_count": snap["rule_detection"]["rolling_suspicious_flow_count"],
        },
        "unknown_detector": unknown_detector.status(),
        "sample_counts": data_collector.counts(),
    }


# ---- Attack Frequency & Threat Intelligence ----
@platform_router.get("/attacks/summary")
def attacks_summary(
    window: str = Query(default="15m", pattern="^(realtime|1m|5m|15m|1h|24h|custom)$"),
    start_ts: Optional[float] = Query(default=None),
    end_ts: Optional[float] = Query(default=None),
) -> dict[str, Any]:
    return attack_intel.summary(window=window, start_ts=start_ts, end_ts=end_ts)


@platform_router.get("/attacks/frequency")
def attacks_frequency(
    window: str = Query(default="1h", pattern="^(realtime|1m|5m|15m|1h|24h)$"),
    bucket_seconds: int = Query(default=60, ge=10, le=3600),
) -> dict[str, Any]:
    return attack_intel.frequency_series(window=window, bucket_seconds=bucket_seconds)


@platform_router.get("/attacks/categories")
def attacks_categories(window: str = Query(default="1h", pattern="^(realtime|1m|5m|15m|1h|24h)$")) -> dict[str, Any]:
    s = attack_intel.summary(window=window)
    return {
        "window": s["window"],
        "categories": s["category_distribution"],
        "protocols": s["protocol_distribution"],
        "severities": s["severity_distribution"],
    }


@platform_router.get("/attacks/patterns")
def attacks_patterns(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
    pats = correlator.patterns(limit=limit)
    return {"total_patterns": len(pats), "patterns": pats}


@platform_router.get("/attacks/unknown")
def attacks_unknown(limit: int = Query(default=100, ge=1, le=500)) -> dict[str, Any]:
    data = attack_intel.unknown_events(limit=limit)
    data["detector_status"] = unknown_detector.status()
    return data


@platform_router.get("/attacks/events")
def attacks_events(
    limit: int = Query(default=100, ge=1, le=500),
    category: Optional[str] = Query(default=None, max_length=64),
    state: Optional[str] = Query(default=None, max_length=32),
    severity: Optional[str] = Query(default=None, pattern="^(LOW|MEDIUM|HIGH|CRITICAL)$"),
) -> dict[str, Any]:
    evs = attack_intel.list_events(limit=limit, category=category, state=state, severity=severity)
    return {"total": len(evs), "events": evs}


# ---- Concept Drift ----
@platform_router.get("/drift/status")
def drift_status() -> dict[str, Any]:
    return drift_monitor.status()


@platform_router.post("/drift/evaluate")
def drift_evaluate(actor: str = Depends(require_privileged_access)) -> dict[str, Any]:
    rep = drift_monitor.evaluate(persist=True)
    store.record_audit(actor, "DRIFT_EVALUATE", rep["drift_id"], rep["severity"], {"score": rep["drift_score"]})
    return rep


@platform_router.get("/drift/history")
def drift_history(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
    return {"events": drift_monitor.history(limit=limit)}


# ---- Advanced Multi-Horizon Forecasting ----
@platform_router.get("/forecast/advanced")
def forecast_advanced(
    window_index: Optional[int] = Query(default=None, ge=0),
    protocol: str = Query(default="cross_day", pattern="^(cross_day|within_block)$"),
) -> dict[str, Any]:
    readiness = live_monitor.forecast_readiness(required_minutes=15)
    drift_sev = drift_monitor.status().get("severity", "NORMAL")
    return adv_forecaster.forecast_multi_horizon(
        window_index=window_index,
        protocol=protocol,
        live_history_minutes=int(readiness.get("available_live_minutes", 0)),
        drift_severity=drift_sev,
    )


@platform_router.get("/forecast/history")
def forecast_history() -> dict[str, Any]:
    return {"history": adv_forecaster.history()}


# ---- Continuous Learning & Data Collection ----
@platform_router.get("/learning/status")
def learning_status() -> dict[str, Any]:
    return {
        "sample_counts": data_collector.counts(),
        "dataset_adapters": [DatasetAdapter("cicids2017").describe(), DatasetAdapter("ton_iot").describe()],
        "jobs": learning_pipeline.list_jobs(limit=10),
        "acceptance_policy": learning_pipeline.policy.to_dict(),
        "auth_mode": auth_mode_summary(),
        "safety_note": (
            "Unverified live predictions are stored as UNLABELLED and NEVER used as supervised "
            "training ground truth. Candidate promotion requires passing every mandatory gate."
        ),
    }


@platform_router.get("/learning/samples")
def learning_samples(
    verification_status: Optional[str] = Query(default=None, pattern="^(UNLABELLED|VERIFIED_ATTACK|VERIFIED_BENIGN|REJECTED_POISON)$"),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    return {
        "counts": data_collector.counts(),
        "samples": data_collector.list_samples(verification_status=verification_status, limit=limit),
    }


@platform_router.post("/learning/samples/{sample_id}/verify")
def learning_verify_sample(
    sample_id: str,
    req: VerifySampleRequest,
    actor: str = Depends(require_privileged_access),
) -> dict[str, Any]:
    try:
        return data_collector.verify_sample(
            sample_id,
            verification_status=req.verification_status,
            label=req.label,
            provenance=req.provenance,
            actor=actor,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@platform_router.get("/learning/jobs")
def learning_jobs(limit: int = Query(default=30, ge=1, le=100)) -> dict[str, Any]:
    return {"jobs": learning_pipeline.list_jobs(limit=limit)}


@platform_router.post("/learning/train")
def learning_start_train(
    req: StartCandidateTrainRequest,
    actor: str = Depends(require_privileged_access),
) -> dict[str, Any]:
    try:
        res = learning_pipeline.start_background_job(
            dataset_id=req.dataset_id,
            auto_promote=req.auto_promote,
            actor=actor,
        )
        store.record_audit(actor, "START_TRAINING", res["job_id"], "QUEUED", {"dataset_id": req.dataset_id, "auto_promote": req.auto_promote})
        return res
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@platform_router.get("/learning/evaluations")
def learning_evaluations() -> dict[str, Any]:
    models = lifecycle_registry.list_models()
    return {
        "evaluations": [
            {
                "model_id": m["model_id"],
                "version": m["version"],
                "status": m["status"],
                "dataset_origin": m["dataset_origin"],
                "training_timestamp": m["training_timestamp"],
                "metrics": m["metrics"],
                "calibration": m["calibration"],
                "provenance": m["provenance"],
            }
            for m in models
        ]
    }


# ---- Model Lifecycle Management ----
@platform_router.get("/models/production")
def models_production() -> dict[str, Any]:
    return {
        "pointer": lifecycle_registry.read_pointer(),
        "production_model": lifecycle_registry.production_model(),
        "unknown_detector": unknown_detector.status(),
    }


@platform_router.get("/models/compare")
def models_compare() -> dict[str, Any]:
    return {"models": lifecycle_registry.list_models()}


@platform_router.get("/models/deployments")
def models_deployments(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
    return {"deployments": lifecycle_registry.list_deployments(limit=limit)}


@platform_router.post("/models/promote/{model_id}")
def models_promote(
    model_id: str,
    actor: str = Depends(require_privileged_access),
) -> dict[str, Any]:
    try:
        return lifecycle_registry.promote(model_id, actor=actor, reason="Authorized manual promotion")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@platform_router.post("/models/rollback")
def models_rollback(
    req: RollbackRequest,
    actor: str = Depends(require_privileged_access),
) -> dict[str, Any]:
    try:
        return lifecycle_registry.rollback(
            slot=req.slot,
            target_model_id=req.target_model_id,
            actor=actor,
            reason=req.reason,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---- Explainability Stability, Audit & DB Backup ----
@platform_router.get("/explainability/stability")
def explainability_stability() -> dict[str, Any]:
    return stability_monitor.summary()


@platform_router.get("/audit/logs")
def audit_logs(limit: int = Query(default=100, ge=1, le=500)) -> dict[str, Any]:
    return {"logs": store.list_audit_logs(limit=limit), "auth_mode": auth_mode_summary()}


@platform_router.post("/storage/backup")
def storage_backup(actor: str = Depends(require_privileged_access)) -> dict[str, Any]:
    dest = PROJECT_ROOT / "datasets" / "runtime" / "backups" / "cyberpredict_backup.db"
    res = store.backup_to(dest)
    store.record_audit(actor, "STORAGE_BACKUP", str(dest.name), "OK", {"size_bytes": res["size_bytes"]})
    return res
