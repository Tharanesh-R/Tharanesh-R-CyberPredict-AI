"""Comprehensive Unit, Integration, Security & Performance Tests for the Adaptive Defence Platform."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.drift.drift_detector import ConceptDriftMonitor, PageHinkleyDetector, adwin_mean_shift_score
from backend.explainability.stability import ExplanationStabilityMonitor
from backend.intelligence.attack_intelligence import AttackIntelligenceEngine
from backend.intelligence.correlator import ThreatCorrelator
from backend.learning.data_collector import ContinuousDataCollector, validate_sample_quality
from backend.learning.pipeline import (
    AcceptancePolicy,
    AutonomousLearningPipeline,
    check_acceptance_gates,
)
from backend.learning.registry_store import ModelLifecycleRegistry
from backend.live.unknown_detector import UnknownAttackDetector, classify_event_state
from backend.main import app
from backend.storage.database import CyberPredictStore


def test_five_state_unknown_classification_taxonomy() -> None:
    assert classify_event_state(is_classifiable=False, packet_count=1, supervised_label=None, rule_suspicious=False, is_unknown_anomaly=False) == "INSUFFICIENT_DATA"
    assert classify_event_state(is_classifiable=False, packet_count=4, supervised_label=None, rule_suspicious=False, is_unknown_anomaly=False) == "UNCLASSIFIED"
    assert classify_event_state(is_classifiable=True, packet_count=5, supervised_label="ATTACK", rule_suspicious=False, is_unknown_anomaly=False) == "KNOWN_ATTACK"
    assert classify_event_state(is_classifiable=True, packet_count=5, supervised_label="NORMAL", rule_suspicious=False, is_unknown_anomaly=True) == "UNKNOWN_SUSPICIOUS"
    assert classify_event_state(is_classifiable=True, packet_count=5, supervised_label="NORMAL", rule_suspicious=False, is_unknown_anomaly=False) == "NORMAL"


def test_trained_unknown_detector_scores_real_flow() -> None:
    det = UnknownAttackDetector()
    assert det.is_ready
    st = det.status()
    assert st["status"] == "ACTIVE"
    assert st["metrics"]["n_train_benign"] > 0

    sample = {c: 0.0 for c in det.bundle["feature_columns"]}
    sample["Destination Port"] = 443.0
    sample["Protocol"] = 6.0
    sample["Flow Duration"] = 50000.0
    t0 = time.perf_counter()
    res = det.score_batch([sample], protocols=["TCP"], dst_ports=[443])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(res) == 1
    assert res[0]["anomaly_score"] is not None
    assert res[0]["verification_status"] == "UNVERIFIED"
    assert elapsed_ms < 500.0


def test_sqlite_store_correlator_and_attack_intelligence(tmp_path: Path) -> None:
    st = CyberPredictStore(tmp_path / "test.db")
    corr = ThreatCorrelator(window_s=300.0)
    intel = AttackIntelligenceEngine(store=st)
    now = time.time()

    # Two similar suspected attacks + one verified attack + one unknown anomaly + one duplicate event_id
    for i, (eid, state, ver, cat) in enumerate(
        [
            ("EV-1", "KNOWN_ATTACK", "UNVERIFIED", "DoS_DDoS"),
            ("EV-2", "KNOWN_ATTACK", "UNVERIFIED", "DoS_DDoS"),
            ("EV-2", "KNOWN_ATTACK", "UNVERIFIED", "DoS_DDoS"),  # duplicate ignored by correlator
            ("EV-3", "KNOWN_ATTACK", "VERIFIED_ATTACK", "PortScan"),
            ("EV-4", "UNKNOWN_SUSPICIOUS", "UNVERIFIED", "UNKNOWN_ANOMALY"),
        ]
    ):
        ev = {
            "event_id": eid,
            "epoch_ts": now - 10 + i,
            "source_ip": "10.0.0.5",
            "destination_ip": "10.0.0.10",
            "protocol": "TCP",
            "category": cat,
            "classification_state": state,
            "severity": "HIGH",
            "detection_method": "AI_MODEL",
            "verification_status": ver,
            "reason": "test",
        }
        c = corr.correlate(ev)
        ev["correlation_group_id"] = c["correlation_group_id"]
        st.record_security_event(ev)

    st.record_flow({"flow_id": "ben-1", "epoch_ts": now - 5, "src_ip": "10.0.0.2", "dst_ip": "10.0.0.10", "protocol": "TCP", "packets": 4, "bytes": 400, "classification_state": "NORMAL"})

    s = intel.summary("15m")
    assert s["total_security_events"] == 4
    assert s["confirmed_attacks"] == 1
    assert s["suspected_attacks"] == 2
    assert s["unknown_activity"] == 1
    assert s["benign_traffic"] == 1
    assert s["repeated_pattern_count"] >= 1
    assert intel.unknown_events()["total"] == 1

    # Online backup & retention check
    bk = st.backup_to(tmp_path / "backup.db")
    assert bk["size_bytes"] > 0
    assert st.prune_retention(max_age_hours=0.000001)["security_events"] >= 0
    st.close()


def test_concept_drift_page_hinkley_adwin_and_monitor(tmp_path: Path) -> None:
    ph = PageHinkleyDetector(delta=0.01, threshold=3.0)
    triggered = False
    for v in [0.1] * 20 + [0.95] * 25:
        hit, _ = ph.update(v)
        if hit:
            triggered = True
    assert triggered

    ad_hit, ratio = adwin_mean_shift_score([0.05] * 20 + [0.90] * 20)
    assert ad_hit and ratio > 1.0

    st = CyberPredictStore(tmp_path / "drift.db")
    dm = ConceptDriftMonitor(store=st)
    for _ in range(15):
        dm.observe_flow(attack_prob=0.05, confidence=0.95, protocol="TCP")
    for _ in range(15):
        dm.observe_flow(attack_prob=0.95, confidence=0.52, protocol="ICMP")
    rep = dm.evaluate(persist=True)
    assert rep["severity"] in ("LOW_DRIFT", "MODERATE_DRIFT", "HIGH_DRIFT", "CRITICAL_DRIFT")
    assert len(dm.history()) == 1
    st.close()


def test_data_collector_anti_poisoning_and_verification(tmp_path: Path) -> None:
    st = CyberPredictStore(tmp_path / "coll.db")
    dc = ContinuousDataCollector(store=st)

    # Poisoned extreme vector rejected
    ok, reason, _ = validate_sample_quality({"a": 1e20, "b": 1e20, "c": 1e20, "d": 1e20, "e": 1e20, "f": 1e20})
    assert not ok and "POISON" in reason

    # Malformed non-numeric rejected
    ok, reason, _ = validate_sample_quality({"a": "not-a-float"})
    assert not ok and "INVALID_TYPE" in reason

    # Valid sample enters strictly as UNLABELLED (never auto-trusted!)
    res1 = dc.collect_sample(
        features={"f1": 1.0, "f2": 2.0},
        feature_schema_hash="abc123",
        dataset_origin="cicids2017_live",
        source_model_version="v1",
        detection_method="ISOLATION_FOREST",
        detection_confidence=0.8,
        anomaly_score=3.5,
        suspected_category="UNKNOWN_ANOMALY",
    )
    assert res1["stored"] is True and res1["verification_status"] == "UNLABELLED"

    # Duplicate fingerprint rejected
    res2 = dc.collect_sample(
        features={"f1": 1.0, "f2": 2.0},
        feature_schema_hash="abc123",
        dataset_origin="cicids2017_live",
        source_model_version="v1",
        detection_method="ISOLATION_FOREST",
        detection_confidence=0.8,
        anomaly_score=3.5,
        suspected_category="UNKNOWN_ANOMALY",
    )
    assert res2["stored"] is False and res2["reason"] == "DUPLICATE_FINGERPRINT"

    # Untrusted provenance refused
    try:
        dc.verify_sample(
            res1["sample_id"],
            verification_status="VERIFIED_ATTACK",
            label="DoS",
            provenance="self_predicted_model",
            actor="bot",
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Must reject untrusted label provenance")

    # Trusted provenance succeeds and writes audit log
    ver = dc.verify_sample(
        res1["sample_id"],
        verification_status="VERIFIED_ATTACK",
        label="PortScan",
        provenance="analyst_verified",
        actor="analyst",
    )
    assert ver["verification_status"] == "VERIFIED_ATTACK"
    assert dc.counts()["VERIFIED_ATTACK"] == 1
    assert len(st.list_audit_logs()) == 1
    st.close()


def test_acceptance_gates_atomic_promotion_tamper_rejection_and_rollback(tmp_path: Path) -> None:
    st = CyberPredictStore(tmp_path / "reg.db")
    reg = ModelLifecycleRegistry(store=st, pointer_path=tmp_path / "pointer.json")

    good_m = {"precision": 0.99, "recall": 0.99, "f1": 0.99, "balanced_accuracy": 0.99, "mcc": 0.98, "fpr": 0.01, "fnr": 0.01, "brier": 0.01, "ece": 0.01, "latency_ms_per_sample": 0.2}
    bad_m = dict(good_m, f1=0.60, recall=0.55)
    ok, reasons = check_acceptance_gates(bad_m, good_m, AcceptancePolicy())
    assert not ok and any("recall" in r for r in reasons)

    # Create fake artifact files for promotion/tamper/rollback test
    a1 = tmp_path / "m1.joblib"
    a2 = tmp_path / "m2.joblib"
    a1.write_bytes(b"model-v1")
    a2.write_bytes(b"model-v2")
    from backend.models.registry import compute_file_sha256

    reg.register_model({"model_id": "m1", "version": "1", "model_family": "HGB", "dataset_origin": "test", "feature_schema_hash": "h", "sha256": compute_file_sha256(a1), "status": "APPROVED", "artifact_path": str(a1)})
    reg.register_model({"model_id": "m2", "version": "2", "model_family": "HGB", "dataset_origin": "test", "feature_schema_hash": "h", "sha256": compute_file_sha256(a2), "status": "APPROVED", "artifact_path": str(a2)})

    reg.promote("m1", slot="test_slot", actor="test")
    reg.promote("m2", slot="test_slot", actor="test")
    assert reg.read_pointer()["test_slot"] == "m2"

    # Rollback switches atomically back to m1
    rb = reg.rollback(slot="test_slot", actor="test", reason="simulated degradation")
    assert rb["active_model_id"] == "m1"
    assert reg.read_pointer()["test_slot"] == "m1"

    # Tampering artifact MUST block promotion via SHA-256 check
    a2.write_bytes(b"TAMPERED-PAYLOAD")
    try:
        reg.promote("m2", slot="test_slot", actor="test")
    except RuntimeError as exc:
        assert "SHA-256" in str(exc)
    else:
        raise AssertionError("Tampered artifact must fail SHA-256 integrity check")
    st.close()


def test_explanation_stability_and_platform_endpoints_with_auth(monkeypatch) -> None:
    sm = ExplanationStabilityMonitor()
    sm.record("DoS_DDoS", "v1", {"SYN Flag Count": 0.8, "Flow Bytes/s": 0.6})
    sm.record("DoS_DDoS", "v1", {"SYN Flag Count": 0.78, "Flow Bytes/s": 0.62})
    assert sm.summary()["categories"]["DoS_DDoS"]["status"] == "STABLE"

    client = TestClient(app)
    for ep in (
        "/api/monitoring/status",
        "/api/monitoring/interfaces",
        "/api/monitoring/statistics",
        "/api/attacks/summary?window=15m",
        "/api/attacks/frequency?window=1h",
        "/api/attacks/categories",
        "/api/attacks/patterns",
        "/api/attacks/unknown",
        "/api/attacks/events",
        "/api/drift/status",
        "/api/drift/history",
        "/api/forecast/advanced",
        "/api/forecast/history",
        "/api/learning/status",
        "/api/learning/samples",
        "/api/learning/jobs",
        "/api/learning/evaluations",
        "/api/models/production",
        "/api/models/compare",
        "/api/models/deployments",
        "/api/explainability/stability",
        "/api/audit/logs",
    ):
        assert client.get(ep).status_code == 200, f"{ep} failed"

    # API key auth enforcement test
    monkeypatch.setenv("CYBERPREDICT_API_KEY", "unit-test-secret-key")
    assert client.post("/api/drift/evaluate").status_code == 401
    assert client.post("/api/drift/evaluate", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/api/drift/evaluate", headers={"X-API-Key": "unit-test-secret-key"}).status_code == 200
