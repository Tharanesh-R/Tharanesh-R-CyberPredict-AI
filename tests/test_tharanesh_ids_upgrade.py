"""Tests for Tharanesh branch upgrades: capture safety, O(1) FlowTracker, ML contract v2.0.0,
ICMP burst rule, alert metadata, memory pruning, stderr/health diagnostics, and API validation.
"""
from __future__ import annotations

import time
from typing import Any

from fastapi.testclient import TestClient

from backend.live import interfaces, monitor as monitor_mod
from backend.live.detector import LiveFlowDetector
from backend.live.flow_tracker import FlowTracker
from backend.live.monitor import LiveTrafficMonitor
from backend.live.rules import RuleConfig, SuspiciousActivityRuleEngine
from backend.main import app
from backend.models.registry import LIVE_CONTEXT, REGISTRY_SCHEMA_VERSION


def test_interface_name_validation_prevents_option_injection() -> None:
    for good in ("wlan0", "eth0", "lo", "wlan0_ap", "enp0s3.10", "tun-0"):
        assert interfaces.validate_interface_name(good) == good

    for bad in ("", "-i", "--help", "wlan0;ls", "eth0 && whoami", "wlan 0", "-any"):
        try:
            interfaces.validate_interface_name(bad)
        except ValueError:
            continue
        raise AssertionError(f"Expected ValueError for unsafe interface name {bad!r}")


def test_capture_backend_includes_permission_metadata() -> None:
    info = interfaces.check_capture_backend()
    assert "backend" in info
    assert "tool" in info
    assert "available" in info
    assert "permission_ok" in info
    assert "in_wireshark_group" in info
    assert "dumpcap_caps" in info
    assert "permission_detail" in info


def test_flow_tracker_lru_eviction_and_o1_index() -> None:
    tr = FlowTracker(max_flows=3)
    f1 = tr.ingest_packet(1.0, "10.0.0.1", "10.0.0.2", 1001, 80, 6, 0, 20, 0x02, 64240)
    f2 = tr.ingest_packet(2.0, "10.0.0.1", "10.0.0.2", 1002, 80, 6, 0, 20, 0x02, 64240)
    f3 = tr.ingest_packet(3.0, "10.0.0.1", "10.0.0.2", 1003, 80, 6, 0, 20, 0x02, 64240)
    assert tr.get_by_flow_id(f1.flow_id) is f1

    # Touch f1 so f2 becomes the least-recently-used flow
    tr.ingest_packet(4.0, "10.0.0.2", "10.0.0.1", 80, 1001, 6, 0, 20, 0x12, 65535)
    f4 = tr.ingest_packet(5.0, "10.0.0.1", "10.0.0.2", 1004, 80, 6, 0, 20, 0x02, 64240)

    assert tr.evicted_count == 1
    assert tr.get_by_flow_id(f2.flow_id) is None
    assert tr.get_by_flow_id(f1.flow_id) is f1
    assert tr.get_by_flow_id(f3.flow_id) is f3
    assert tr.get_by_flow_id(f4.flow_id) is f4

    expired = tr.pop_expired(now=25.0, idle_timeout_s=15.0)
    assert len(expired) == 3
    assert tr.get_by_flow_id(f1.flow_id) is None
    tr.clear()
    assert len(tr.flows) == 0 and len(tr._by_flow_id) == 0


def test_live_detector_uses_shared_ml_registry_contract() -> None:
    det = LiveFlowDetector()
    compat = det.compatibility_report
    assert compat["schema_version"] == REGISTRY_SCHEMA_VERSION
    assert compat["evaluation_context"] == LIVE_CONTEXT
    assert compat["feature_schema_hash"]
    assert compat["binary_model_sha256"]

    tr = FlowTracker()
    fs = tr.ingest_packet(10.0, "10.1.140.5", "10.1.140.11", 51234, 443, 6, 120, 20, 0x02, 64240)
    tr.ingest_packet(10.02, "10.1.140.11", "10.1.140.5", 443, 51234, 6, 200, 20, 0x12, 65535)
    preds = det.predict_batch([fs.to_cicids_features()])
    assert len(preds) == 1
    p = preds[0]
    assert p["schema_version"] == REGISTRY_SCHEMA_VERSION
    assert p["evaluation_context"] == LIVE_CONTEXT
    assert "confidence_summary" in p
    assert p["confidence_summary"]["evaluation_context"] == LIVE_CONTEXT
    assert p["confidence_summary"]["confidence_band"] in {
        "HIGH",
        "MODERATE",
        "LOW",
        "UNCERTAIN",
        "LOW_OOD",
    }


def test_rule_engine_alert_protocol_icmp_burst_and_state_pruning() -> None:
    cfg = RuleConfig(icmp_burst_threshold=10, port_scan_window_s=30.0)
    eng = SuspiciousActivityRuleEngine(config=cfg, local_ips={"10.1.140.11"})
    t0 = 1000.0

    # Small normal ICMP traffic -> zero alerts
    for i in range(5):
        eng.observe_packet(t0 + i * 0.2, "10.1.140.99", "10.1.140.11", 0, 1, 0, f"icmp-ok-{i}")
    assert eng.snapshot(now=t0 + 2.0, rolling_window_s=60)["active_alert_count"] == 0

    # ICMP sweep across 5 destinations reaching threshold -> ICMP_HOST_SWEEP alert
    for i in range(10):
        eng.observe_packet(t0 + 3.0 + i * 0.1, "10.1.140.88", f"10.1.140.{20 + (i % 5)}", 0, 1, 0, f"icmp-sw-{i}")

    snap = eng.snapshot(now=t0 + 4.5, rolling_window_s=60)
    icmp_alerts = [a for a in snap["alerts"] if a["detection_category"] == "ICMP_BURST"]
    assert len(icmp_alerts) == 1
    a = icmp_alerts[0]
    assert a["protocol"] == "ICMP"
    assert a["threat_category"] == "ICMP_BURST"
    assert a["pattern_subtype"] == "ICMP_HOST_SWEEP"
    assert a["source_ip"] == "10.1.140.88"
    assert a["destination_ip"] == "MULTIPLE"
    assert a["severity"] == "HIGH"
    assert "timestamp" in a and "detection_reason" in a

    # Idle flow state pruning keeps _flow_states bounded over long runs
    eng.observe_packet(t0, "10.1.140.7", "10.1.140.11", 8080, 6, 0x02, "old-tcp-1")
    assert "old-tcp-1" in eng._flow_states
    eng.prune(now=t0 + 300.0)
    assert "old-tcp-1" not in eng._flow_states


def test_monitor_rejects_down_interface_and_missing_permissions(monkeypatch: Any) -> None:
    mon = LiveTrafficMonitor()
    monkeypatch.setattr(
        monitor_mod,
        "discover_interfaces",
        lambda: [
            {"name": "docker0", "kind": "virtual", "state": "DOWN", "is_up": False, "ipv4": ["172.17.0.1"], "ipv6": []}
        ],
    )
    monkeypatch.setattr(
        monitor_mod,
        "get_interface_info",
        lambda name: {"name": "docker0", "kind": "virtual", "state": "DOWN", "is_up": False, "ipv4": ["172.17.0.1"], "ipv6": []}
        if name == "docker0"
        else None,
    )
    monkeypatch.setattr(
        monitor_mod,
        "check_capture_backend",
        lambda: {"available": True, "backend": "tshark", "permission_ok": True},
    )
    try:
        mon.start(interface="docker0")
    except ValueError as exc:
        assert "DOWN" in str(exc)
    else:
        raise AssertionError("Expected ValueError for DOWN interface")

    # Missing capture permissions -> RuntimeError with remediation guidance
    monkeypatch.setattr(
        monitor_mod,
        "check_capture_backend",
        lambda: {
            "available": True,
            "backend": "tshark",
            "permission_ok": False,
            "permission_detail": "No dumpcap caps.",
            "remediation": "sudo usermod -aG wireshark $USER",
        },
    )
    try:
        mon.start(interface="docker0")
    except RuntimeError as exc:
        assert "wireshark" in str(exc)
    else:
        raise AssertionError("Expected RuntimeError when permission_ok is False")


def test_live_api_validation_and_health_endpoint() -> None:
    client = TestClient(app)

    r_health = client.get("/api/live/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] in ("ok", "degraded")
    assert "capture_health" in body
    assert "capture_backend" in body

    r_status = client.get("/api/live/status")
    assert r_status.status_code == 200
    assert "capture_health" in r_status.json()
    assert "malformed_lines_skipped" in r_status.json()["capture_health"]

    # Alerts query validation
    assert client.get("/api/live/alerts?active_only=true&severity=HIGH&limit=10").status_code == 200
    assert client.get("/api/live/alerts?severity=BOGUS").status_code == 422
    assert client.get("/api/live/alerts?limit=999").status_code == 422

    # Logs query validation
    assert client.get("/api/live/logs?limit=0").status_code == 422
    assert client.get("/api/live/logs?limit=25").status_code == 200

    # Interface option-injection guard
    assert client.post("/api/live/start", json={"interface": "-X"}).status_code == 422
    assert client.put("/api/live/config", json={"preferred_interface": "--help"}).status_code == 422
