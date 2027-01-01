"""Tests for the Lab Update: anomaly stub, config/rule APIs, lab IP guards, supported features."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import time

from fastapi.testclient import TestClient

from backend.live.anomaly import IsolationForestAnomalyStub
from backend.live.monitor import LiveTrafficMonitor, validate_lab_ip
from backend.main import app


def _load_termux_script():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "termux_traffic_generator.py"
    spec = importlib.util.spec_from_file_location("termux_traffic_generator", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_isolation_forest_stub_never_claims_implemented() -> None:
    stub = IsolationForestAnomalyStub()
    st = stub.status()
    assert st["implemented"] is False
    assert st["trained"] is False
    assert st["active"] is False
    assert st["status"] == "NOT_IMPLEMENTED"

    scored = stub.score_batch([{"Destination Port": 80.0}])
    assert len(scored) == 1
    assert scored[0]["status"] == "NOT_IMPLEMENTED"
    assert scored[0]["anomaly_score"] is None
    assert scored[0]["is_anomaly"] is None


def test_lab_ip_validation_rejects_public_ips() -> None:
    assert validate_lab_ip("127.0.0.1") == "127.0.0.1"
    assert validate_lab_ip("10.1.140.21") == "10.1.140.21"
    assert validate_lab_ip("10.153.251.176") == "10.153.251.176"
    assert validate_lab_ip("192.168.42.1") == "192.168.42.1"

    for bad in ("8.8.8.8", "1.1.1.1", "224.0.0.1", "0.0.0.0", "not-an-ip"):
        try:
            validate_lab_ip(bad)
        except ValueError:
            continue
        raise AssertionError(f"Expected ValueError for disallowed IP {bad!r}")


def test_live_config_rules_and_anomaly_endpoints() -> None:
    client = TestClient(app)

    # Anomaly status endpoint honestly reports trained IsolationForest+ZDistance status
    r_anom = client.get("/api/live/anomaly/status")
    assert r_anom.status_code == 200
    assert r_anom.json()["implemented"] is True
    assert r_anom.json()["status"] == "ACTIVE"

    # Config GET exposes wifi visibility note & authorized lab IPs
    r_cfg = client.get("/api/live/config")
    assert r_cfg.status_code == 200
    body = r_cfg.json()
    assert "wifi_visibility_note" in body["config"]
    assert "127.0.0.1" in body["config"]["authorized_lab_ips"]
    assert body["anomaly_detection"]["status"] == "ACTIVE"

    # Config PUT strictly rejects public IPs
    r_bad = client.put("/api/live/config", json={"target_ip": "8.8.8.8"})
    assert r_bad.status_code == 400
    r_bad2 = client.put("/api/live/config", json={"authorized_lab_ips": ["127.0.0.1", "8.8.4.4"]})
    assert r_bad2.status_code == 400

    # Config PUT accepts valid private/loopback lab IP & restores cleanly
    orig_window = body["config"]["rolling_window_s"]
    orig_ips = body["config"]["authorized_lab_ips"]
    r_ok = client.put(
        "/api/live/config",
        json={"rolling_window_s": 90, "target_ip": "10.1.140.21"},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["config"]["rolling_window_s"] == 90
    assert r_ok.json()["config"]["target_ip"] == "10.1.140.21"
    client.put(
        "/api/live/config",
        json={"rolling_window_s": orig_window, "authorized_lab_ips": orig_ips},
    )

    # Rules PUT validates bounds and applies updates safely
    orig_rules = client.get("/api/live/rules").json()["config"]
    r_rule_bad = client.put("/api/live/rules", json={"port_scan_min_ports": 1})
    assert r_rule_bad.status_code == 422

    updated_rules = dict(orig_rules)
    updated_rules["port_scan_min_ports"] = 6
    r_rule_ok = client.put("/api/live/rules", json=updated_rules)
    assert r_rule_ok.status_code == 200
    assert r_rule_ok.json()["config"]["port_scan_min_ports"] == 6
    # Restore original thresholds
    client.put("/api/live/rules", json=orig_rules)


def test_snapshot_exposes_supported_features_and_visibility_note() -> None:
    mon = LiveTrafficMonitor()
    mon.local_ips = {"10.1.140.21"}
    now = time.time()
    # 2-packet TCP flow -> classifiable & emits supported_features dict
    mon._ingest_parsed_packet(now, 74, 0, "10.1.140.55", "10.1.140.21", 6, 50000, 8080, 20, 0x02, 64240)
    mon._ingest_parsed_packet(now + 0.02, 74, 0, "10.1.140.21", "10.1.140.55", 6, 8080, 50000, 20, 0x12, 65535)
    active = list(mon._tracker.flows.values())
    mon._classify_flows_batch(active, [], now + 0.05)

    snap = mon.snapshot()
    assert "wifi_visibility_note" in snap
    assert snap["anomaly_detection"]["status"] in ("ACTIVE", "NOT_IMPLEMENTED")
    assert len(snap["recent_flows"]) >= 1
    sf = snap["recent_flows"][0]["supported_features"]
    assert sf["extracted_features"] == 72
    assert sf["total_schema_features"] == 78
    assert sf["fwd_packets"] == 1
    assert sf["bwd_packets"] == 1


def test_termux_generator_safety_policy() -> None:
    mod = _load_termux_script()
    assert mod.validate_target("10.1.140.21") == "10.1.140.21"
    assert mod.validate_target("10.153.251.176") == "10.153.251.176"
    assert mod.validate_target("192.168.42.1") == "192.168.42.1"
    assert mod.validate_target("127.0.0.1") == "127.0.0.1"

    for bad in ("8.8.8.8", "10.255.255.254", "example.com", "224.0.0.1"):
        try:
            mod.validate_target(bad)
        except ValueError:
            continue
        raise AssertionError(f"Termux script must reject {bad!r}")
