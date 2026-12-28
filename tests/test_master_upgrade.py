"""Tests for Master Upgrade features: reset, DNS, top talkers, SYN/volume rules, MITRE, logs, forecast readiness."""
from __future__ import annotations

import time

from fastapi.testclient import TestClient

from backend.forecasting.forecaster import TemporalForecastEngine
from backend.live.monitor import LiveTrafficMonitor
from backend.live.rules import RuleConfig, SuspiciousActivityRuleEngine
from backend.main import app
from backend.mitre.mitre_mapper import MitreMapper


def test_dns_top_talkers_conn_states_and_reset() -> None:
    mon = LiveTrafficMonitor()
    mon.local_ips = {"10.1.140.21"}
    now = time.time()

    # Ingest 2 UDP DNS packets + 2 TCP HTTPS packets
    mon._ingest_parsed_packet(now, 90, 48, "10.1.140.21", "172.16.1.246", 17, 45000, 53, 8, 0, None)
    mon._ingest_parsed_packet(now + 0.01, 140, 98, "172.16.1.246", "10.1.140.21", 17, 53, 45000, 8, 0, None)
    mon._ingest_parsed_packet(now + 0.02, 74, 0, "10.1.140.21", "142.250.1.1", 6, 51000, 443, 20, 0x02, 64240)
    mon._ingest_parsed_packet(now + 0.03, 74, 0, "142.250.1.1", "10.1.140.21", 6, 443, 51000, 20, 0x12, 65535)

    snap = mon.snapshot()
    obs = snap["observed"]
    assert obs["total_packets"] == 4
    assert obs["dns_packets"] == 2
    assert obs["connection_states"]["established"] == 1
    assert any(x["ip"] == "10.1.140.21" for x in obs["top_source_ips"])
    assert any(x["port"] == 53 for x in obs["top_destination_ports"])

    # Reset clears everything cleanly and logs reset event
    after = mon.reset()
    assert after["observed"]["total_packets"] == 0
    assert after["observed"]["dns_packets"] == 0
    assert after["observed"]["top_source_ips"] == []
    assert after["observed"]["top_destination_ports"] == []
    assert any("reset" in l["message"].lower() for l in mon.get_logs(10))


def test_syn_anomaly_and_abnormal_volume_rules() -> None:
    cfg = RuleConfig(
        syn_anomaly_min_attempts=6,
        syn_anomaly_unanswered_ratio=0.75,
        syn_timeout_s=2.0,
        abnormal_bytes_per_sec_threshold=500_000,
    )
    eng = SuspiciousActivityRuleEngine(config=cfg, local_ips={"10.1.140.21"})
    t0 = 60000.0
    for i in range(6):
        eng.observe_packet(t0 + i * 0.1, "10.153.251.235", "10.1.140.21", 8080 + i, 6, 0x02, f"halfopen-{i}")

    eng.evaluate_syn_anomalies(now=t0 + 4.0)
    eng.evaluate_volume_tick(ts=t0 + 4.0, bytes_per_sec=1_200_000, packets_per_sec=900)
    snap = eng.snapshot(now=t0 + 4.0, rolling_window_s=60)
    cats = {a["detection_category"] for a in snap["alerts"]}
    assert "SUSPICIOUS_SYN_PATTERN" in cats
    assert "ABNORMAL_TRAFFIC_VOLUME" in cats
    # Every alert exposes destination_port key explicitly
    assert all("destination_port" in a for a in snap["alerts"])


def test_mitre_rule_mapping_evidence_grounded() -> None:
    mapper = MitreMapper()
    ps_alert = {
        "alert_id": "RB-0001",
        "detection_category": "TCP_PORT_SCAN",
        "traffic_direction": "INCOMING_TO_HOST",
        "source_ip": "10.153.251.235",
        "destination_ip": "10.153.251.176",
        "evidence": {"distinct_dst_ports": 8, "syn_attempts": 8, "refused_connections": 7, "timeout_connections": 0, "window_seconds": 30, "ports_sample": [8080, 8081, 8082, 8083, 8084, 8085, 8086, 8087]},
    }
    m = mapper.map_rule_alert(ps_alert)
    assert m is not None and m["technique_id"] == "T1046" and m["tactic"] == "Discovery"
    assert "limitations" in m and "evidence" in m

    # Weak single-port repeated DNS retry MUST NOT fabricate a MITRE technique
    weak_alert = {
        "alert_id": "RB-0002",
        "detection_category": "REPEATED_TCP_ATTEMPTS",
        "evidence": {"distinct_dst_ports": 1, "syn_attempts": 25},
    }
    assert mapper.map_rule_alert(weak_alert) is None


def test_forecast_history_validation_and_new_endpoints() -> None:
    engine = TemporalForecastEngine()
    # Start of block 0 has only 1 real minute -> must report sufficient_history=False honestly
    f0 = engine.forecast_at_window(window_index=0, protocol="cross_day")
    assert f0["sufficient_history"] is False
    assert f0["history_available_minutes"] == 1
    assert f0["is_padded"] is True
    assert "WARNING" in f0["caveat"]

    # Mid-day window has full 15 real prior minutes
    fm = engine.forecast_at_window(window_index=100, protocol="cross_day")
    assert fm["sufficient_history"] is True
    assert fm["history_available_minutes"] == 15
    assert fm["is_padded"] is False

    client = TestClient(app)
    r = client.get("/api/live/forecast-readiness")
    assert r.status_code == 200
    assert r.json()["ready_for_live_gru"] is False

    r = client.get("/api/live/mitre")
    assert r.status_code == 200
    assert "mappings" in r.json()

    r = client.get("/api/live/logs")
    assert r.status_code == 200
    assert "logs" in r.json()

    r = client.post("/api/live/reset")
    assert r.status_code == 200
    assert r.json()["observed"]["total_packets"] == 0

