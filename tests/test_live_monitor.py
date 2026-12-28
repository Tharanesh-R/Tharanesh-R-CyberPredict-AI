"""Deterministic unit & integration tests for live monitoring & rule-based detection.

All rule/metric tests run without root privileges using synthetic packet fixtures.
"""
from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from backend.live.detector import LiveFlowDetector
from backend.live.flow_tracker import FlowTracker
from backend.live.interfaces import check_capture_backend, discover_interfaces
from backend.live.monitor import LiveTrafficMonitor, _parse_tshark_line
from backend.live.rules import RuleConfig, SuspiciousActivityRuleEngine
from backend.main import app


def test_interface_and_tshark_discovery() -> None:
    ifaces = discover_interfaces()
    assert len(ifaces) >= 1
    assert any(i["name"] == "lo" for i in ifaces)
    cap = check_capture_backend()
    assert cap["available"] is True
    assert cap["backend"] == "tshark"


def test_flow_tracker_78_feature_compatibility_and_ood() -> None:
    detector = LiveFlowDetector()
    tracker = FlowTracker()

    # Single packet flow MUST stay UNCLASSIFIED (never Normal!)
    fs_single = tracker.ingest_packet(
        ts=100.0, src_ip="10.0.0.2", dst_ip="1.1.1.1",
        src_port=50000, dst_port=443, proto=6,
        payload_len=0, l4_hdr_len=40, tcp_flags=0x02, tcp_win=64240,
    )
    assert not fs_single.is_classifiable()

    # Bidirectional 4-packet TCP flow becomes classifiable with exact 78 CIC-IDS2017 features
    tracker.ingest_packet(100.02, "1.1.1.1", "10.0.0.2", 443, 50000, 6, 0, 40, 0x12, 65535)
    tracker.ingest_packet(100.04, "10.0.0.2", "1.1.1.1", 50000, 443, 6, 200, 32, 0x18, 63)
    tracker.ingest_packet(100.08, "1.1.1.1", "10.0.0.2", 443, 50000, 6, 900, 32, 0x18, 1024)
    assert fs_single.is_classifiable()
    assert "SYN" in fs_single.tcp_flags_summary and "ACK" in fs_single.tcp_flags_summary

    feats = fs_single.to_cicids_features()
    assert set(detector.feature_cols) == set(feats.keys())
    assert len(feats) == 78

    preds = detector.predict_batch([feats])
    assert len(preds) == 1
    assert preds[0]["classification"] in ("NORMAL", "ATTACK")
    assert 0.0 <= preds[0]["attack_probability"] <= 1.0
    assert isinstance(preds[0]["ood_flag"], bool)


def test_parse_tshark_line_icmp_tcp_and_malformed() -> None:
    tcp_line = "1797784429.75\t74\t60\t20\t10.153.251.176\t\t172.217.116.4\t\t6\t\t34206\t443\t\t\t0x0002\t40\t64240\n"
    p = _parse_tshark_line(tcp_line)
    assert p is not None
    assert p[5] == 6 and p[6] == 34206 and p[7] == 443 and p[9] == 0x02 and p[10] == 64240

    icmp_line = "1797784429.80\t98\t84\t20\t10.153.251.176\t\t8.8.8.8\t\t1\t\t\t\t\t\t\t\t\n"
    p2 = _parse_tshark_line(icmp_line)
    assert p2 is not None and p2[5] == 1

    assert _parse_tshark_line("bad\tline") is None
    assert _parse_tshark_line("0\t74\t60\t20\t1.1.1.1\t\t2.2.2.2\t\t6\t\t1\t2\t\t\t0x02\t20\t1024\n") is None


def test_rule_engine_tcp_port_scan_and_deduplication() -> None:
    cfg = RuleConfig(port_scan_min_ports=5, port_scan_window_s=30.0, min_conn_attempts=5)
    engine = SuspiciousActivityRuleEngine(config=cfg)
    t0 = 1000.0

    # First 4 ports: below threshold -> no alert yet
    for i, dport in enumerate([8080, 8081, 8082, 8083]):
        flagged = engine.observe_packet(
            ts=t0 + i * 0.2,
            src_ip="10.153.251.55",
            dst_ip="10.153.251.176",
            dst_port=dport,
            proto=6,
            tcp_flags=0x02,  # SYN only
            flow_id=f"10.153.251.55:{40000+i}->10.153.251.176:{dport}/6",
        )
        assert flagged == []

    # 5th distinct port triggers TCP_PORT_SCAN and flags all 5 unique flows once
    flagged5 = engine.observe_packet(
        ts=t0 + 1.0,
        src_ip="10.153.251.55",
        dst_ip="10.153.251.176",
        dst_port=8084,
        proto=6,
        tcp_flags=0x02,
        flow_id="10.153.251.55:40004->10.153.251.176:8084/6",
    )
    assert len(flagged5) == 5

    # Re-observing the SAME flow ID must NOT double-count it
    flagged_dup = engine.observe_packet(
        ts=t0 + 1.2,
        src_ip="10.153.251.55",
        dst_ip="10.153.251.176",
        dst_port=8084,
        proto=6,
        tcp_flags=0x02,
        flow_id="10.153.251.55:40004->10.153.251.176:8084/6",
    )
    assert flagged_dup == []

    snap = engine.snapshot(now=t0 + 2.0, rolling_window_s=60)
    assert snap["method"] == "RULE_BASED"
    assert snap["active_alert_count"] == 1
    assert snap["rolling_suspicious_flow_count"] == 5
    alert = snap["alerts"][0]
    assert alert["detection_method"] == "RULE_BASED"
    assert alert["detection_category"] == "TCP_PORT_SCAN"
    assert alert["distinct_dst_ports"] == 5
    assert alert["source_ip"] == "10.153.251.55"
    assert alert["destination_ip"] == "10.153.251.176"
    assert alert["status"] == "SUSPICIOUS_ACTIVITY"


def test_rule_engine_repeated_attempts_and_rst_burst() -> None:
    cfg = RuleConfig(
        port_scan_min_ports=5,
        repeated_attempt_threshold=4,
        failed_conn_rst_threshold=3,
        port_scan_window_s=30.0,
    )
    engine = SuspiciousActivityRuleEngine(config=cfg)
    t0 = 2000.0
    for i in range(4):
        engine.observe_packet(
            ts=t0 + i * 0.2,
            src_ip="10.153.251.55",
            dst_ip="10.153.251.176",
            dst_port=8080,
            proto=6,
            tcp_flags=0x02,
            flow_id=f"10.153.251.55:{41000+i}->10.153.251.176:8080/6",
        )
    for i in range(3):
        engine.observe_packet(
            ts=t0 + 1.0 + i * 0.1,
            src_ip="10.153.251.176",
            dst_ip="10.153.251.55",
            dst_port=41000 + i,
            proto=6,
            tcp_flags=0x14,  # RST+ACK
            flow_id=f"10.153.251.55:{41000+i}->10.153.251.176:8080/6",
        )

    snap = engine.snapshot(now=t0 + 2.0, rolling_window_s=60)
    cats = {a["detection_category"] for a in snap["alerts"]}
    assert "REPEATED_TCP_ATTEMPTS" in cats
    assert "FAILED_CONNECTION_BURST" in cats


def test_monitor_unique_flow_rates_and_separate_ai_ratio() -> None:
    """Verify exact suspicious activity rate vs AI attack ratio with zero double-counting."""
    mon = LiveTrafficMonitor(rule_config=RuleConfig(port_scan_min_ports=5, min_conn_attempts=5, port_scan_window_s=30.0))
    mon.local_ips = {"10.153.251.176"}
    now = time.time()

    # Simulate 2 normal flows already scored by AI (never flagged by rules)
    mon._upsert_ledger("normal-1", now, ai_status="NORMAL", ood_flag=False)
    mon._upsert_ledger("normal-2", now, ai_status="NORMAL", ood_flag=False)
    # Simulate 1 unclassified ICMP flow (MUST NOT be counted as Normal!)
    mon._upsert_ledger("icmp-1", now, ai_status="UNSUPPORTED", ood_flag=False)

    # Simulate controlled TCP port scan from Android (6 distinct ports) -> RULE_BASED suspicious
    for i, dport in enumerate([8080, 8081, 8082, 8083, 8084, 8085]):
        mon._ingest_parsed_packet(
            ts=now + i * 0.05,
            frame_len=60,
            payload_len=0,
            src_ip="10.153.251.55",
            dst_ip="10.153.251.176",
            proto=6,
            sport=45000 + i,
            dport=dport,
            l4_hdr=20,
            tcp_flags=0x02,
            tcp_win=64240,
        )

    # One of the scanned flows is later scored by AI as NORMAL — rule flag MUST persist, no double-count!
    fid_port0 = "10.153.251.55:45000->10.153.251.176:8080/6"
    mon._upsert_ledger(fid_port0, now + 0.5, ai_status="NORMAL", ood_flag=False)

    snap = mon.snapshot()
    sm = snap["suspicious_metrics"]["rolling"]
    ai = snap["ai_classification"]["rolling"]
    rd = snap["rule_detection"]

    # Combined unique flows: 2 normal + 6 rule-flagged suspicious = 8 classified; 1 unclassified ICMP
    assert sm["normal_flows"] == 2
    assert sm["suspicious_flows"] == 6
    assert sm["classified_flows"] == 8
    assert sm["unclassified_flows"] == 1
    assert sm["suspicious_activity_rate_pct"] == 75.0  # 6 / 8 * 100

    # AI-only metrics: 3 AI-scored flows (normal-1, normal-2, fid_port0), 0 AI attacks -> 0.0%
    assert ai["ai_classified_flows"] == 3
    assert ai["ai_normal_flows"] == 3
    assert ai["ai_attack_flows"] == 0
    assert ai["ai_attack_ratio_pct"] == 0.0

    # Rule engine: exactly 6 unique suspicious flows and 1 TCP_PORT_SCAN alert
    assert rd["rolling_suspicious_flow_count"] == 6
    assert rd["active_alert_count"] == 1
    assert rd["alerts"][0]["detection_category"] == "TCP_PORT_SCAN"


def test_monitor_invalid_interface_raises() -> None:
    mon = LiveTrafficMonitor()
    with pytest.raises(ValueError):
        mon.start(interface="nonexistent_iface_99")


def test_live_api_and_websocket_endpoints() -> None:
    client = TestClient(app)
    r = client.get("/api/live/interfaces")
    assert r.status_code == 200
    assert r.json()["capture_backend"]["available"] is True

    r = client.get("/api/live/status")
    assert r.status_code == 200
    body = r.json()
    assert "observed" in body
    assert "ai_classification" in body
    assert "rule_detection" in body
    assert "suspicious_metrics" in body

    r = client.get("/api/live/alerts")
    assert r.status_code == 200
    assert r.json()["method"] == "RULE_BASED"

    r = client.get("/api/live/rules")
    assert r.status_code == 200
    assert r.json()["config"]["port_scan_min_ports"] == 5

    r = client.post("/api/live/start", json={"interface": "nonexistent_iface_99"})
    assert r.status_code == 400

    with client.websocket_connect("/api/live/ws") as ws:
        msg = ws.receive_json()
        assert "observed" in msg
        assert "ai_classification" in msg
        assert "rule_detection" in msg
        assert "suspicious_metrics" in msg


def test_real_wlan0_capture_smoke() -> None:
    """Verify real authorised tshark capture on Kali Linux active Wi-Fi or loopback."""
    ifaces = discover_interfaces()
    active = next((i["name"] for i in ifaces if i["is_up"] and i["kind"] == "wifi"), None)
    if active is None:
        return  # skip gracefully if no active Wi-Fi

    mon = LiveTrafficMonitor()
    mon.start(interface=active, rolling_window_s=60)
    try:
        time.sleep(3.5)
        snap = mon.snapshot()
        assert snap["running"] is True, f"Capture stopped unexpectedly: {snap['last_error']}"
        assert snap["interface"] == active
        assert len(snap["timeseries"]) >= 2
        assert snap["last_error"] is None
        assert snap["model_compatibility"]["expected_features"] == 78
    finally:
        stopped = mon.stop()
        assert stopped["running"] is False


def test_mobile_modes_normal_portscan_burst_and_decay() -> None:
    """Verify Mode A (0 alerts), Mode B (port scan), Mode C (burst), and historical decay."""
    from scripts.termux_traffic_generator import validate_target

    # Safety guardrail refuses third-party public IPs
    assert validate_target("10.153.251.176") == "10.153.251.176"
    assert validate_target("127.0.0.1") == "127.0.0.1"
    with pytest.raises(ValueError):
        validate_target("8.8.8.8")

    # Mode A: Normal HTTP traffic (6 gentle requests to :8080) -> ZERO rule alerts
    mon = LiveTrafficMonitor()
    mon.local_ips = {"10.153.251.176"}
    t0 = 5000.0
    for i in range(6):
        mon._ingest_parsed_packet(
            ts=t0 + i * 2.5,
            frame_len=74,
            payload_len=0,
            src_ip="10.153.251.88",
            dst_ip="10.153.251.176",
            proto=6,
            sport=50000 + i,
            dport=8080,
            l4_hdr=20,
            tcp_flags=0x02,
            tcp_win=64240,
        )
    # Also simulate unrelated LAN broadcast chatter (must be counted separately!)
    mon._ingest_parsed_packet(
        ts=t0 + 1.0,
        frame_len=120,
        payload_len=92,
        src_ip="10.153.251.99",
        dst_ip="224.0.0.251",
        proto=17,
        sport=5353,
        dport=5353,
        l4_hdr=8,
        tcp_flags=0,
        tcp_win=None,
    )
    assert mon._rules.snapshot(now=t0 + 15.0, rolling_window_s=60)["active_alert_count"] == 0
    assert mon.total_incoming_host_packets == 6
    assert mon.total_unrelated_lan_packets == 1

    # Mode B: TCP Port Scan (6 distinct ports) -> TCP_PORT_SCAN alert with evidence
    t1 = 5030.0
    for i, dport in enumerate([8080, 8081, 8082, 8083, 8084, 8085]):
        mon._ingest_parsed_packet(
            ts=t1 + i * 0.25,
            frame_len=60,
            payload_len=0,
            src_ip="10.153.251.88",
            dst_ip="10.153.251.176",
            proto=6,
            sport=51000 + i,
            dport=dport,
            l4_hdr=20,
            tcp_flags=0x02,
            tcp_win=64240,
        )
    rs1 = mon._rules.snapshot(now=t1 + 2.0, rolling_window_s=60)
    assert any(a["detection_category"] == "TCP_PORT_SCAN" and a["active"] for a in rs1["alerts"])
    ps_alert = next(a for a in rs1["alerts"] if a["detection_category"] == "TCP_PORT_SCAN")
    assert ps_alert["evidence"]["distinct_dst_ports"] == 6
    assert ps_alert["detection_method"] == "RULE_BASED"

    # Mode C: Connection Burst (14 connections to :8080) -> REPEATED_TCP_ATTEMPTS alert
    t2 = 5090.0
    for i in range(14):
        mon._ingest_parsed_packet(
            ts=t2 + i * 0.25,
            frame_len=60,
            payload_len=0,
            src_ip="10.153.251.88",
            dst_ip="10.153.251.176",
            proto=6,
            sport=52000 + i,
            dport=8080,
            l4_hdr=20,
            tcp_flags=0x02,
            tcp_win=64240,
        )
    rs2 = mon._rules.snapshot(now=t2 + 5.0, rolling_window_s=30)
    assert any(a["detection_category"] == "REPEATED_TCP_ATTEMPTS" and a["active"] for a in rs2["alerts"])

    # Natural decay after rolling window expires: active drops to 0, historical alerts remain!
    rs_decayed = mon._rules.snapshot(now=t2 + 120.0, rolling_window_s=30)
    assert rs_decayed["active_alert_count"] == 0
    assert rs_decayed["cumulative_alert_count"] >= 2
    assert all(a["lifecycle"] == "HISTORICAL" and not a["active"] for a in rs_decayed["alerts"])


def test_syn_synack_rst_distinction_and_ongoing_scan_dedup() -> None:
    """Verify ongoing scan updates ONE alert and tracks SYN / SYN+ACK / RST separately."""
    cfg = RuleConfig(port_scan_min_ports=5, port_scan_window_s=30.0, alert_cooldown_s=30.0)
    eng = SuspiciousActivityRuleEngine(config=cfg)
    t0 = 9000.0
    for i, dport in enumerate([22, 80, 443, 8080, 8443, 3306]):
        eng.observe_packet(t0 + i * 3.0, "10.153.251.235", "10.153.251.176", dport, 6, 0x02, f"syn-{i}")
        if dport in (80, 8080):
            # Target answered SYN+ACK (open port)
            eng.observe_packet(t0 + i * 3.0 + 0.05, "10.153.251.176", "10.153.251.235", 50000 + i, 6, 0x12, f"syn-{i}")
        else:
            # Target answered RST+ACK (closed port)
            eng.observe_packet(t0 + i * 3.0 + 0.05, "10.153.251.176", "10.153.251.235", 50000 + i, 6, 0x14, f"syn-{i}")

    snap = eng.snapshot(now=t0 + 20.0, rolling_window_s=60)
    ps_alerts = [a for a in snap["alerts"] if a["detection_category"] == "TCP_PORT_SCAN"]
    # Single ongoing scan spanning 18s MUST NOT spawn duplicate TCP_PORT_SCAN alerts!
    assert len(ps_alerts) == 1
    ev = ps_alerts[0]["evidence"]
    assert ev["distinct_dst_ports"] == 6
    assert ev["syn_attempts"] == 6
    assert ev["successful_connections"] == 2
    assert ev["rejected_connections"] == 4


def test_detector_rejects_missing_model_features() -> None:
    """Missing features must raise ValueError — never fill fabricated defaults."""
    det = LiveFlowDetector()
    incomplete = {"Destination Port": 443.0, "Protocol": 6.0}
    with pytest.raises(ValueError, match="Missing"):
        det.predict_batch([incomplete])


def test_zero_traffic_dashboard_state_and_separate_categories() -> None:
    """Idle monitor reports exact zeros / None ratios and zero stale rates."""
    mon = LiveTrafficMonitor()
    snap = mon.snapshot()
    assert snap["running"] is False
    assert snap["observed"]["download_mbps"] == 0.0
    assert snap["observed"]["upload_mbps"] == 0.0
    assert snap["observed"]["bytes_per_sec"] == 0
    assert snap["observed"]["packets_per_sec"] == 0
    assert snap["observed"]["active_flows"] == 0
    assert snap["observed"]["total_packets"] == 0
    assert snap["suspicious_metrics"]["rolling"]["classified_flows"] == 0
    assert snap["suspicious_metrics"]["rolling"]["suspicious_activity_rate_pct"] is None
    assert snap["ai_classification"]["rolling"]["ai_attack_ratio_pct"] is None
    assert snap["rule_detection"]["category_counts"] == {}
    assert snap["ai_classification"]["cumulative"]["attack_categories"] == {}
    assert snap["alerts"] == []


def test_normal_browser_https_dns_and_benign_rst_no_false_positives() -> None:
    """Normal campus Wi-Fi browser/IDE HTTPS, DNS, SYN retries & keep-alive RSTs -> 0 alerts."""
    eng = SuspiciousActivityRuleEngine(local_ips={"10.1.140.21"})
    t0 = 10000.0

    # 35 outbound HTTPS (443) flows across 15 public CDNs with SYN+ACK and keep-alive RST teardowns
    for i in range(35):
        dst = f"172.217.10.{i % 15 + 1}"
        fid = f"10.1.140.21:{50000 + i}->{dst}:443/6"
        eng.observe_packet(t0 + i * 0.4, "10.1.140.21", dst, 443, 6, 0x02, fid)        # SYN
        eng.observe_packet(t0 + i * 0.4 + 0.02, "10.1.140.21", dst, 443, 6, 0x02, fid) # SYN retry (must dedup!)
        eng.observe_packet(t0 + i * 0.4 + 0.05, dst, "10.1.140.21", 50000 + i, 6, 0x12, fid) # SYN+ACK
        if i % 3 == 0:
            # Benign RST teardown after handshake succeeded
            eng.observe_packet(t0 + i * 0.4 + 0.5, "10.1.140.21", dst, 443, 6, 0x14, fid)

    # 12 mid-stream RSTs with no prior SYN (pre-existing sockets)
    for i in range(12):
        fid = f"10.1.140.21:{60000 + i}->40.104.134.146:443/6"
        eng.observe_packet(t0 + 2.0 + i * 0.2, "10.1.140.21", "40.104.134.146", 443, 6, 0x14, fid)

    # 15 DNS queries (TCP/53 + UDP/53)
    for i in range(10):
        fid_t = f"10.1.140.21:{41000 + i}->172.16.1.247:53/6"
        eng.observe_packet(t0 + 1.0 + i * 0.5, "10.1.140.21", "172.16.1.247", 53, 6, 0x02, fid_t)
        eng.observe_packet(t0 + 1.0 + i * 0.5 + 0.01, "172.16.1.247", "10.1.140.21", 41000 + i, 6, 0x12, fid_t)
    for i in range(5):
        fid_u = f"10.1.140.21:{42000 + i}->172.16.1.247:53/17"
        eng.observe_packet(t0 + 1.0 + i * 0.5, "10.1.140.21", "172.16.1.247", 53, 17, 0, fid_u)

    snap = eng.snapshot(now=t0 + 18.0, rolling_window_s=60)
    assert snap["active_alert_count"] == 0, f"Unexpected false positives: {snap['alerts']}"
    assert snap["cumulative_alert_count"] == 0
    assert snap["diagnostics"]["syn_retransmits_deduplicated"] == 35
    assert snap["diagnostics"]["reset_after_open_ignored"] == 12
    assert snap["diagnostics"]["midstream_rst_ignored"] == 12


def test_refused_connections_and_alert_resolution_lifecycle() -> None:
    """True refused connections (SYN -> RST w/o SYN+ACK) trigger alert then transition ACTIVE -> RESOLVED -> HISTORICAL."""
    eng = SuspiciousActivityRuleEngine(
        config=RuleConfig(port_scan_window_s=30.0, failed_conn_rst_threshold=5),
        local_ips={"10.153.251.176"},
    )
    t0 = 20000.0
    for i in range(5):
        fid = f"10.153.251.235:{51000 + i}->10.153.251.176:808{i}/6"
        eng.observe_packet(t0 + i * 0.3, "10.153.251.235", "10.153.251.176", 8080 + i, 6, 0x02, fid)
        eng.observe_packet(t0 + i * 0.3 + 0.02, "10.153.251.176", "10.153.251.235", 51000 + i, 6, 0x14, fid)

    s_act = eng.snapshot(now=t0 + 5.0, rolling_window_s=60)
    assert s_act["active_alert_count"] >= 1
    ps = next(a for a in s_act["alerts"] if a["detection_category"] == "TCP_PORT_SCAN")
    fb = next(a for a in s_act["alerts"] if a["detection_category"] == "FAILED_CONNECTION_BURST")
    assert ps["lifecycle"] == "ACTIVE"
    assert ps["traffic_direction"] == "INCOMING_TO_HOST"
    assert fb["evidence"]["refused_connections"] == 5

    # After active window (30s) but still inside rolling window (60s) -> RESOLVED
    eng.prune(now=t0 + 40.0)
    s_res = eng.snapshot(now=t0 + 40.0, rolling_window_s=60)
    assert s_res["active_alert_count"] == 0
    assert s_res["resolved_alert_count"] >= 2
    assert all(a["lifecycle"] == "RESOLVED" and a["resolved_at"] is not None for a in s_res["alerts"])

    # After rolling window (60s) -> HISTORICAL (preserved, never deleted)
    s_hist = eng.snapshot(now=t0 + 120.0, rolling_window_s=60)
    assert s_hist["active_alert_count"] == 0
    assert s_hist["resolved_alert_count"] == 0
    assert s_hist["cumulative_alert_count"] >= 2
    assert all(a["lifecycle"] == "HISTORICAL" for a in s_hist["alerts"])


def test_high_conn_frequency_dedup_multi_port_scope() -> None:
    """25+ connections across non-standard ports emit ONE deduplicated MULTI_PORT_FREQUENCY_BURST alert."""
    eng = SuspiciousActivityRuleEngine(
        config=RuleConfig(high_freq_conn_threshold=25, high_freq_min_distinct_ports=5, port_scan_window_s=30.0),
        local_ips={"10.1.140.21"},
    )
    t0 = 30000.0
    for i in range(26):
        dst = f"10.10.1.{i % 5 + 1}"
        dport = 9000 + (i % 8)
        fid = f"10.1.140.21:{55000 + i}->{dst}:{dport}/6"
        eng.observe_packet(t0 + i * 0.2, "10.1.140.21", dst, dport, 6, 0x02, fid)

    snap = eng.snapshot(now=t0 + 6.0, rolling_window_s=60)
    hf_alerts = [a for a in snap["alerts"] if a["detection_category"] == "HIGH_CONNECTION_FREQUENCY"]
    assert len(hf_alerts) == 1
    assert hf_alerts[0]["pattern_subtype"] == "MULTI_PORT_FREQUENCY_BURST"
    assert hf_alerts[0]["evidence"]["distinct_dst_ips"] == 5
    assert hf_alerts[0]["evidence"]["distinct_dst_ports"] == 8


def test_configured_dns_tcp_healthy_vs_suspicious_and_no_whitelist() -> None:
    """Healthy TCP/53 to configured DNS raises threshold (80); unknown IP or refused TCP/53 still alerts at 25."""
    dns_ip = "172.16.1.246"
    eng = SuspiciousActivityRuleEngine(
        local_ips={"10.1.140.21"},
        configured_dns_servers={dns_ip},
    )
    t0 = 40000.0

    # 1) 50 healthy open DNS-over-TCP flows (SYN + SYN+ACK, 0 RST) to configured DNS -> 0 alerts
    for i in range(50):
        fid = f"10.1.140.21:{40000 + i}->{dns_ip}:53/6"
        eng.observe_packet(t0 + i * 0.2, "10.1.140.21", dns_ip, 53, 6, 0x02, fid)
        eng.observe_packet(t0 + i * 0.2 + 0.01, dns_ip, "10.1.140.21", 40000 + i, 6, 0x12, fid)
    assert eng.snapshot(now=t0 + 12.0, rolling_window_s=60)["active_alert_count"] == 0

    # 2) Extreme 85 healthy DNS-over-TCP flows to configured DNS -> triggers SINGLE REPEATED_TCP_ATTEMPTS (NO overlapping HIGH_FREQ!)
    for i in range(50, 85):
        fid = f"10.1.140.21:{40000 + i}->{dns_ip}:53/6"
        eng.observe_packet(t0 + i * 0.2, "10.1.140.21", dns_ip, 53, 6, 0x02, fid)
        eng.observe_packet(t0 + i * 0.2 + 0.01, dns_ip, "10.1.140.21", 40000 + i, 6, 0x12, fid)
    snap_vol = eng.snapshot(now=t0 + 18.0, rolling_window_s=60)
    cats_vol = [a["detection_category"] for a in snap_vol["alerts"] if a["active"]]
    assert cats_vol == ["REPEATED_TCP_ATTEMPTS"]
    assert snap_vol["alerts"][0]["pattern_subtype"] == "CONFIGURED_DNS_TCP_VOLUME_BURST"

    # 3) Non-configured IP on port 53 (NOT whitelisted!) -> alerts at standard common threshold (25)
    eng2 = SuspiciousActivityRuleEngine(local_ips={"10.1.140.21"}, configured_dns_servers={dns_ip})
    for i in range(26):
        fid = f"10.1.140.21:{45000 + i}->203.0.113.53:53/6"
        eng2.observe_packet(t0 + i * 0.2, "10.1.140.21", "203.0.113.53", 53, 6, 0x02, fid)
        eng2.observe_packet(t0 + i * 0.2 + 0.01, "203.0.113.53", "10.1.140.21", 45000 + i, 6, 0x12, fid)
    s2 = eng2.snapshot(now=t0 + 6.0, rolling_window_s=60)
    assert [a["detection_category"] for a in s2["alerts"] if a["active"]] == ["REPEATED_TCP_ATTEMPTS"]

    # 4) Configured DNS IP with REFUSED connections on port 53 -> still triggers FAILED_CONNECTION_BURST!
    eng3 = SuspiciousActivityRuleEngine(local_ips={"10.1.140.21"}, configured_dns_servers={dns_ip})
    for i in range(6):
        fid = f"10.1.140.21:{46000 + i}->{dns_ip}:53/6"
        eng3.observe_packet(t0 + i * 0.2, "10.1.140.21", dns_ip, 53, 6, 0x02, fid)
        eng3.observe_packet(t0 + i * 0.2 + 0.01, dns_ip, "10.1.140.21", 46000 + i, 6, 0x14, fid)
    s3 = eng3.snapshot(now=t0 + 2.0, rolling_window_s=60)
    assert any(a["detection_category"] == "FAILED_CONNECTION_BURST" for a in s3["alerts"])


def test_single_flow_multi_rule_counted_once_in_suspicious_rate() -> None:
    """When the same flow triggers multiple rules, suspicious rate counts it ONCE."""
    mon = LiveTrafficMonitor(
        rule_config=RuleConfig(
            port_scan_min_ports=5,
            min_conn_attempts=5,
            repeated_attempt_threshold=5,
            high_freq_conn_threshold=5,
            high_freq_min_distinct_ports=5,
            failed_conn_rst_threshold=4,
            port_scan_window_s=30.0,
        )
    )
    mon.local_ips = {"10.153.251.176"}
    now = time.time()

    # 4 normal AI flows
    for i in range(4):
        mon._upsert_ledger(f"norm-{i}", now, ai_status="NORMAL")

    # 6 scan flows hitting 6 non-standard ports (triggers TCP_PORT_SCAN + HIGH_CONNECTION_FREQUENCY + FAILED_CONNECTION_BURST!)
    for i in range(6):
        sport = 55000 + i
        dport = 8080 + i
        mon._ingest_parsed_packet(now + i * 0.1, 60, 0, "10.153.251.235", "10.153.251.176", 6, sport, dport, 20, 0x02, 64240)
        mon._ingest_parsed_packet(now + i * 0.1 + 0.01, 60, 0, "10.153.251.176", "10.153.251.235", 6, dport, sport, 20, 0x14, 0)

    snap = mon.snapshot()
    sm = snap["suspicious_metrics"]["rolling"]
    rd = snap["rule_detection"]
    assert rd["active_alert_count"] >= 2
    # Must count EXACTLY 6 unique suspicious flows (NOT 6 * number_of_rules!)
    assert sm["suspicious_flows"] == 6
    assert sm["rule_suspicious_flows"] == 6
    assert sm["normal_flows"] == 4
    assert sm["classified_flows"] == 10
    assert sm["suspicious_activity_rate_pct"] == 60.0
    assert snap["ai_classification"]["rolling"]["ai_attack_ratio_pct"] == 0.0


def test_ui_threshold_description_matches_config_keys() -> None:
    """Verify LiveMonitorPage dynamically renders all real rule thresholds (no stale single-rule text)."""
    from pathlib import Path

    ui = Path("frontend/src/pages/LiveMonitorPage.tsx").read_text(encoding="utf-8")
    for key in (
        "port_scan_window_s",
        "port_scan_min_ports",
        "repeated_attempt_threshold",
        "common_port_repeated_threshold",
        "configured_dns_tcp_threshold",
        "high_freq_single_dst_threshold",
        "high_freq_conn_threshold",
        "high_freq_min_distinct_ports",
        "failed_conn_rst_threshold",
        "configured_dns_servers",
    ):
        assert key in ui, f"LiveMonitorPage missing threshold key: {key}"
