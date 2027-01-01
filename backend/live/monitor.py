"""Asynchronous real-time packet metadata capture, AI scoring & rule-based alerting.

Strictly separates three evidence layers:
  1. Observed traffic statistics (live packet metadata headers — NO payloads stored)
  2. AI model predictions (existing trained CIC-IDS2017 models & exact 78-feature schema)
  3. Rule-based suspicious activity detection (TCP port scans, repeated/failed attempts)

All unique flows are keyed by canonical 5-tuple `flow_id` so no flow is ever
double-counted across re-classifications or updates, and unclassified traffic
is never silently counted as Normal.
"""
from __future__ import annotations

import collections
import ipaddress
import logging
import os
import signal
import subprocess
import threading
import time
from datetime import datetime, timezone
from typing import Any

from backend.app.config import DEFAULT_AUTHORIZED_LAB_IPS, DEFAULT_MONITOR_INTERFACE
from backend.live.anomaly import IsolationForestAnomalyStub
from backend.live.detector import LiveFlowDetector
from backend.live.flow_tracker import FlowState, FlowTracker
from backend.live.interfaces import (
    check_capture_backend,
    discover_interfaces,
    discover_system_dns_servers,
    get_interface_info,
    get_interface_ips,
    validate_interface_name,
)
from backend.live.rules import RuleConfig, SuspiciousActivityRuleEngine

logger = logging.getLogger(__name__)

PROTO_NAME = {
    1: "ICMP",
    6: "TCP",
    17: "UDP",
    58: "ICMPv6",
}

TSHARK_FIELDS = [
    "frame.time_epoch",
    "frame.len",
    "ip.len",
    "ip.hdr_len",
    "ip.src",
    "ipv6.src",
    "ip.dst",
    "ipv6.dst",
    "ip.proto",
    "ipv6.nxt",
    "tcp.srcport",
    "tcp.dstport",
    "udp.srcport",
    "udp.dstport",
    "tcp.flags",
    "tcp.hdr_len",
    "tcp.window_size_value",
]


def _safe_int(s: str, default: int = 0) -> int:
    if not s:
        return default
    try:
        return int(s, 16) if s.startswith(("0x", "0X")) else int(s)
    except ValueError:
        return default


def _safe_float(s: str, default: float = 0.0) -> float:
    if not s:
        return default
    try:
        return float(s)
    except ValueError:
        return default


def _pct(num: int, den: int) -> float | None:
    if den <= 0:
        return None
    return round((num / den) * 100.0, 2)


def _parse_tshark_line(line: str) -> tuple[float, int, int, str, str, int, int, int, int, int, int | None] | None:
    """Parse one tab-delimited tshark metadata line into normalized packet fields."""
    parts = line.rstrip("\r\n").split("\t")
    if len(parts) < 17:
        return None
    ts = _safe_float(parts[0])
    if ts <= 0:
        return None
    frame_len = _safe_int(parts[1])
    ip_len = _safe_int(parts[2])
    ip_hdr = _safe_int(parts[3], 20)
    src_ip = parts[4] or parts[5]
    dst_ip = parts[6] or parts[7]
    if not src_ip or not dst_ip:
        return None
    proto = _safe_int(parts[8] or parts[9])
    if proto == 6:
        sport = _safe_int(parts[10])
        dport = _safe_int(parts[11])
        tcp_flags = _safe_int(parts[14])
        l4_hdr = _safe_int(parts[15], 20)
        tcp_win = _safe_int(parts[16], -1)
        win_opt = tcp_win if tcp_win >= 0 else None
    elif proto == 17:
        sport = _safe_int(parts[12])
        dport = _safe_int(parts[13])
        tcp_flags = 0
        l4_hdr = 8
        win_opt = None
    else:
        sport = 0
        dport = 0
        tcp_flags = 0
        l4_hdr = 0
        win_opt = None

    # Compute L4 payload length cleanly without storing payload bytes
    if ip_len > 0:
        payload_len = max(ip_len - ip_hdr - l4_hdr, 0)
    else:
        payload_len = max(frame_len - 14 - ip_hdr - l4_hdr, 0)
    return ts, frame_len, payload_len, src_ip, dst_ip, proto, sport, dport, l4_hdr, tcp_flags, win_opt


WIFI_VISIBILITY_NOTE = (
    "Wi-Fi packet visibility depends on the wireless driver and AP configuration. "
    "In standard managed mode (non-monitor) or with AP client isolation enabled, "
    "TShark captures traffic addressed to/from this Kali host plus broadcast/multicast frames "
    "— not unicast traffic between other devices on the same Wi-Fi network."
)


def validate_lab_ip(ip_str: str) -> str:
    """Validate that an IP address is strictly private (RFC1918) or loopback."""
    cleaned = ip_str.strip()
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError as exc:
        raise ValueError(f"Invalid IP address: {ip_str!r}") from exc
    if not (addr.is_private or addr.is_loopback):
        raise ValueError(
            f"Refusing non-lab/public IP {cleaned!r}. Only private RFC1918 or loopback lab IPs are allowed."
        )
    if addr.is_multicast or addr.is_unspecified or addr.is_reserved:
        raise ValueError(f"Disallowed special-use IP address: {cleaned!r}")
    return str(addr)


class LiveTrafficMonitor:
    """Thread-managed live capture, flow tracking, AI scoring, and rule-based alerting."""

    def __init__(self, rule_config: RuleConfig | None = None) -> None:
        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._tick_thread: threading.Thread | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=20)
        self.malformed_lines_skipped: int = 0
        self.capture_exit_code: int | None = None
        self.inference_errors: int = 0
        self._detector: LiveFlowDetector | None = None
        self._anomaly_detector = IsolationForestAnomalyStub()
        # Optional platform services wired by backend/api/platform_routes.py
        self._store: Any = None
        self._unknown_detector: Any = None
        self._correlator: Any = None
        self._drift_monitor: Any = None
        self._data_collector: Any = None
        self._last_drift_eval_ts: float = 0.0
        self._tracker = FlowTracker()
        self._rules = SuspiciousActivityRuleEngine(config=rule_config)

        self.running = False
        self.interface: str | None = None
        self.preferred_interface: str = DEFAULT_MONITOR_INTERFACE
        self.target_ip: str | None = None
        self.authorized_lab_ips: list[str] = self._sanitize_initial_lab_ips()
        self.local_ips: set[str] = set()
        self.rolling_window_s: int = 60
        self.started_at: float | None = None
        self.last_error: str | None = None
        self.capture_info = check_capture_backend()

        # Per-second accumulators (reset every tick)
        self._sec_rx_bytes = 0
        self._sec_tx_bytes = 0
        self._sec_incoming_host_bytes = 0
        self._sec_incoming_host_pkts = 0
        self._sec_unrelated_pkts = 0
        self._sec_pkts = 0
        self._sec_new_normal = 0
        self._sec_new_suspicious = 0

        # Cumulative session totals (observed metadata)
        self.total_rx_bytes = 0
        self.total_tx_bytes = 0
        self.total_incoming_host_bytes = 0
        self.total_incoming_host_packets = 0
        self.total_unrelated_lan_packets = 0
        self.total_packets = 0
        self.dns_packets = 0
        self.protocol_counts: collections.Counter[str] = collections.Counter()
        self.src_ip_counts: collections.Counter[str] = collections.Counter()
        self.dst_port_counts: collections.Counter[int] = collections.Counter()
        self._event_logs: collections.deque[dict[str, str]] = collections.deque(maxlen=250)
        self._last_logged_alert_seq = 0

        # Canonical per-flow ledger for ZERO double-counting:
        # flow_id -> {ts, ai_status ("NORMAL"|"ATTACK"|"UNSUPPORTED"), ai_stage, ood_flag,
        #             rule_suspicious (bool), rule_categories (list[str])}
        self._flow_ledger: dict[str, dict[str, Any]] = {}
        self._flow_ledger_order: collections.deque[str] = collections.deque()
        self._max_ledger_size = 15000

        # Exact cumulative counters kept synchronized with ledger state transitions
        self._cum_ai_normal = 0
        self._cum_ai_attack = 0
        self._cum_ai_unsupported = 0
        self._cum_ai_ood = 0
        self._cum_ai_categories: collections.Counter[str] = collections.Counter()
        self._cum_rule_suspicious = 0
        self._cum_combined_normal = 0
        self._cum_combined_suspicious = 0
        self._cum_combined_unclassified = 0

        # Recent live flow detections table (deduplicated by flow_id, newest first)
        self._recent_flows: dict[str, dict[str, Any]] = {}
        self._recent_limit = 100

        # Bounded 1-second time-series ring buffer (last 120 seconds)
        self._timeseries: collections.deque[dict[str, Any]] = collections.deque(maxlen=120)

    @staticmethod
    def _sanitize_initial_lab_ips() -> list[str]:
        out: list[str] = []
        for raw in DEFAULT_AUTHORIZED_LAB_IPS:
            try:
                v = validate_lab_ip(raw)
                if v not in out:
                    out.append(v)
            except ValueError:
                logger.warning("Ignoring invalid/public default lab IP: %r", raw)
        if "127.0.0.1" not in out:
            out.insert(0, "127.0.0.1")
        return out

    def get_lab_config(self) -> dict[str, Any]:
        with self._lock:
            return {
                "preferred_interface": self.preferred_interface,
                "active_interface": self.interface,
                "target_ip": self.target_ip,
                "rolling_window_s": self.rolling_window_s,
                "authorized_lab_ips": list(self.authorized_lab_ips),
                "wifi_visibility_note": WIFI_VISIBILITY_NOTE,
            }

    def update_lab_config(
        self,
        *,
        preferred_interface: str | None = None,
        rolling_window_s: int | None = None,
        target_ip: str | None = None,
        authorized_lab_ips: list[str] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if preferred_interface is not None:
                cleaned_iface = validate_interface_name(preferred_interface)
                valid_names = {i["name"] for i in discover_interfaces()}
                if cleaned_iface not in valid_names:
                    raise ValueError(
                        f"Interface {cleaned_iface!r} not found. Available: {sorted(valid_names)}"
                    )
                self.preferred_interface = cleaned_iface
            if rolling_window_s is not None:
                self.rolling_window_s = max(10, min(int(rolling_window_s), 600))
            if authorized_lab_ips is not None:
                validated: list[str] = []
                for raw in authorized_lab_ips:
                    v = validate_lab_ip(raw)
                    if v not in validated:
                        validated.append(v)
                if not validated:
                    raise ValueError("authorized_lab_ips must contain at least one private/loopback IP.")
                self.authorized_lab_ips = validated
            if target_ip is not None:
                cleaned = validate_lab_ip(target_ip)
                self.target_ip = cleaned
                if cleaned not in self.authorized_lab_ips:
                    self.authorized_lab_ips.append(cleaned)
            self._log_event(
                "INFO",
                "config",
                f"Updated lab config: iface={self.preferred_interface}, target_ip={self.target_ip}, window={self.rolling_window_s}s",
            )
            return self.get_lab_config()

    def update_rules(self, rule_config: RuleConfig) -> dict[str, Any]:
        with self._lock:
            self._rules.config = rule_config
            self._log_event(
                "INFO",
                "rule_engine",
                f"Updated rule thresholds: port_scan>={rule_config.port_scan_min_ports} ports/{int(rule_config.port_scan_window_s)}s, repeated>={rule_config.repeated_attempt_threshold}, rst>={rule_config.failed_conn_rst_threshold}",
            )
            return rule_config.to_dict()

    def attach_platform_services(
        self,
        *,
        store: Any = None,
        unknown_detector: Any = None,
        correlator: Any = None,
        drift_monitor: Any = None,
        data_collector: Any = None,
    ) -> None:
        """Attach persistent storage, Layer-3 unknown detector, correlator, drift & collector."""
        with self._lock:
            self._store = store
            self._unknown_detector = unknown_detector
            self._correlator = correlator
            self._drift_monitor = drift_monitor
            self._data_collector = data_collector

    def anomaly_status(self) -> dict[str, Any]:
        if self._unknown_detector is not None and getattr(self._unknown_detector, "is_ready", False):
            return self._unknown_detector.status()
        return self._anomaly_detector.status()

    def _ensure_detector(self) -> LiveFlowDetector:
        if self._detector is None:
            self._detector = LiveFlowDetector()
        return self._detector

    def _state_bucket(self, rec: dict[str, Any]) -> str:
        """Return mutually exclusive combined status bucket for one unique flow."""
        if rec["rule_suspicious"] or rec["ai_status"] == "ATTACK":
            return "SUSPICIOUS"
        if rec["ai_status"] == "NORMAL":
            return "NORMAL"
        return "UNCLASSIFIED"

    def _apply_bucket_delta(self, old_rec: dict[str, Any] | None, new_rec: dict[str, Any]) -> None:
        """Update cumulative counters atomically on ledger state transition (zero double-counting)."""
        if old_rec is not None:
            old_ai = old_rec["ai_status"]
            if old_ai == "NORMAL":
                self._cum_ai_normal -= 1
            elif old_ai == "ATTACK":
                self._cum_ai_attack -= 1
                if old_rec.get("ai_stage"):
                    self._cum_ai_categories[old_rec["ai_stage"]] -= 1
                    if self._cum_ai_categories[old_rec["ai_stage"]] <= 0:
                        del self._cum_ai_categories[old_rec["ai_stage"]]
            elif old_ai == "UNSUPPORTED":
                self._cum_ai_unsupported -= 1
            if old_rec.get("ood_flag") and old_ai in ("NORMAL", "ATTACK"):
                self._cum_ai_ood -= 1
            if old_rec.get("rule_suspicious"):
                self._cum_rule_suspicious -= 1
            ob = self._state_bucket(old_rec)
            if ob == "NORMAL":
                self._cum_combined_normal -= 1
            elif ob == "SUSPICIOUS":
                self._cum_combined_suspicious -= 1
            else:
                self._cum_combined_unclassified -= 1

        new_ai = new_rec["ai_status"]
        if new_ai == "NORMAL":
            self._cum_ai_normal += 1
        elif new_ai == "ATTACK":
            self._cum_ai_attack += 1
            if new_rec.get("ai_stage"):
                self._cum_ai_categories[new_rec["ai_stage"]] += 1
        elif new_ai == "UNSUPPORTED":
            self._cum_ai_unsupported += 1
        if new_rec.get("ood_flag") and new_ai in ("NORMAL", "ATTACK"):
            self._cum_ai_ood += 1
        if new_rec.get("rule_suspicious"):
            self._cum_rule_suspicious += 1
        nb = self._state_bucket(new_rec)
        if nb == "NORMAL":
            self._cum_combined_normal += 1
        elif nb == "SUSPICIOUS":
            self._cum_combined_suspicious += 1
        else:
            self._cum_combined_unclassified += 1

        # Track per-second unique-flow chart deltas
        old_b = self._state_bucket(old_rec) if old_rec is not None else None
        if nb == "SUSPICIOUS" and old_b != "SUSPICIOUS":
            self._sec_new_suspicious += 1
        elif nb == "NORMAL" and old_b is None:
            self._sec_new_normal += 1

    def _upsert_ledger(
        self,
        flow_id: str,
        ts: float,
        *,
        ai_status: str | None = None,
        ai_stage: str | None = None,
        ood_flag: bool | None = None,
        rule_suspicious: bool | None = None,
        rule_categories: list[str] | None = None,
    ) -> dict[str, Any]:
        """Insert or update a unique flow record in the canonical ledger."""
        existing = self._flow_ledger.get(flow_id)
        old_copy = dict(existing) if existing is not None else None

        if existing is None:
            if len(self._flow_ledger) >= self._max_ledger_size:
                while self._flow_ledger_order and len(self._flow_ledger) >= self._max_ledger_size:
                    old_fid = self._flow_ledger_order.popleft()
                    old_ev = self._flow_ledger.pop(old_fid, None)
                    if old_ev is not None:
                        # Keep cumulative totals accurate or prune only ledger reference?
                        # Here we retain cumulative counts and only bound rolling ledger memory.
                        pass
            rec: dict[str, Any] = {
                "ts": ts,
                "ai_status": "UNSUPPORTED",
                "ai_stage": None,
                "ood_flag": False,
                "rule_suspicious": False,
                "rule_categories": [],
            }
            self._flow_ledger[flow_id] = rec
            self._flow_ledger_order.append(flow_id)
        else:
            rec = existing
            rec["ts"] = max(rec["ts"], ts)

        if ai_status is not None:
            rec["ai_status"] = ai_status
        if ai_stage is not None:
            rec["ai_stage"] = ai_stage
        if ood_flag is not None:
            rec["ood_flag"] = ood_flag
        if rule_suspicious is not None:
            rec["rule_suspicious"] = bool(rec["rule_suspicious"] or rule_suspicious)
        if rule_categories is not None:
            rec["rule_categories"] = list(rule_categories)

        self._apply_bucket_delta(old_copy, rec)
        return rec

    def _upsert_recent_flow(self, flow_id: str, row: dict[str, Any]) -> None:
        if flow_id in self._recent_flows:
            self._recent_flows.pop(flow_id, None)
        self._recent_flows[flow_id] = row
        while len(self._recent_flows) > self._recent_limit:
            oldest = next(iter(self._recent_flows))
            self._recent_flows.pop(oldest, None)

    def _build_flow_row(
        self,
        fs: FlowState,
        *,
        ai_status: str,
        attack_prob: float | None,
        confidence: float | None,
        ai_stage: str | None,
        ai_stage_conf: float | None,
        ood_flag: bool,
        ood_score: float | None,
        ai_note: str | None,
    ) -> dict[str, Any]:
        combined = (
            "SUSPICIOUS"
            if (fs.last_rule_suspicious or ai_status == "ATTACK")
            else ("NORMAL" if ai_status == "NORMAL" else "UNCLASSIFIED")
        )
        feat = fs.to_cicids_features()
        supported_features = {
            "flow_duration_ms": round(feat["Flow Duration"] / 1000.0, 2),
            "fwd_packets": int(feat["Total Fwd Packets"]),
            "bwd_packets": int(feat["Total Backward Packets"]),
            "fwd_bytes": int(feat["Total Length of Fwd Packets"]),
            "bwd_bytes": int(feat["Total Length of Bwd Packets"]),
            "flow_bytes_per_s": round(feat["Flow Bytes/s"], 2),
            "flow_packets_per_s": round(feat["Flow Packets/s"], 2),
            "fwd_pkt_len_mean": round(feat["Fwd Packet Length Mean"], 2),
            "syn_flag_count": int(feat["SYN Flag Count"]),
            "rst_flag_count": int(feat["RST Flag Count"]),
            "ack_flag_count": int(feat["ACK Flag Count"]),
            "fin_flag_count": int(feat["FIN Flag Count"]),
            "init_win_bytes_fwd": int(feat["Init_Win_bytes_forward"]),
            "extracted_features": 72,
            "zero_constant_bulk_features": 6,
            "total_schema_features": 78,
        }
        return {
            "flow_id": fs.flow_id,
            "timestamp": datetime.fromtimestamp(fs.last_ts, tz=timezone.utc).isoformat(),
            "src_ip": fs.src_ip,
            "dst_ip": fs.dst_ip,
            "protocol": PROTO_NAME.get(fs.proto, f"PROTO_{fs.proto}"),
            "src_port": fs.src_port,
            "dst_port": fs.dst_port,
            "tcp_flags": fs.tcp_flags_summary,
            "packets": fs.total_pkts,
            "bytes": fs.fwd_bytes + fs.bwd_bytes,
            "supported_features": supported_features,
            # Separate combined status, AI prediction, and rule-based flag
            "classification": combined,
            "ai_prediction": ai_status,
            "attack_probability": attack_prob,
            "confidence": confidence,
            "stage": ai_stage,
            "stage_confidence": ai_stage_conf,
            "ood_flag": ood_flag,
            "ood_score": ood_score,
            "decision_threshold": fs.last_confidence_summary.get("decision_threshold") if fs.last_confidence_summary else None,
            "confidence_summary": fs.last_confidence_summary,
            "rule_suspicious": fs.last_rule_suspicious,
            "rule_categories": list(fs.last_rule_categories),
            "rule_reason": fs.last_rule_reason,
            "reason": ai_note,
        }

    def start(
        self,
        interface: str | None = None,
        rolling_window_s: int = 60,
        rule_config: RuleConfig | None = None,
        target_ip: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self.running:
                return self.snapshot()

            cap = check_capture_backend()
            self.capture_info = cap
            if not cap["available"]:
                self.last_error = "tshark is not installed or not found on PATH."
                self._log_event("ERROR", "capture", self.last_error)
                raise RuntimeError(self.last_error)
            if cap.get("permission_ok") is False:
                rem = cap.get("remediation") or ""
                self.last_error = f"{cap.get('permission_detail', 'Missing packet capture permissions.')} {rem}".strip()
                self._log_event("ERROR", "capture", self.last_error)
                raise RuntimeError(self.last_error)

            available = discover_interfaces()
            valid_names = {i["name"] for i in available}
            req_iface = validate_interface_name(interface) if interface else self.preferred_interface
            if req_iface and req_iface in valid_names:
                chosen = req_iface
            elif interface:
                raise ValueError(f"Interface {req_iface!r} not found. Available: {sorted(valid_names)}")
            else:
                if "wlan0" in valid_names and any(i["name"] == "wlan0" and i["is_up"] for i in available):
                    chosen = "wlan0"
                else:
                    up_non_lo = [i["name"] for i in available if i["is_up"] and i["kind"] in ("wifi", "ethernet")]
                    chosen = up_non_lo[0] if up_non_lo else (available[0]["name"] if available else "")
                if not chosen:
                    raise RuntimeError("No network interfaces detected.")

            chosen_meta = get_interface_info(chosen) or next((i for i in available if i["name"] == chosen), None)
            if chosen_meta is not None and not chosen_meta.get("is_up", False):
                msg = (
                    f"Interface {chosen!r} is currently {chosen_meta.get('state', 'DOWN')}. "
                    "Bring it UP or select an active interface (e.g. wlan0 or lo)."
                )
                self.last_error = msg
                self._log_event("WARNING", "capture", msg)
                raise ValueError(msg)

            # Validate model & preprocessor load cleanly BEFORE starting capture
            self._ensure_detector()

            self.interface = chosen
            self.preferred_interface = chosen
            self.local_ips = get_interface_ips(chosen)
            if target_ip:
                self.target_ip = validate_lab_ip(target_ip)
            else:
                ipv4s = chosen_meta.get("ipv4", []) if chosen_meta else []
                self.target_ip = ipv4s[0] if ipv4s else None
            self.rolling_window_s = max(10, min(int(rolling_window_s), 600))
            self.last_error = None
            self.malformed_lines_skipped = 0
            self.capture_exit_code = None
            self.inference_errors = 0
            self._stderr_tail.clear()
            self.started_at = time.time()

            # Reset session state cleanly
            self._tracker.clear()
            self._tracker.evicted_count = 0
            self._rules.reset(
                config=rule_config,
                local_ips=self.local_ips,
                configured_dns_servers=discover_system_dns_servers(),
            )
            self._sec_rx_bytes = 0
            self._sec_tx_bytes = 0
            self._sec_incoming_host_bytes = 0
            self._sec_incoming_host_pkts = 0
            self._sec_unrelated_pkts = 0
            self._sec_pkts = 0
            self._sec_new_normal = 0
            self._sec_new_suspicious = 0
            self.total_rx_bytes = 0
            self.total_tx_bytes = 0
            self.total_incoming_host_bytes = 0
            self.total_incoming_host_packets = 0
            self.total_unrelated_lan_packets = 0
            self.total_packets = 0
            self.dns_packets = 0
            self.protocol_counts.clear()
            self.src_ip_counts.clear()
            self.dst_port_counts.clear()
            self._last_logged_alert_seq = 0
            self._flow_ledger.clear()
            self._flow_ledger_order.clear()
            self._cum_ai_normal = 0
            self._cum_ai_attack = 0
            self._cum_ai_unsupported = 0
            self._cum_ai_ood = 0
            self._cum_ai_categories.clear()
            self._cum_rule_suspicious = 0
            self._cum_combined_normal = 0
            self._cum_combined_suspicious = 0
            self._cum_combined_unclassified = 0
            self._recent_flows.clear()
            self._timeseries.clear()

            self._stop_evt.clear()
            self.running = True

            self._capture_thread = threading.Thread(target=self._capture_loop, name="live-capture", daemon=True)
            self._tick_thread = threading.Thread(target=self._tick_loop, name="live-tick", daemon=True)
            self._capture_thread.start()
            self._tick_thread.start()
            logger.info(
                "Live traffic monitor started on interface=%s window=%ds rules=%s",
                chosen,
                self.rolling_window_s,
                self._rules.config.to_dict(),
            )
            self._log_event("INFO", "monitor", f"Started live monitoring on {chosen} (window={self.rolling_window_s}s)")
            return self.snapshot()

    def _log_event(self, level: str, component: str, message: str) -> None:
        self._event_logs.appendleft(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "level": level,
                "component": component,
                "message": message,
            }
        )

    def get_logs(self, limit: int = 100) -> list[dict[str, str]]:
        with self._lock:
            return list(self._event_logs)[: max(1, min(int(limit), 250))]

    def reset(self) -> dict[str, Any]:
        """Reset all session counters, alerts, flow ledgers, and top-talker analytics."""
        with self._lock:
            self._tracker.clear()
            self._tracker.evicted_count = 0
            self._rules.reset(
                config=self._rules.config,
                local_ips=self.local_ips,
                configured_dns_servers=discover_system_dns_servers(),
            )
            self._sec_rx_bytes = 0
            self._sec_tx_bytes = 0
            self._sec_incoming_host_bytes = 0
            self._sec_incoming_host_pkts = 0
            self._sec_unrelated_pkts = 0
            self._sec_pkts = 0
            self._sec_new_normal = 0
            self._sec_new_suspicious = 0
            self.total_rx_bytes = 0
            self.total_tx_bytes = 0
            self.total_incoming_host_bytes = 0
            self.total_incoming_host_packets = 0
            self.total_unrelated_lan_packets = 0
            self.total_packets = 0
            self.dns_packets = 0
            self.protocol_counts.clear()
            self.src_ip_counts.clear()
            self.dst_port_counts.clear()
            self._flow_ledger.clear()
            self._flow_ledger_order.clear()
            self._cum_ai_normal = 0
            self._cum_ai_attack = 0
            self._cum_ai_unsupported = 0
            self._cum_ai_ood = 0
            self._cum_ai_categories.clear()
            self._cum_rule_suspicious = 0
            self._cum_combined_normal = 0
            self._cum_combined_suspicious = 0
            self._cum_combined_unclassified = 0
            self._recent_flows.clear()
            self._timeseries.clear()
            self._last_logged_alert_seq = 0
            self.malformed_lines_skipped = 0
            self.inference_errors = 0
            self.capture_exit_code = None
            self._stderr_tail.clear()
            self.last_error = None
            if self.running:
                self.started_at = time.time()
            self._log_event("INFO", "monitor", "Session counters, flow ledger, and alert history reset.")
            return self.snapshot()

    def forecast_readiness(self, required_minutes: int = 15) -> dict[str, Any]:
        """Report honestly whether enough continuous live history exists for GRU forecasting."""
        with self._lock:
            uptime_s = (time.time() - self.started_at) if (self.running and self.started_at) else 0.0
            available_min = int(uptime_s // 60)
            ready = bool(self.running and available_min >= required_minutes)
            return {
                "ready_for_live_gru": ready,
                "required_history_minutes": required_minutes,
                "available_live_minutes": available_min,
                "running": self.running,
                "interface": self.interface,
                "reason": (
                    "Sufficient live minute windows collected."
                    if ready
                    else f"Insufficient live history ({available_min}/{required_minutes} min). "
                    "CyberPredict AI refuses to fabricate live GRU forecasts; use CIC-IDS2017 historical replay on the Forecasting page until 15 min accumulate."
                ),
            }

    def stop(self) -> dict[str, Any]:
        self._stop_evt.set()
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGTERM)
                proc.wait(timeout=3)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        with self._lock:
            self.running = False
            self._proc = None
        if self._capture_thread and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=2)
        if self._tick_thread and self._tick_thread.is_alive():
            self._tick_thread.join(timeout=2)
        logger.info("Live traffic monitor stopped.")
        with self._lock:
            self._log_event("INFO", "monitor", f"Stopped live monitoring on {self.interface or 'interface'}.")
        return self.snapshot()

    def _apply_rule_flags_locked(self, flagged_ids: list[str], ts: float) -> None:
        """Sync rule-flagged canonical flow IDs onto FlowState, ledger, and recent table in O(1) lookup."""
        for fid in flagged_ids:
            flag_info = self._rules.get_flow_flag(fid)
            if flag_info is None:
                continue
            cats = list(flag_info["categories"])
            reason = str(flag_info["reason"])
            self._upsert_ledger(
                fid,
                ts,
                rule_suspicious=True,
                rule_categories=cats,
            )
            fs = self._tracker.get_by_flow_id(fid)
            if fs is not None:
                fs.last_rule_suspicious = True
                fs.last_rule_categories = cats
                fs.last_rule_reason = reason
                row = self._build_flow_row(
                    fs,
                    ai_status=(
                        "ATTACK" if fs.last_classification == "ATTACK"
                        else ("NORMAL" if fs.last_classification == "NORMAL" else "UNSUPPORTED")
                    ),
                    attack_prob=fs.last_prob,
                    confidence=(
                        round(fs.last_prob if fs.last_classification == "ATTACK" else (1.0 - fs.last_prob), 4)
                        if fs.last_prob is not None and fs.last_classification in ("ATTACK", "NORMAL")
                        else None
                    ),
                    ai_stage=fs.last_stage,
                    ai_stage_conf=None,
                    ood_flag=fs.last_ood,
                    ood_score=fs.last_ood_score if fs.last_classification in ("ATTACK", "NORMAL") else None,
                    ai_note=None if fs.last_classification in ("ATTACK", "NORMAL") else "Rule-flagged; awaiting AI flow score",
                )
                self._upsert_recent_flow(fid, row)
            elif fid in self._recent_flows:
                row = self._recent_flows[fid]
                row["rule_suspicious"] = True
                row["rule_categories"] = cats
                row["rule_reason"] = reason
                row["classification"] = "SUSPICIOUS"
                self._upsert_recent_flow(fid, row)

    def _ingest_parsed_packet(
        self,
        ts: float,
        frame_len: int,
        payload_len: int,
        src_ip: str,
        dst_ip: str,
        proto: int,
        sport: int,
        dport: int,
        l4_hdr: int,
        tcp_flags: int,
        tcp_win: int | None,
    ) -> None:
        """Process one parsed packet metadata tuple (usable directly in unit tests too!)."""
        proto_label = PROTO_NAME.get(proto, "OTHER")
        if proto_label == "ICMPv6":
            proto_label = "ICMP"

        is_tx = src_ip in self.local_ips
        is_rx = dst_ip in self.local_ips

        with self._lock:
            self.total_packets += 1
            self._sec_pkts += 1
            self.protocol_counts[proto_label] += 1
            if proto in (6, 17) and (dport == 53 or sport == 53):
                self.dns_packets += 1
            if len(self.src_ip_counts) < 2000 or src_ip in self.src_ip_counts:
                self.src_ip_counts[src_ip] += 1
            if proto in (6, 17) and dport > 0 and (len(self.dst_port_counts) < 2000 or dport in self.dst_port_counts):
                self.dst_port_counts[dport] += 1
            if is_rx and not is_tx:
                self._sec_rx_bytes += frame_len
                self.total_rx_bytes += frame_len
                self._sec_incoming_host_bytes += frame_len
                self._sec_incoming_host_pkts += 1
                self.total_incoming_host_bytes += frame_len
                self.total_incoming_host_packets += 1
            elif is_tx and not is_rx:
                self._sec_tx_bytes += frame_len
                self.total_tx_bytes += frame_len
            elif is_rx and is_tx:
                # Local loopback traffic directly targeting host
                self._sec_rx_bytes += frame_len
                self.total_rx_bytes += frame_len
                self._sec_incoming_host_bytes += frame_len
                self._sec_incoming_host_pkts += 1
                self.total_incoming_host_bytes += frame_len
                self.total_incoming_host_packets += 1
            else:
                # Broadcast / multicast / other-host LAN chatter (not addressed directly to host IP)
                self._sec_rx_bytes += frame_len
                self.total_rx_bytes += frame_len
                self._sec_unrelated_pkts += 1
                self.total_unrelated_lan_packets += 1

            fs = self._tracker.ingest_packet(
                ts=ts,
                src_ip=src_ip,
                dst_ip=dst_ip,
                src_port=sport,
                dst_port=dport,
                proto=proto,
                payload_len=payload_len,
                l4_hdr_len=l4_hdr,
                tcp_flags=tcp_flags,
                tcp_win=tcp_win,
            )

            # Separate Rule-Based Suspicious Activity inspection
            newly_flagged = self._rules.observe_packet(
                ts=ts,
                src_ip=src_ip,
                dst_ip=dst_ip,
                dst_port=dport,
                proto=proto,
                tcp_flags=tcp_flags,
                flow_id=fs.flow_id,
            )
            # Propagate existing rule flag if flow belongs to a flagged ID
            if newly_flagged:
                self._apply_rule_flags_locked(newly_flagged, ts)
            else:
                finfo = self._rules.get_flow_flag(fs.flow_id)
                if finfo is not None and not fs.last_rule_suspicious:
                    fs.last_rule_suspicious = True
                    fs.last_rule_categories = list(finfo["categories"])
                    fs.last_rule_reason = str(finfo["reason"])

    def _drain_stderr(self, pipe: Any) -> None:
        """Drain tshark stderr continuously to prevent pipe deadlocks and capture diagnostics."""
        try:
            for raw_line in pipe:
                line = raw_line.strip()
                if not line:
                    continue
                with self._lock:
                    self._stderr_tail.append(line[:280])
                low = line.lower()
                if any(tok in low for tok in ("permission", "no such device", "network is down", "error", "failed")):
                    logger.warning("tshark stderr iface=%s msg=%s", self.interface, line[:240])
        except Exception:
            pass

    def _capture_loop(self) -> None:
        iface = self.interface or ""
        try:
            iface = validate_interface_name(iface)
        except ValueError as exc:
            with self._lock:
                self.last_error = str(exc)
                self.running = False
                self._log_event("ERROR", "capture", str(exc))
            return

        cmd = [
            "tshark",
            "-i", iface,
            "-B", "2",
            "-l",
            "-n",
            "-Q",
            "-T", "fields",
            "-E", "separator=\t",
        ]
        for fld in TSHARK_FIELDS:
            cmd.extend(["-e", fld])

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            self._proc = proc
        except Exception as exc:
            with self._lock:
                self.last_error = f"Failed to launch tshark on {iface}: {exc}"
                self.running = False
                self._log_event("ERROR", "capture", self.last_error)
            return

        if proc.stderr is not None:
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr,
                args=(proc.stderr,),
                name="live-capture-stderr",
                daemon=True,
            )
            self._stderr_thread.start()

        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                if self._stop_evt.is_set():
                    break
                parsed = _parse_tshark_line(line)
                if parsed is None:
                    with self._lock:
                        self.malformed_lines_skipped += 1
                    continue
                self._ingest_parsed_packet(*parsed)
        except Exception as exc:
            if not self._stop_evt.is_set():
                with self._lock:
                    self.last_error = f"Capture stream error: {exc}"
                    self._log_event("ERROR", "capture", self.last_error)
        finally:
            rc = proc.poll()
            with self._lock:
                self.capture_exit_code = rc
            if self._stderr_thread and self._stderr_thread.is_alive():
                self._stderr_thread.join(timeout=1)
            if not self._stop_evt.is_set() and rc not in (0, None):
                with self._lock:
                    tail = " | ".join(list(self._stderr_tail)[-3:])
                    low = tail.lower()
                    if "permission" in low or "don't have permission" in low:
                        rem = self.capture_info.get("remediation") or "Check wireshark group and dumpcap caps."
                        msg = f"Capture permission denied on {iface}: {tail}. {rem}"
                    elif "no such device" in low:
                        msg = f"Interface {iface!r} disappeared or is unavailable: {tail}"
                    elif "network is down" in low:
                        msg = f"Interface {iface!r} link went down: {tail}"
                    else:
                        msg = tail or f"tshark exited unexpectedly (code {rc}) on {iface}"
                    self.last_error = msg[:400]
                    self.running = False
                    self._log_event("ERROR", "capture", self.last_error)
                logger.error("Capture loop exited unexpectedly iface=%s code=%s err=%s", iface, rc, self.last_error)

    def _classify_flows_batch(self, candidates: list[FlowState], expired: list[FlowState], now: float) -> None:
        detector = self._ensure_detector()
        to_score: list[FlowState] = []
        unsupported_expired: list[FlowState] = []

        for fs in expired:
            if fs.is_classifiable() and fs.last_classification == "UNCLASSIFIED":
                to_score.append(fs)
            elif not fs.is_classifiable():
                unsupported_expired.append(fs)

        for fs in candidates:
            if fs.is_classifiable() and fs.needs_reclassification(now):
                to_score.append(fs)

        # Track non-classifiable flows explicitly as UNSUPPORTED (NEVER Normal!)
        if unsupported_expired:
            with self._lock:
                for fs in unsupported_expired:
                    finfo = self._rules.get_flow_flag(fs.flow_id)
                    if finfo is not None:
                        fs.last_rule_suspicious = True
                        fs.last_rule_categories = list(finfo["categories"])
                        fs.last_rule_reason = str(finfo["reason"])
                    self._upsert_ledger(
                        fs.flow_id,
                        now,
                        ai_status="UNSUPPORTED",
                        rule_suspicious=fs.last_rule_suspicious,
                        rule_categories=fs.last_rule_categories,
                    )
                    if len(self._recent_flows) < self._recent_limit or fs.last_rule_suspicious or fs.proto in (1, 58):
                        row = self._build_flow_row(
                            fs,
                            ai_status="UNSUPPORTED",
                            attack_prob=None,
                            confidence=None,
                            ai_stage=None,
                            ai_stage_conf=None,
                            ood_flag=False,
                            ood_score=None,
                            ai_note="<2 pkts or non-TCP/UDP (AI unavailable)",
                        )
                        self._upsert_recent_flow(fs.flow_id, row)

        if not to_score:
            return

        # Bound inference batch size per second for low-CPU latency
        to_score = to_score[:64]
        try:
            feats = [fs.to_cicids_features() for fs in to_score]
            preds = detector.predict_batch(feats)
        except Exception as exc:
            logger.exception("Live flow inference failed: %s", exc)
            with self._lock:
                self.inference_errors += 1
                self.last_error = f"Inference error: {exc}"
                self._log_event("ERROR", "detector", self.last_error)
            return

        # Layer 3: Unknown Attack Detection (IsolationForest + z-distance)
        unk_preds: list[dict[str, Any]] = []
        if self._unknown_detector is not None and getattr(self._unknown_detector, "is_ready", False):
            try:
                protos = [PROTO_NAME.get(fs.proto, f"PROTO_{fs.proto}") for fs in to_score]
                dports = [fs.dst_port for fs in to_score]
                unk_preds = self._unknown_detector.score_batch(feats, protocols=protos, dst_ports=dports)
            except Exception as exc:
                logger.warning("Unknown detector scoring skipped: %s", exc)
                unk_preds = []

        events_to_persist: list[tuple[dict[str, Any], dict[str, Any] | None, dict[str, float]]] = []
        with self._lock:
            for idx, (fs, pred) in enumerate(zip(to_score, preds)):
                fs.last_classification = pred["classification"]
                fs.last_prob = pred["attack_probability"]
                fs.last_stage = pred["predicted_stage"]
                fs.last_ood = pred["ood_flag"]
                fs.last_ood_score = pred["ood_score"]
                fs.last_confidence_summary = pred.get("confidence_summary")
                fs.last_classified_ts = now
                fs.last_classified_pkts = fs.total_pkts

                unk = unk_preds[idx] if idx < len(unk_preds) else None
                is_unk = bool(unk and unk.get("is_anomaly"))

                finfo = self._rules.get_flow_flag(fs.flow_id)
                if finfo is not None:
                    fs.last_rule_suspicious = True
                    fs.last_rule_categories = list(finfo["categories"])
                    fs.last_rule_reason = str(finfo["reason"])

                self._upsert_ledger(
                    fs.flow_id,
                    now,
                    ai_status=pred["classification"],
                    ai_stage=pred["predicted_stage"],
                    ood_flag=pred["ood_flag"],
                    rule_suspicious=fs.last_rule_suspicious,
                    rule_categories=fs.last_rule_categories,
                )

                row = self._build_flow_row(
                    fs,
                    ai_status=pred["classification"],
                    attack_prob=pred["attack_probability"],
                    confidence=pred["confidence"],
                    ai_stage=pred["predicted_stage"],
                    ai_stage_conf=pred["stage_confidence"],
                    ood_flag=pred["ood_flag"],
                    ood_score=pred["ood_score"],
                    ai_note=None,
                )
                # Explicit 5-state classification taxonomy
                if pred["classification"] == "ATTACK":
                    cls_state = "KNOWN_ATTACK"
                elif is_unk or fs.last_rule_suspicious:
                    cls_state = "UNKNOWN_SUSPICIOUS"
                else:
                    cls_state = "NORMAL"
                row["classification_state"] = cls_state
                if unk is not None:
                    row["anomaly_score"] = unk.get("anomaly_score")
                    row["unknown_cluster_id"] = unk.get("cluster_id")
                self._upsert_recent_flow(fs.flow_id, row)

                if self._drift_monitor is not None:
                    try:
                        self._drift_monitor.observe_flow(
                            attack_prob=pred["attack_probability"],
                            confidence=pred["confidence"],
                            protocol=PROTO_NAME.get(fs.proto, "OTHER"),
                        )
                    except Exception:
                        pass

                events_to_persist.append((row, unk, feats[idx]))

        # Non-blocking best-effort persistence, correlation & UNLABELLED collection outside lock
        for row, unk, fdict in events_to_persist:
            try:
                if self._store is not None:
                    self._store.record_flow(
                        {
                            "flow_id": row["flow_id"],
                            "timestamp": row["timestamp"],
                            "epoch_ts": now,
                            "src_ip": row["src_ip"],
                            "dst_ip": row["dst_ip"],
                            "src_port": row["src_port"],
                            "dst_port": row["dst_port"],
                            "protocol": row["protocol"],
                            "packets": row["packets"],
                            "bytes": row["bytes"],
                            "duration_ms": (row.get("supported_features") or {}).get("flow_duration_ms", 0.0),
                            "classification_state": row["classification_state"],
                            "model_version": detector.schema_hash,
                            "features": row.get("supported_features") or {},
                        }
                    )
                cls_state = row["classification_state"]
                if cls_state in ("KNOWN_ATTACK", "UNKNOWN_SUSPICIOUS") and self._store is not None:
                    ev_id = f"AI-{row['flow_id']}-{int(now)}"
                    ev_payload = {
                        "event_id": ev_id,
                        "timestamp": row["timestamp"],
                        "epoch_ts": now,
                        "source_ip": row["src_ip"],
                        "destination_ip": row["dst_ip"],
                        "src_port": row["src_port"],
                        "dst_port": row["dst_port"],
                        "protocol": row["protocol"],
                        "category": row["stage"] if cls_state == "KNOWN_ATTACK" else ("UNKNOWN_ANOMALY" if unk and unk.get("is_anomaly") else (row["rule_categories"][0] if row.get("rule_categories") else "SUSPICIOUS")),
                        "classification_state": cls_state,
                        "severity": "HIGH" if cls_state == "KNOWN_ATTACK" else "MEDIUM",
                        "detection_method": "AI_MODEL" if cls_state == "KNOWN_ATTACK" else ("ISOLATION_FOREST" if unk and unk.get("is_anomaly") else "RULE_BASED"),
                        "confidence": row.get("confidence"),
                        "anomaly_score": unk.get("anomaly_score") if unk else None,
                        "model_version": (unk.get("model_version") if (unk and unk.get("is_anomaly")) else detector.schema_hash),
                        "verification_status": "UNVERIFIED",
                        "label_provenance": "live_unverified",
                        "reason": (
                            f"CIC-IDS2017 model predicted {row['stage']} ({row['confidence']})"
                            if cls_state == "KNOWN_ATTACK"
                            else (f"IsolationForest outlier score={unk['anomaly_score']} (thr={unk['threshold']})" if unk and unk.get("is_anomaly") else row.get("rule_reason"))
                        ),
                        "explanation": {
                            "top_features": unk.get("top_features", []) if unk else [],
                            "cluster_id": unk.get("cluster_id") if unk else None,
                        },
                    }
                    if self._correlator is not None:
                        corr = self._correlator.correlate(ev_payload)
                        ev_payload["correlation_group_id"] = corr["correlation_group_id"]
                        ev_payload["pattern_signature"] = corr["pattern_signature"]
                    self._store.record_security_event(ev_payload)

                    if self._data_collector is not None:
                        self._data_collector.collect_sample(
                            features=fdict,
                            feature_schema_hash=detector.schema_hash,
                            dataset_origin="cicids2017_live",
                            source_model_version=detector.binary_sha256[:12] if detector.binary_sha256 else "legacy",
                            detection_method=ev_payload["detection_method"],
                            detection_confidence=ev_payload["confidence"],
                            anomaly_score=ev_payload["anomaly_score"],
                            suspected_category=ev_payload["category"],
                            src_ip=row["src_ip"],
                            dst_ip=row["dst_ip"],
                            expected_columns=detector.feature_cols,
                            epoch_ts=now,
                        )
            except Exception as exc:
                logger.debug("Auxiliary flow persistence skipped: %s", exc)

    def _tick_loop(self) -> None:
        while not self._stop_evt.is_set():
            time.sleep(1.0)
            now = time.time()
            with self._lock:
                rx_b = self._sec_rx_bytes
                tx_b = self._sec_tx_bytes
                in_host_b = self._sec_incoming_host_bytes
                in_host_p = self._sec_incoming_host_pkts
                unrel_p = self._sec_unrelated_pkts
                pkts = self._sec_pkts
                self._sec_rx_bytes = 0
                self._sec_tx_bytes = 0
                self._sec_incoming_host_bytes = 0
                self._sec_incoming_host_pkts = 0
                self._sec_unrelated_pkts = 0
                self._sec_pkts = 0
                self._rules.prune(now)
                syn_flagged = self._rules.evaluate_syn_anomalies(now)
                if syn_flagged:
                    self._apply_rule_flags_locked(syn_flagged, now)
                self._rules.evaluate_volume_tick(now, rx_b + tx_b, pkts)
                # Log any newly generated rule alerts once into structured ring buffer + SQLite + correlator
                if self._rules._alert_seq > self._last_logged_alert_seq:
                    for a in self._rules._alerts:
                        if int(str(a["alert_id"]).split("-")[-1]) > self._last_logged_alert_seq:
                            self._log_event(
                                "WARNING" if a["severity"] in ("HIGH", "CRITICAL") else "INFO",
                                "rule_engine",
                                f"{a['alert_id']} {a['detection_category']} ({a['severity']}) {a['source_ip']} -> {a['destination_ip']}",
                            )
                            if self._store is not None:
                                try:
                                    ev = {
                                        "event_id": f"{a['alert_id']}-{int(a.get('epoch_ts', now))}",
                                        "timestamp": a["timestamp"],
                                        "epoch_ts": float(a.get("epoch_ts", now)),
                                        "source_ip": a["source_ip"],
                                        "destination_ip": a["destination_ip"],
                                        "src_port": None,
                                        "dst_port": a.get("destination_port"),
                                        "protocol": a.get("protocol", "TCP"),
                                        "category": a["detection_category"],
                                        "classification_state": "UNKNOWN_SUSPICIOUS",
                                        "severity": a["severity"],
                                        "detection_method": "RULE_BASED",
                                        "confidence": None,
                                        "anomaly_score": None,
                                        "model_version": "rule-engine-v2",
                                        "verification_status": "UNVERIFIED",
                                        "label_provenance": "rule_based_unverified",
                                        "reason": a["detection_reason"],
                                        "explanation": a.get("evidence") or {},
                                    }
                                    if self._correlator is not None:
                                        corr = self._correlator.correlate(ev)
                                        ev["correlation_group_id"] = corr["correlation_group_id"]
                                        ev["pattern_signature"] = corr["pattern_signature"]
                                    self._store.record_security_event(ev)
                                except Exception:
                                    pass
                    self._last_logged_alert_seq = self._rules._alert_seq
                if self._drift_monitor is not None:
                    try:
                        self._drift_monitor.observe_traffic_rate(float(pkts))
                        if (now - self._last_drift_eval_ts) >= 60.0:
                            self._last_drift_eval_ts = now
                            self._drift_monitor.evaluate(persist=True)
                    except Exception:
                        pass
                expired = self._tracker.pop_expired(now)
                active_candidates = list(self._tracker.flows.values())
                active_count = len(active_candidates)

            self._classify_flows_batch(active_candidates, expired, now)

            with self._lock:
                norm_ev = self._sec_new_normal
                susp_ev = self._sec_new_suspicious
                self._sec_new_normal = 0
                self._sec_new_suspicious = 0

                dl_mbps = round((rx_b * 8.0) / 1_000_000.0, 4)
                ul_mbps = round((tx_b * 8.0) / 1_000_000.0, 4)
                self._timeseries.append(
                    {
                        "timestamp": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
                        "label": datetime.fromtimestamp(now).strftime("%H:%M:%S"),
                        "download_mbps": dl_mbps,
                        "upload_mbps": ul_mbps,
                        "bytes_per_sec": rx_b + tx_b,
                        "incoming_bytes_per_sec": in_host_b,
                        "incoming_packets_per_sec": in_host_p,
                        "unrelated_packets_per_sec": unrel_p,
                        "packets_per_sec": pkts,
                        "active_flows": active_count,
                        "normal_flows_sec": norm_ev,
                        "attack_flows_sec": susp_ev,
                        "suspicious_flows_sec": susp_ev,
                    }
                )

    def snapshot(self) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            cutoff = now - self.rolling_window_s

            # Rolling window metrics computed strictly over unique ledger flow_ids
            r_ai_norm = 0
            r_ai_atk = 0
            r_ai_unsup = 0
            r_ai_ood = 0
            r_ai_cats: collections.Counter[str] = collections.Counter()
            r_rule_susp = 0
            r_comb_norm = 0
            r_comb_susp = 0
            r_comb_uncls = 0

            for rec in self._flow_ledger.values():
                if rec["ts"] < cutoff:
                    continue
                ai_s = rec["ai_status"]
                if ai_s == "NORMAL":
                    r_ai_norm += 1
                elif ai_s == "ATTACK":
                    r_ai_atk += 1
                    if rec.get("ai_stage"):
                        r_ai_cats[rec["ai_stage"]] += 1
                else:
                    r_ai_unsup += 1
                if rec.get("ood_flag") and ai_s in ("NORMAL", "ATTACK"):
                    r_ai_ood += 1
                if rec.get("rule_suspicious"):
                    r_rule_susp += 1

                b = self._state_bucket(rec)
                if b == "NORMAL":
                    r_comb_norm += 1
                elif b == "SUSPICIOUS":
                    r_comb_susp += 1
                else:
                    r_comb_uncls += 1

            r_ai_classified = r_ai_norm + r_ai_atk
            c_ai_classified = self._cum_ai_normal + self._cum_ai_attack

            r_comb_classified = r_comb_norm + r_comb_susp
            c_comb_classified = self._cum_combined_normal + self._cum_combined_suspicious

            r_ood_rate = _pct(r_ai_ood, r_ai_classified)
            c_ood_rate = _pct(self._cum_ai_ood, c_ai_classified)

            rule_snap = self._rules.snapshot(now=now, rolling_window_s=self.rolling_window_s)
            latest_pt = self._timeseries[-1] if self._timeseries else None
            uptime_s = round(now - self.started_at, 1) if (self.running and self.started_at) else 0.0
            compat = self._detector.compatibility_report if self._detector else None

            # Recent flows ordered newest first
            recent_list = list(reversed(self._recent_flows.values()))

            # Backwards-compatible summary objects (strictly separating rule vs AI categories)
            rolling_cls = {
                "window_seconds": self.rolling_window_s,
                "classified_flows": r_comb_classified,
                "normal_flows": r_comb_norm,
                "suspicious_flows": r_comb_susp,
                "rule_suspicious_flows": r_rule_susp,
                "ai_attack_flows": r_ai_atk,
                "unclassified_flows": r_comb_uncls,
                "normal_ratio_pct": _pct(r_comb_norm, r_comb_classified),
                "suspicious_activity_rate_pct": _pct(r_comb_susp, r_comb_classified),
                "ai_attack_ratio_pct": _pct(r_ai_atk, r_ai_classified),
                "ood_flows": r_ai_ood,
                "ood_rate_pct": r_ood_rate,
                "rule_category_counts": rule_snap["rolling_category_counts"],
                "ai_attack_categories": dict(r_ai_cats.most_common()),
            }
            cum_cls = {
                "classified_flows": c_comb_classified,
                "normal_flows": self._cum_combined_normal,
                "suspicious_flows": self._cum_combined_suspicious,
                "rule_suspicious_flows": self._cum_rule_suspicious,
                "ai_attack_flows": self._cum_ai_attack,
                "unclassified_flows": self._cum_combined_unclassified,
                "normal_ratio_pct": _pct(self._cum_combined_normal, c_comb_classified),
                "suspicious_activity_rate_pct": _pct(self._cum_combined_suspicious, c_comb_classified),
                "ai_attack_ratio_pct": _pct(self._cum_ai_attack, c_ai_classified),
                "ood_flows": self._cum_ai_ood,
                "ood_rate_pct": c_ood_rate,
                "rule_category_counts": rule_snap["category_counts"],
                "ai_attack_categories": dict(self._cum_ai_categories.most_common()),
            }

            live_pt = latest_pt if self.running else None
            return {
                "running": self.running,
                "interface": self.interface,
                "target_ip": self.target_ip,
                "rolling_window_s": self.rolling_window_s,
                "uptime_seconds": uptime_s,
                "last_error": self.last_error,
                "capture_backend": self.capture_info,
                "capture_health": {
                    "malformed_lines_skipped": self.malformed_lines_skipped,
                    "evicted_flows": self._tracker.evicted_count,
                    "inference_errors": self.inference_errors,
                    "capture_exit_code": self.capture_exit_code,
                    "model_loaded": self._detector is not None,
                    "stderr_tail": list(self._stderr_tail)[-5:],
                },
                "lab_config": {
                    "preferred_interface": self.preferred_interface,
                    "active_interface": self.interface,
                    "target_ip": self.target_ip,
                    "rolling_window_s": self.rolling_window_s,
                    "authorized_lab_ips": list(self.authorized_lab_ips),
                },
                "wifi_visibility_note": WIFI_VISIBILITY_NOTE,
                "anomaly_detection": self.anomaly_status(),
                "observed": {
                    "download_mbps": live_pt["download_mbps"] if live_pt else 0.0,
                    "upload_mbps": live_pt["upload_mbps"] if live_pt else 0.0,
                    "bytes_per_sec": live_pt["bytes_per_sec"] if live_pt else 0,
                    "incoming_bytes_per_sec": live_pt["incoming_bytes_per_sec"] if live_pt else 0,
                    "packets_per_sec": live_pt["packets_per_sec"] if live_pt else 0,
                    "active_flows": len(self._tracker.flows) if self.running else 0,
                    "total_unique_flows_seen": len(self._flow_ledger),
                    "total_rx_bytes": self.total_rx_bytes,
                    "total_tx_bytes": self.total_tx_bytes,
                    "incoming_to_host_bytes": self.total_incoming_host_bytes,
                    "incoming_to_host_packets": self.total_incoming_host_packets,
                    "unrelated_lan_packets": self.total_unrelated_lan_packets,
                    "target_ips": sorted(self.local_ips),
                    "total_packets": self.total_packets,
                    "protocol_counts": {
                        "TCP": int(self.protocol_counts.get("TCP", 0)),
                        "UDP": int(self.protocol_counts.get("UDP", 0)),
                        "ICMP": int(self.protocol_counts.get("ICMP", 0)),
                        "OTHER": int(self.protocol_counts.get("OTHER", 0)),
                    },
                    "dns_packets": int(self.dns_packets),
                    "connection_states": self._rules.connection_state_summary(now),
                    "top_source_ips": [
                        {"ip": ip, "packets": int(cnt)}
                        for ip, cnt in self.src_ip_counts.most_common(8)
                    ],
                    "top_destination_ports": [
                        {"port": int(p), "packets": int(cnt)}
                        for p, cnt in self.dst_port_counts.most_common(8)
                    ],
                    "evicted_flows": self._tracker.evicted_count,
                },
                # Strictly separated metric blocks:
                "ai_classification": {
                    "source": "TRAINED_MODEL_CICIDS2017",
                    "rolling": {
                        "ai_classified_flows": r_ai_classified,
                        "ai_normal_flows": r_ai_norm,
                        "ai_attack_flows": r_ai_atk,
                        "ai_unavailable_flows": r_ai_unsup,
                        "ai_attack_ratio_pct": _pct(r_ai_atk, r_ai_classified),
                        "ai_normal_ratio_pct": _pct(r_ai_norm, r_ai_classified),
                        "ood_flows": r_ai_ood,
                        "ood_rate_pct": r_ood_rate,
                        "attack_categories": dict(r_ai_cats.most_common()),
                    },
                    "cumulative": {
                        "ai_classified_flows": c_ai_classified,
                        "ai_normal_flows": self._cum_ai_normal,
                        "ai_attack_flows": self._cum_ai_attack,
                        "ai_unavailable_flows": self._cum_ai_unsupported,
                        "ai_attack_ratio_pct": _pct(self._cum_ai_attack, c_ai_classified),
                        "ai_normal_ratio_pct": _pct(self._cum_ai_normal, c_ai_classified),
                        "ood_flows": self._cum_ai_ood,
                        "ood_rate_pct": c_ood_rate,
                        "attack_categories": dict(self._cum_ai_categories.most_common()),
                    },
                },
                "rule_detection": {
                    **rule_snap,
                    "rolling_suspicious_flow_count": r_rule_susp,
                    "cumulative_suspicious_flow_count": self._cum_rule_suspicious,
                },
                "suspicious_metrics": {
                    "formula_suspicious_rate": "unique(Rule-flagged ∪ AI-attack) / unique(Classified) × 100 (unclassified excluded)",
                    "formula_ai_attack_ratio": "unique(AI-attack) / unique(AI-classified TCP/UDP) × 100 (AI-unavailable excluded)",
                    "rolling": rolling_cls,
                    "cumulative": cum_cls,
                },
                # Preserved backwards-compatible keys
                "rolling_classification": rolling_cls,
                "cumulative_classification": cum_cls,
                "alerts": rule_snap["alerts"],
                "ood_warning": bool(
                    (r_ood_rate is not None and r_ood_rate >= 25.0)
                    or (c_ood_rate is not None and c_ood_rate >= 25.0)
                ),
                "timeseries": list(self._timeseries),
                "recent_flows": recent_list,
                "model_compatibility": compat,
                "integrity_note": (
                    "Observed traffic metrics come from live packet headers (no payloads stored). "
                    "AI Attack Ratio reflects ONLY the existing trained CIC-IDS2017 model over compatible TCP/UDP flows. "
                    "Rule-based alerts identify suspicious patterns (e.g. TCP port scans) and are NOT AI predictions or confirmed attacks."
                ),
            }
