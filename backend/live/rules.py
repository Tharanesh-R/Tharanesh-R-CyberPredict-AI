"""Rule-based suspicious network activity detection engine (separate from AI models).

Uses per-flow TCP connection state tracking to avoid classic campus Wi-Fi / browser
false positives:
  - Deduplicates TCP SYN retransmissions on the same canonical `flow_id`.
  - Distinguishes true REFUSED connections (`SYN` -> `RST` with no `SYN+ACK`),
    normal ESTABLISHED teardowns (`SYN+ACK` -> `RST`), mid-stream `RST`s (`no SYN`),
    and unanswered `SYN` timeouts.
  - Distinguishes ordinary outbound HTTPS/DNS browsing from single-destination
    bursts and multi-port scans.
  - Tracks alert lifecycle accurately: `ACTIVE` -> `RESOLVED` -> `HISTORICAL`.

All alerts are explicitly marked `detection_method = "RULE_BASED"` and
`status = "SUSPICIOUS_ACTIVITY"` — never confused with AI predictions or confirmed attacks.
"""
from __future__ import annotations

import collections
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

# Standard browser / DNS / push infrastructure ports (note: 8080 is intentionally
# NOT included so controlled Android Termux Mode C burst tests on :8080 trigger cleanly).
COMMON_WEB_DNS_PORTS = frozenset({53, 80, 443})


@dataclass
class RuleConfig:
    """Configurable thresholds for low-false-positive suspicious-traffic detection."""

    port_scan_min_ports: int = 5
    port_scan_window_s: float = 30.0
    min_conn_attempts: int = 5
    repeated_attempt_threshold: int = 10
    common_port_repeated_threshold: int = 25
    configured_dns_tcp_threshold: int = 80
    high_freq_conn_threshold: int = 25
    high_freq_single_dst_threshold: int = 25
    high_freq_common_dst_threshold: int = 45
    high_freq_min_distinct_ports: int = 5
    failed_conn_rst_threshold: int = 5
    syn_timeout_s: float = 5.0
    syn_anomaly_min_attempts: int = 10
    syn_anomaly_unanswered_ratio: float = 0.75
    abnormal_bytes_per_sec_threshold: int = 10_000_000
    icmp_burst_threshold: int = 40
    alert_cooldown_s: float = 30.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _utc_iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _classify_direction(src_ip: str, dst_ip: str, local_ips: set[str]) -> str:
    if not local_ips:
        return "UNKNOWN"
    src_local = src_ip in local_ips
    dst_local = dst_ip in local_ips
    if src_local and dst_local:
        return "INTERNAL_LOOPBACK"
    if dst_local and not src_local:
        return "INCOMING_TO_HOST"
    if src_local and not dst_local:
        return "LOCAL_OUTBOUND"
    return "LAN_OR_OTHER"


def _severity_for_ports(n_ports: int, min_ports: int, refused: int) -> str:
    if n_ports >= max(min_ports * 4, 20) or (n_ports >= 15 and refused >= 10):
        return "CRITICAL"
    if n_ports >= max(min_ports * 2, 10):
        return "HIGH"
    return "MEDIUM"


class SuspiciousActivityRuleEngine:
    """Bounded rolling-window rule engine with per-flow TCP outcome tracking."""

    def __init__(
        self,
        config: RuleConfig | None = None,
        max_alerts: int = 200,
        local_ips: set[str] | None = None,
        configured_dns_servers: set[str] | None = None,
    ) -> None:
        self.config = config or RuleConfig()
        self.max_alerts = max_alerts
        self.local_ips: set[str] = set(local_ips) if local_ips else set()
        self.configured_dns_servers: set[str] = (
            set(configured_dns_servers) if configured_dns_servers else set()
        )
        self._alert_seq = 0
        self._deque_maxlen = 10000
        self._max_flow_states = 20000
        self._max_flagged_flows = 20000

        # Per-flow TCP handshake/outcome state (deduplicates SYN retransmits & RST teardowns)
        self._flow_states: dict[str, dict[str, Any]] = {}
        self._flow_state_order: collections.deque[str] = collections.deque()

        # Rolling UNIQUE-FLOW attempt records:
        # (src_ip, dst_ip) -> deque of (ts, dst_port, flow_id)
        self._pair_attempts: dict[tuple[str, str], collections.deque[tuple[float, int, str]]] = {}
        # (src_ip, dst_ip) -> deque of (ts, dst_port, flow_id) where SYN+ACK was observed
        self._pair_established: dict[tuple[str, str], collections.deque[tuple[float, int, str]]] = {}
        # (src_ip, dst_ip) -> deque of (ts, dst_port, flow_id) where SYN -> RST (NO SYN+ACK) occurred
        self._pair_refused: dict[tuple[str, str], collections.deque[tuple[float, int, str]]] = {}
        # src_ip -> deque of (ts, dst_ip, dst_port, flow_id) (UNIQUE flows across all destinations)
        self._src_attempts: dict[str, collections.deque[tuple[float, str, int, str]]] = {}
        # src_ip -> deque of (ts, dst_ip, proto_name, flow_id) for ICMP burst detection
        self._icmp_events: dict[str, collections.deque[tuple[float, str, str, str]]] = {}

        # Benign RST diagnostics (counted explicitly for transparency, never alerted as attacks)
        self.reset_after_open_ignored = 0
        self.midstream_rst_ignored = 0
        self.syn_retransmits_deduplicated = 0
        self.suppressed_duplicate_updates = 0

        # Alert storage & deduplication map keyed by (category, src_ip, dst_ip_or_scope, port_or_0)
        self._alerts: collections.deque[dict[str, Any]] = collections.deque(maxlen=max_alerts)
        self._active_alert_map: dict[tuple[str, str, str, int], dict[str, Any]] = {}
        self._last_alert_ts: dict[tuple[str, str, str, int], float] = {}

        # Unique flow_ids flagged by rules
        self._flagged_flows: dict[str, dict[str, Any]] = {}
        self._flagged_order: collections.deque[str] = collections.deque()

    def set_local_ips(self, local_ips: set[str]) -> None:
        self.local_ips = set(local_ips)

    def set_configured_dns_servers(self, dns_servers: set[str]) -> None:
        self.configured_dns_servers = set(dns_servers)

    def reset(
        self,
        config: RuleConfig | None = None,
        local_ips: set[str] | None = None,
        configured_dns_servers: set[str] | None = None,
    ) -> None:
        if config is not None:
            self.config = config
        if local_ips is not None:
            self.local_ips = set(local_ips)
        if configured_dns_servers is not None:
            self.configured_dns_servers = set(configured_dns_servers)
        self._alert_seq = 0
        self._flow_states.clear()
        self._flow_state_order.clear()
        self._pair_attempts.clear()
        self._pair_established.clear()
        self._pair_refused.clear()
        self._src_attempts.clear()
        self._icmp_events.clear()
        self._alerts.clear()
        self._active_alert_map.clear()
        self._last_alert_ts.clear()
        self._flagged_flows.clear()
        self._flagged_order.clear()
        self.reset_after_open_ignored = 0
        self.midstream_rst_ignored = 0
        self.syn_retransmits_deduplicated = 0
        self.suppressed_duplicate_updates = 0

    def _prune_deque(self, dq: collections.deque, cutoff: float) -> None:
        while dq and dq[0][0] < cutoff:
            dq.popleft()

    def _get_or_create_flow_state(self, flow_id: str, ts: float, src_ip: str, dst_ip: str, dst_port: int) -> dict[str, Any]:
        st = self._flow_states.get(flow_id)
        if st is not None:
            return st
        if len(self._flow_states) >= self._max_flow_states:
            while self._flow_state_order and len(self._flow_states) >= self._max_flow_states:
                old = self._flow_state_order.popleft()
                self._flow_states.pop(old, None)
        st = {
            "first_ts": ts,
            "last_ts": ts,
            "initiator": src_ip,
            "target": dst_ip,
            "dst_port": dst_port,
            "syn_seen": False,
            "syn_retransmits": 0,
            "synack_seen": False,
            "rst_seen": False,
            "counted_established": False,
            "counted_refused": False,
        }
        self._flow_states[flow_id] = st
        self._flow_state_order.append(flow_id)
        return st

    def _mark_flow_flagged(self, flow_id: str, ts: float, category: str, reason: str) -> bool:
        existing = self._flagged_flows.get(flow_id)
        if existing is not None:
            existing["ts"] = max(existing["ts"], ts)
            if category not in existing["categories"]:
                existing["categories"].append(category)
            existing["reason"] = reason
            return False

        if len(self._flagged_flows) >= self._max_flagged_flows:
            while self._flagged_order and len(self._flagged_flows) >= self._max_flagged_flows:
                old = self._flagged_order.popleft()
                self._flagged_flows.pop(old, None)

        self._flagged_flows[flow_id] = {
            "ts": ts,
            "categories": [category],
            "reason": reason,
        }
        self._flagged_order.append(flow_id)
        return True

    def _pair_outcomes(self, pair_key: tuple[str, str], now: float, cutoff: float) -> tuple[int, int, int, int]:
        """Return (established, refused, unanswered_timeouts, syn_retransmits) inside window."""
        edq = self._pair_established.get(pair_key)
        if edq is not None:
            self._prune_deque(edq, cutoff)
            est = len(edq)
        else:
            est = 0

        rdq = self._pair_refused.get(pair_key)
        if rdq is not None:
            self._prune_deque(rdq, cutoff)
            ref = len(rdq)
        else:
            ref = 0

        timeout_cnt = 0
        retrans_cnt = 0
        adq = self._pair_attempts.get(pair_key)
        if adq is not None:
            self._prune_deque(adq, cutoff)
            timeout_age = self.config.syn_timeout_s
            for t, _, fid in adq:
                st = self._flow_states.get(fid)
                if st is None:
                    continue
                retrans_cnt += int(st["syn_retransmits"])
                if st["syn_seen"] and not st["synack_seen"] and not st["rst_seen"] and (now - t) >= timeout_age:
                    timeout_cnt += 1
        return est, ref, timeout_cnt, retrans_cnt

    def _emit_or_update_alert(
        self,
        key: tuple[str, str, str, int],
        ts: float,
        src_ip: str,
        dst_ip: str,
        category: str,
        pattern_subtype: str,
        severity: str,
        distinct_ports: list[int],
        syn_attempts: int,
        syn_retransmits: int,
        successful_conns: int,
        refused_conns: int,
        timeout_conns: int,
        reason: str,
        window_capped: bool = False,
        dst_count: int = 1,
        protocol: str = "TCP",
    ) -> dict[str, Any]:
        last_ts = self._last_alert_ts.get(key)
        existing = self._active_alert_map.get(key)
        dedup_horizon = max(self.config.alert_cooldown_s, self.config.port_scan_window_s)
        direction = _classify_direction(src_ip, dst_ip, self.local_ips) if dst_ip != "MULTIPLE" else "LOCAL_OUTBOUND" if src_ip in self.local_ips else "LAN_OR_OTHER"

        evidence = {
            "rule_name": category,
            "pattern_subtype": pattern_subtype,
            "protocol": protocol,
            "traffic_direction": direction,
            "distinct_dst_ports": len(distinct_ports),
            "distinct_dst_ips": dst_count,
            "ports_sample": sorted(distinct_ports)[:16],
            "syn_attempts": syn_attempts,
            "connection_attempts": syn_attempts,
            "syn_retransmits": syn_retransmits,
            "successful_connections": successful_conns,
            "refused_connections": refused_conns,
            "rejected_connections": refused_conns,
            "failed_attempts": refused_conns,
            "timeout_connections": timeout_conns,
            "window_seconds": self.config.port_scan_window_s,
            "window_capped": window_capped,
        }

        if existing is not None and last_ts is not None and (ts - last_ts) <= dedup_horizon:
            existing["last_seen"] = _utc_iso(ts)
            existing["epoch_ts"] = ts
            existing["resolved_at"] = None
            existing["protocol"] = protocol
            existing["severity"] = severity
            existing["pattern_subtype"] = pattern_subtype
            existing["threat_category"] = category
            existing["distinct_dst_ports"] = len(distinct_ports)
            existing["destination_port"] = distinct_ports[0] if len(distinct_ports) == 1 else None
            existing["ports_sample"] = sorted(distinct_ports)[:16]
            existing["syn_attempts"] = syn_attempts
            existing["connection_attempts"] = syn_attempts
            existing["syn_retransmits"] = syn_retransmits
            existing["successful_connections"] = successful_conns
            existing["refused_connections"] = refused_conns
            existing["rejected_connections"] = refused_conns
            existing["failed_attempts"] = refused_conns
            existing["timeout_connections"] = timeout_conns
            existing["detection_reason"] = reason
            existing["suppressed_duplicates"] = int(existing.get("suppressed_duplicates", 0)) + 1
            existing["evidence"] = evidence
            self.suppressed_duplicate_updates += 1
            self._last_alert_ts[key] = ts
            return existing

        self._alert_seq += 1
        alert: dict[str, Any] = {
            "alert_id": f"RB-{self._alert_seq:04d}",
            "rule_name": category,
            "pattern_subtype": pattern_subtype,
            "protocol": protocol,
            "traffic_direction": direction,
            "timestamp": _utc_iso(ts),
            "last_seen": _utc_iso(ts),
            "resolved_at": None,
            "epoch_ts": ts,
            "source_ip": src_ip,
            "destination_ip": dst_ip,
            "destination_port": distinct_ports[0] if len(distinct_ports) == 1 else None,
            "detection_category": category,
            "threat_category": category,
            "severity": severity,
            "distinct_dst_ports": len(distinct_ports),
            "ports_sample": sorted(distinct_ports)[:16],
            "syn_attempts": syn_attempts,
            "connection_attempts": syn_attempts,
            "syn_retransmits": syn_retransmits,
            "successful_connections": successful_conns,
            "refused_connections": refused_conns,
            "rejected_connections": refused_conns,
            "failed_attempts": refused_conns,
            "timeout_connections": timeout_conns,
            "window_seconds": self.config.port_scan_window_s,
            "detection_reason": reason,
            "suppressed_duplicates": 0,
            "evidence": evidence,
            "detection_method": "RULE_BASED",
            "status": "SUSPICIOUS_ACTIVITY",
        }
        self._alerts.appendleft(alert)
        self._active_alert_map[key] = alert
        self._last_alert_ts[key] = ts
        return alert

    def _refresh_pair_alerts(self, pair_key: tuple[str, str], ts: float, cutoff: float) -> None:
        """Keep active pair-scoped alert outcome counters current as SYN+ACK / RST arrive."""
        est, ref, to_cnt, retrans = self._pair_outcomes(pair_key, ts, cutoff)
        for cat in ("TCP_PORT_SCAN", "HIGH_CONNECTION_FREQUENCY", "FAILED_CONNECTION_BURST"):
            key = (cat, pair_key[0], pair_key[1], 0)
            alert = self._active_alert_map.get(key)
            last_ts = self._last_alert_ts.get(key)
            if alert is None or last_ts is None or (ts - last_ts) > self.config.port_scan_window_s:
                continue
            alert["successful_connections"] = est
            alert["refused_connections"] = ref
            alert["rejected_connections"] = ref
            alert["failed_attempts"] = ref
            alert["timeout_connections"] = to_cnt
            alert["syn_retransmits"] = retrans
            if "evidence" in alert:
                alert["evidence"]["successful_connections"] = est
                alert["evidence"]["refused_connections"] = ref
                alert["evidence"]["rejected_connections"] = ref
                alert["evidence"]["failed_attempts"] = ref
                alert["evidence"]["timeout_connections"] = to_cnt
                alert["evidence"]["syn_retransmits"] = retrans

    def observe_packet(
        self,
        ts: float,
        src_ip: str,
        dst_ip: str,
        dst_port: int,
        proto: int,
        tcp_flags: int,
        flow_id: str,
    ) -> list[str]:
        """Inspect one packet metadata record (TCP handshake state tracking & ICMP burst)."""
        cfg = self.config
        cutoff = ts - cfg.port_scan_window_s
        newly_flagged: list[str] = []

        # ---- ICMP / ICMPv6 high-rate burst or host sweep detection ----
        if proto in (1, 58):
            proto_label = "ICMPv6" if proto == 58 else "ICMP"
            idq = self._icmp_events.setdefault(src_ip, collections.deque(maxlen=self._deque_maxlen))
            idq.append((ts, dst_ip, proto_label, flow_id))
            self._prune_deque(idq, cutoff)
            if len(idq) >= cfg.icmp_burst_threshold:
                dsts = sorted({d for _, d, _, _ in idq})
                primary_dst = dsts[0] if len(dsts) == 1 else "MULTIPLE"
                sev = "HIGH" if (len(idq) >= cfg.icmp_burst_threshold * 2 or len(dsts) >= 5) else "MEDIUM"
                subtype = "ICMP_HOST_SWEEP" if len(dsts) >= 5 else "ICMP_PACKET_BURST"
                reason = (
                    f"{src_ip} generated {len(idq)} {proto_label} packets targeting {len(dsts)} "
                    f"destination(s) within {int(cfg.port_scan_window_s)}s (threshold={cfg.icmp_burst_threshold})."
                )
                self._emit_or_update_alert(
                    key=("ICMP_BURST", src_ip, primary_dst, 0),
                    ts=ts,
                    src_ip=src_ip,
                    dst_ip=primary_dst,
                    category="ICMP_BURST",
                    pattern_subtype=subtype,
                    severity=sev,
                    distinct_ports=[],
                    syn_attempts=0,
                    syn_retransmits=0,
                    successful_conns=0,
                    refused_conns=0,
                    timeout_conns=0,
                    reason=reason,
                    dst_count=len(dsts),
                    protocol=proto_label,
                )
                for _, _, _, fid in idq:
                    if self._mark_flow_flagged(fid, ts, "ICMP_BURST", reason):
                        newly_flagged.append(fid)
            return newly_flagged

        if proto != 6 or not tcp_flags:
            return []

        is_syn_only = bool((tcp_flags & 0x02) and not (tcp_flags & 0x10))
        is_syn_ack = bool((tcp_flags & 0x02) and (tcp_flags & 0x10))
        is_rst = bool(tcp_flags & 0x04)

        # ---- Case 1: SYN+ACK response marks flow ESTABLISHED (never refused) ----
        if is_syn_ack:
            st = self._flow_states.get(flow_id)
            if st is None:
                # Response seen without initial SYN: initiator is dst_ip
                st = self._get_or_create_flow_state(flow_id, ts, dst_ip, src_ip, dst_port)
            st["last_ts"] = ts
            st["synack_seen"] = True
            pair_key = (st["initiator"], st["target"])
            if not st["counted_established"]:
                st["counted_established"] = True
                edq = self._pair_established.setdefault(pair_key, collections.deque(maxlen=self._deque_maxlen))
                edq.append((ts, st["dst_port"], flow_id))
                self._prune_deque(edq, cutoff)
            self._refresh_pair_alerts(pair_key, ts, cutoff)
            return []

        # ---- Case 2: SYN-only connection attempt (deduplicated per flow_id!) ----
        if is_syn_only and dst_port > 0:
            st = self._get_or_create_flow_state(flow_id, ts, src_ip, dst_ip, dst_port)
            st["last_ts"] = ts

            # Deduplicate TCP SYN retransmissions on the same flow
            if st["syn_seen"]:
                st["syn_retransmits"] += 1
                self.syn_retransmits_deduplicated += 1
                return []

            st["syn_seen"] = True
            pair_key = (src_ip, dst_ip)
            dq = self._pair_attempts.setdefault(pair_key, collections.deque(maxlen=self._deque_maxlen))
            dq.append((ts, dst_port, flow_id))
            self._prune_deque(dq, cutoff)

            sdq = self._src_attempts.setdefault(src_ip, collections.deque(maxlen=self._deque_maxlen))
            sdq.append((ts, dst_ip, dst_port, flow_id))
            self._prune_deque(sdq, cutoff)

            if len(self._pair_attempts) > 4000:
                self.prune(ts)

            distinct_ports = sorted({p for _, p, _ in dq})
            attempts = len(dq)
            capped = attempts >= self._deque_maxlen
            est, ref, to_cnt, retrans = self._pair_outcomes(pair_key, ts, cutoff)

            # Rule 1: TCP Port Scan (multiple distinct dst ports on one target)
            if len(distinct_ports) >= cfg.port_scan_min_ports and attempts >= cfg.min_conn_attempts:
                sev = _severity_for_ports(len(distinct_ports), cfg.port_scan_min_ports, ref)
                sample_str = ", ".join(str(p) for p in distinct_ports[:10])
                more = f" (+{len(distinct_ports) - 10} more)" if len(distinct_ports) > 10 else ""
                reason = (
                    f"{src_ip} made {attempts}{'+' if capped else ''} unique TCP connection attempts "
                    f"to {len(distinct_ports)} distinct ports on {dst_ip} within {int(cfg.port_scan_window_s)}s "
                    f"(open={est}, refused_rst={ref}, timeout={to_cnt}, syn_retrans={retrans}): [{sample_str}]{more}."
                )
                self._emit_or_update_alert(
                    key=("TCP_PORT_SCAN", src_ip, dst_ip, 0),
                    ts=ts,
                    src_ip=src_ip,
                    dst_ip=dst_ip,
                    category="TCP_PORT_SCAN",
                    pattern_subtype="MULTI_PORT_SCAN",
                    severity=sev,
                    distinct_ports=distinct_ports,
                    syn_attempts=attempts,
                    syn_retransmits=retrans,
                    successful_conns=est,
                    refused_conns=ref,
                    timeout_conns=to_cnt,
                    reason=reason,
                    window_capped=capped,
                )
                for _, _, fid in dq:
                    if self._mark_flow_flagged(fid, ts, "TCP_PORT_SCAN", reason):
                        newly_flagged.append(fid)

            # Rule 2: Repeated unique TCP connection attempts to one specific (src_ip, dst_ip, dst_port)
            # - Non-standard ports (incl. 8080 for controlled demo): threshold = repeated_attempt_threshold (10)
            # - Standard web/DNS ports {53, 80, 443}: threshold = common_port_repeated_threshold (25)
            # - System-configured DNS resolver on port 53 WITH healthy handshake outcomes
            #   (0 refused RST, 0 timeouts, >=80% SYN+ACK open): threshold = configured_dns_tcp_threshold (80).
            #   NOTE: Port 53 is NOT whitelisted — non-configured IPs or failed/refused TCP/53 still alert at 25.
            same_port_entries = [(t, fid) for t, p, fid in dq if p == dst_port]
            n_same = len(same_port_entries)
            is_common_port = dst_port in COMMON_WEB_DNS_PORTS
            same_open = sum(
                1 for _, fid in same_port_entries if self._flow_states.get(fid, {}).get("synack_seen")
            )
            same_ref = sum(
                1 for _, fid in same_port_entries if self._flow_states.get(fid, {}).get("counted_refused")
            )
            same_timeout = sum(
                1
                for t, fid in same_port_entries
                if (st := self._flow_states.get(fid)) is not None
                and st["syn_seen"]
                and not st["synack_seen"]
                and not st["rst_seen"]
                and (ts - t) >= cfg.syn_timeout_s
            )
            is_healthy_configured_dns_tcp = (
                dst_port == 53
                and dst_ip in self.configured_dns_servers
                and same_ref == 0
                and same_timeout == 0
                and n_same >= 2
                and (same_open / n_same) >= 0.80
            )
            if is_healthy_configured_dns_tcp:
                rep_threshold = cfg.configured_dns_tcp_threshold
                subtype = "CONFIGURED_DNS_TCP_VOLUME_BURST"
            elif is_common_port:
                rep_threshold = cfg.common_port_repeated_threshold
                subtype = "COMMON_SERVICE_BURST"
            else:
                rep_threshold = cfg.repeated_attempt_threshold
                subtype = "SINGLE_PORT_REPEATED_ATTEMPTS"

            if n_same >= rep_threshold:
                sev = "HIGH" if (n_same >= rep_threshold * 2 or same_ref >= 5) else "MEDIUM"
                dns_note = " (configured system DNS resolver)" if is_healthy_configured_dns_tcp else ""
                reason = (
                    f"{src_ip} opened {n_same} unique TCP connections to {dst_ip}:{dst_port}{dns_note} "
                    f"within {int(cfg.port_scan_window_s)}s (open={same_open}, refused_rst={same_ref}, timeout={same_timeout})."
                )
                self._emit_or_update_alert(
                    key=("REPEATED_TCP_ATTEMPTS", src_ip, dst_ip, dst_port),
                    ts=ts,
                    src_ip=src_ip,
                    dst_ip=dst_ip,
                    category="REPEATED_TCP_ATTEMPTS",
                    pattern_subtype=subtype,
                    severity=sev,
                    distinct_ports=[dst_port],
                    syn_attempts=n_same,
                    syn_retransmits=retrans,
                    successful_conns=same_open,
                    refused_conns=same_ref,
                    timeout_conns=same_timeout,
                    reason=reason,
                    window_capped=capped,
                )
                for _, fid in same_port_entries:
                    if self._mark_flow_flagged(fid, ts, "REPEATED_TCP_ATTEMPTS", reason):
                        newly_flagged.append(fid)

            # Rule 3: HIGH_CONNECTION_FREQUENCY — strictly multi-port behavior (NO single-port overlap
            # with REPEATED_TCP_ATTEMPTS!). Single-destination single-port bursts are handled ONLY by Rule 2.
            # (A) Single-destination multi-port burst: requires >= 2 distinct ports on one dst_ip
            only_common_on_pair = all(p in COMMON_WEB_DNS_PORTS for p in distinct_ports)
            single_dst_thr = cfg.high_freq_common_dst_threshold if only_common_on_pair else cfg.high_freq_single_dst_threshold
            if len(distinct_ports) >= 2 and attempts >= single_dst_thr:
                sev = "HIGH" if (attempts >= single_dst_thr * 2 and (len(distinct_ports) >= 10 or ref >= 5)) else "MEDIUM"
                subtype = "SINGLE_DST_COMMON_PORT_BURST" if only_common_on_pair else "SINGLE_DST_BURST"
                reason = (
                    f"{src_ip} opened {attempts} unique TCP flows to single destination {dst_ip} "
                    f"({len(distinct_ports)} port(s): {distinct_ports[:6]}) within {int(cfg.port_scan_window_s)}s "
                    f"(open={est}, refused_rst={ref})."
                )
                self._emit_or_update_alert(
                    key=("HIGH_CONNECTION_FREQUENCY", src_ip, dst_ip, 0),
                    ts=ts,
                    src_ip=src_ip,
                    dst_ip=dst_ip,
                    category="HIGH_CONNECTION_FREQUENCY",
                    pattern_subtype=subtype,
                    severity=sev,
                    distinct_ports=distinct_ports,
                    syn_attempts=attempts,
                    syn_retransmits=retrans,
                    successful_conns=est,
                    refused_conns=ref,
                    timeout_conns=to_cnt,
                    reason=reason,
                    window_capped=capped,
                    dst_count=1,
                )
                for _, _, fid in dq:
                    if self._mark_flow_flagged(fid, ts, "HIGH_CONNECTION_FREQUENCY", reason):
                        newly_flagged.append(fid)

            # (B) Multi-port sweep across destinations (ONLY counts NON-common web/DNS ports!
            #     Prevents ordinary HTTPS/DNS campus Wi-Fi browsing from generating alerts.)
            non_common_entries = [(t, d, p, fid) for t, d, p, fid in sdq if p not in COMMON_WEB_DNS_PORTS]
            nc_ports = sorted({p for _, _, p, _ in non_common_entries})
            nc_dsts = {d for _, d, _, _ in non_common_entries}
            if (
                len(non_common_entries) >= cfg.high_freq_conn_threshold
                and len(nc_ports) >= cfg.high_freq_min_distinct_ports
            ):
                n_nc = len(non_common_entries)
                sev = (
                    "CRITICAL"
                    if len(nc_ports) >= 20
                    else ("HIGH" if (n_nc >= cfg.high_freq_conn_threshold * 2 and len(nc_ports) >= 10) else "MEDIUM")
                )
                reason = (
                    f"{src_ip} opened {n_nc} unique TCP flows across {len(nc_ports)} non-standard ports "
                    f"and {len(nc_dsts)} destination(s) within {int(cfg.port_scan_window_s)}s."
                )
                # Deduplicated per src_ip (NEVER spawns one alert per random CDN destination IP!)
                self._emit_or_update_alert(
                    key=("HIGH_CONNECTION_FREQUENCY", src_ip, "MULTI_PORT_SCOPE", 0),
                    ts=ts,
                    src_ip=src_ip,
                    dst_ip="MULTIPLE" if len(nc_dsts) > 1 else next(iter(nc_dsts)),
                    category="HIGH_CONNECTION_FREQUENCY",
                    pattern_subtype="MULTI_PORT_FREQUENCY_BURST",
                    severity=sev,
                    distinct_ports=nc_ports,
                    syn_attempts=n_nc,
                    syn_retransmits=retrans,
                    successful_conns=est,
                    refused_conns=ref,
                    timeout_conns=to_cnt,
                    reason=reason,
                    window_capped=len(sdq) >= self._deque_maxlen,
                    dst_count=len(nc_dsts),
                )
                for _, _, _, fid in non_common_entries:
                    if self._mark_flow_flagged(fid, ts, "HIGH_CONNECTION_FREQUENCY", reason):
                        newly_flagged.append(fid)

        # ---- Case 3: RST / RST+ACK — ONLY true refused connections (`SYN` & no `SYN+ACK`)! ----
        if is_rst:
            st = self._flow_states.get(flow_id)
            if st is None or not st["syn_seen"]:
                # Mid-stream reset on a socket whose SYN wasn't seen -> NOT a refused connection attempt
                self.midstream_rst_ignored += 1
                return []
            st["last_ts"] = ts
            st["rst_seen"] = True
            if st["synack_seen"]:
                # Normal application/keep-alive teardown after handshake succeeded -> NOT a refused connection
                self.reset_after_open_ignored += 1
                pair_key = (st["initiator"], st["target"])
                self._refresh_pair_alerts(pair_key, ts, cutoff)
                return []

            # TRUE refused connection: SYN was seen, SYN+ACK was never seen, and RST arrived!
            initiator, target = st["initiator"], st["target"]
            pair_key = (initiator, target)
            if not st["counted_refused"]:
                st["counted_refused"] = True
                rdq = self._pair_refused.setdefault(pair_key, collections.deque(maxlen=self._deque_maxlen))
                rdq.append((ts, st["dst_port"], flow_id))
                self._prune_deque(rdq, cutoff)

            self._refresh_pair_alerts(pair_key, ts, cutoff)
            rdq = self._pair_refused.get(pair_key)
            if rdq is not None and len(rdq) >= cfg.failed_conn_rst_threshold:
                rports = sorted({p for _, p, _ in rdq if p > 0})
                est, ref, to_cnt, retrans = self._pair_outcomes(pair_key, ts, cutoff)
                adq = self._pair_attempts.get(pair_key)
                syn_cnt = len(adq) if adq else 0
                sev = "HIGH" if (ref >= cfg.failed_conn_rst_threshold * 2 and len(rports) >= 4) else "MEDIUM"
                capped = ref >= self._deque_maxlen
                reason = (
                    f"{initiator} experienced {ref}{'+' if capped else ''} refused TCP connections "
                    f"(SYN without SYN+ACK followed by RST) to {target} across {len(rports)} port(s) "
                    f"within {int(cfg.port_scan_window_s)}s (open={est}, timeout={to_cnt})."
                )
                self._emit_or_update_alert(
                    key=("FAILED_CONNECTION_BURST", initiator, target, 0),
                    ts=ts,
                    src_ip=initiator,
                    dst_ip=target,
                    category="FAILED_CONNECTION_BURST",
                    pattern_subtype="REFUSED_CONNECTIONS",
                    severity=sev,
                    distinct_ports=rports,
                    syn_attempts=syn_cnt,
                    syn_retransmits=retrans,
                    successful_conns=est,
                    refused_conns=ref,
                    timeout_conns=to_cnt,
                    reason=reason,
                    window_capped=capped,
                )
                for _, _, fid in rdq:
                    if self._mark_flow_flagged(fid, ts, "FAILED_CONNECTION_BURST", reason):
                        newly_flagged.append(fid)

        return newly_flagged

    def evaluate_volume_tick(self, ts: float, bytes_per_sec: int, packets_per_sec: int) -> None:
        """Flag sustained abnormal raw traffic volume spikes (observed rate anomaly)."""
        thr = self.config.abnormal_bytes_per_sec_threshold
        if thr <= 0 or bytes_per_sec < thr:
            return
        mbps = (bytes_per_sec * 8.0) / 1_000_000.0
        sev = "HIGH" if bytes_per_sec >= thr * 3 else "MEDIUM"
        reason = (
            f"Observed interface throughput {mbps:.2f} Mbps ({bytes_per_sec:,} B/s, "
            f"{packets_per_sec:,} pkt/s) exceeded configured threshold ({thr:,} B/s). "
            "High volume can reflect legitimate downloads or streaming; verify flow context."
        )
        self._emit_or_update_alert(
            key=("ABNORMAL_TRAFFIC_VOLUME", "INTERFACE", "HOST", 0),
            ts=ts,
            src_ip="INTERFACE",
            dst_ip=next(iter(sorted(self.local_ips)), "HOST"),
            category="ABNORMAL_TRAFFIC_VOLUME",
            pattern_subtype="THROUGHPUT_SPIKE",
            severity=sev,
            distinct_ports=[],
            syn_attempts=0,
            syn_retransmits=0,
            successful_conns=0,
            refused_conns=0,
            timeout_conns=0,
            reason=reason,
            protocol="ANY",
        )

    def evaluate_syn_anomalies(self, now: float) -> list[str]:
        """Detect pairs with unusually high unanswered SYN-only ratios (possible half-open/probe)."""
        cfg = self.config
        cutoff = now - cfg.port_scan_window_s
        newly_flagged: list[str] = []
        for pair_key, dq in list(self._pair_attempts.items()):
            self._prune_deque(dq, cutoff)
            if len(dq) < cfg.syn_anomaly_min_attempts:
                continue
            est, ref, to_cnt, retrans = self._pair_outcomes(pair_key, now, cutoff)
            total_att = len(dq)
            unanswered_ratio = to_cnt / total_att if total_att > 0 else 0.0
            if to_cnt >= cfg.syn_anomaly_min_attempts and unanswered_ratio >= cfg.syn_anomaly_unanswered_ratio:
                src_ip, dst_ip = pair_key
                dports = sorted({p for _, p, _ in dq})
                sev = "HIGH" if (to_cnt >= cfg.syn_anomaly_min_attempts * 2 or len(dports) >= 5) else "MEDIUM"
                reason = (
                    f"{src_ip} -> {dst_ip}: {to_cnt}/{total_att} ({unanswered_ratio*100:.0f}%) TCP SYN attempts "
                    f"received neither SYN+ACK nor RST within {cfg.syn_timeout_s:.0f}s (possible stealth probe, drop/firewall, or unreachable host)."
                )
                self._emit_or_update_alert(
                    key=("SUSPICIOUS_SYN_PATTERN", src_ip, dst_ip, 0),
                    ts=now,
                    src_ip=src_ip,
                    dst_ip=dst_ip,
                    category="SUSPICIOUS_SYN_PATTERN",
                    pattern_subtype="HIGH_UNANSWERED_SYN_RATIO",
                    severity=sev,
                    distinct_ports=dports,
                    syn_attempts=total_att,
                    syn_retransmits=retrans,
                    successful_conns=est,
                    refused_conns=ref,
                    timeout_conns=to_cnt,
                    reason=reason,
                )
                for _, _, fid in dq:
                    st = self._flow_states.get(fid)
                    if st is not None and not st["synack_seen"] and not st["rst_seen"]:
                        if self._mark_flow_flagged(fid, now, "SUSPICIOUS_SYN_PATTERN", reason):
                            newly_flagged.append(fid)
        return newly_flagged

    def connection_state_summary(self, now: float) -> dict[str, int]:
        """Summarize observable TCP handshake states inside the active rolling window."""
        cutoff = now - self.config.port_scan_window_s
        established = 0
        refused = 0
        syn_pending = 0
        syn_timeout = 0
        other = 0
        for st in self._flow_states.values():
            if st["last_ts"] < cutoff:
                continue
            if st["synack_seen"]:
                established += 1
            elif st["counted_refused"]:
                refused += 1
            elif st["syn_seen"]:
                if (now - st["first_ts"]) >= self.config.syn_timeout_s:
                    syn_timeout += 1
                else:
                    syn_pending += 1
            else:
                other += 1
        return {
            "established": established,
            "refused": refused,
            "syn_pending": syn_pending,
            "syn_timeout": syn_timeout,
            "other": other,
        }

    def prune(self, now: float) -> None:
        cutoff = now - self.config.port_scan_window_s
        for store in (self._pair_attempts, self._pair_established, self._pair_refused):
            for k in list(store.keys()):
                self._prune_deque(store[k], cutoff)
                if not store[k]:
                    del store[k]
        for k in list(self._src_attempts.keys()):
            self._prune_deque(self._src_attempts[k], cutoff)
            if not self._src_attempts[k]:
                del self._src_attempts[k]
        for k in list(self._icmp_events.keys()):
            self._prune_deque(self._icmp_events[k], cutoff)
            if not self._icmp_events[k]:
                del self._icmp_events[k]

        # Reclaim stale per-flow handshake tracking states during long continuous runs
        state_cutoff = now - max(self.config.port_scan_window_s * 4.0, 180.0)
        stale_fids = [fid for fid, st in self._flow_states.items() if st["last_ts"] < state_cutoff]
        for fid in stale_fids:
            self._flow_states.pop(fid, None)

        # Transition inactive alerts cleanly to RESOLVED while preserving history
        for alert in self._alerts:
            if alert.get("resolved_at") is None and alert.get("epoch_ts", 0.0) < cutoff:
                alert["resolved_at"] = _utc_iso(now)

    def get_flow_flag(self, flow_id: str) -> dict[str, Any] | None:
        return self._flagged_flows.get(flow_id)

    def snapshot(self, now: float, rolling_window_s: int) -> dict[str, Any]:
        active_cutoff = now - self.config.port_scan_window_s
        rolling_cutoff = now - rolling_window_s
        active_alerts = []
        resolved_alerts = []
        all_alerts = []
        rolling_cats: collections.Counter[str] = collections.Counter()
        cum_cats: collections.Counter[str] = collections.Counter()

        for idx, a in enumerate(self._alerts):
            ep = a.get("epoch_ts", 0.0)
            is_active = ep >= active_cutoff
            in_rolling = ep >= rolling_cutoff
            if is_active:
                lifecycle = "ACTIVE"
            elif in_rolling:
                lifecycle = "RESOLVED"
            else:
                lifecycle = "HISTORICAL"

            cum_cats[a["detection_category"]] += 1
            if is_active:
                rolling_cats[a["detection_category"]] += 1

            clean = {k: v for k, v in a.items() if k != "epoch_ts"}
            clean["active"] = is_active
            clean["lifecycle"] = lifecycle
            if is_active:
                active_alerts.append(clean)
            elif in_rolling:
                resolved_alerts.append(clean)
            if idx < 50:
                all_alerts.append(clean)

        rolling_flagged = sum(1 for v in self._flagged_flows.values() if v["ts"] >= rolling_cutoff)
        return {
            "method": "RULE_BASED",
            "config": self.config.to_dict(),
            "configured_dns_servers": sorted(self.configured_dns_servers),
            "rolling_window_s": rolling_window_s,
            "active_alert_count": len(active_alerts),
            "resolved_alert_count": len(resolved_alerts),
            "cumulative_alert_count": len(self._alerts),
            "rolling_suspicious_flow_count": rolling_flagged,
            "cumulative_suspicious_flow_count": len(self._flagged_flows),
            "rolling_category_counts": dict(rolling_cats.most_common()),
            "category_counts": dict(cum_cats.most_common()),
            "diagnostics": {
                "syn_retransmits_deduplicated": self.syn_retransmits_deduplicated,
                "reset_after_open_ignored": self.reset_after_open_ignored,
                "midstream_rst_ignored": self.midstream_rst_ignored,
                "suppressed_duplicate_updates": self.suppressed_duplicate_updates,
            },
            "alerts": all_alerts,
            "rolling_alerts": active_alerts,
        }
