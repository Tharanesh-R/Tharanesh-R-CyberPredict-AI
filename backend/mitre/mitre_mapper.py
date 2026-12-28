"""Evidence-grounded MITRE ATT&CK mapping engine (offline JSON knowledge base).

Refuses to assign techniques without supporting traffic evidence or a supported
attack category. Always surfaces supporting indicators, confidence, and limitations.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

KB_PATH = Path(__file__).resolve().parent / "mitre_kb.json"


class MitreMapper:
    """Offline MITRE ATT&CK mapper grounded in observed/predicted traffic evidence."""

    def __init__(self, kb_path: Path = KB_PATH) -> None:
        self._kb = json.loads(kb_path.read_text(encoding="utf-8"))
        self._by_cat = {m["attack_category"].lower(): m for m in self._kb["mappings"]}
        self._by_stage: dict[str, list[dict[str, Any]]] = {}
        for m in self._kb["mappings"]:
            self._by_stage.setdefault(m["stage"], []).append(m)

    def list_all_mappings(self) -> dict[str, Any]:
        return {
            "version": self._kb["version"],
            "total_mappings": len(self._kb["mappings"]),
            "mappings": self._kb["mappings"],
        }

    def map_stage_with_evidence(
        self,
        stage: str,
        probability: float,
        indicators: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Map a predicted attack stage ONLY if probability and evidence support it."""
        if stage == "Benign" or probability < 0.20:
            return {
                "stage": stage,
                "assigned": False,
                "reason": (
                    "Predicted stage is Benign or probability is below the 0.20 evidence "
                    "threshold; no MITRE ATT&CK technique assigned."
                ),
                "techniques": [],
            }

        ind = indicators or {}
        observed_evidence: list[str] = []
        if ind.get("unique_dst_ports", 0) > 20:
            observed_evidence.append(f"High unique_dst_ports ({int(ind['unique_dst_ports'])}/min)")
        if ind.get("dst_port_entropy", 0) > 2.5:
            observed_evidence.append(f"Elevated dst_port_entropy ({ind['dst_port_entropy']:.2f} bits)")
        if ind.get("syn_rate", 0) > 0.15:
            observed_evidence.append(f"Elevated SYN flag rate ({ind['syn_rate']:.2f})")
        if ind.get("rst_rate", 0) > 0.10:
            observed_evidence.append(f"Elevated RST flag rate ({ind['rst_rate']:.2f})")
        if ind.get("flow_count", 0) > 1500:
            observed_evidence.append(f"High flow volume ({int(ind['flow_count'])} flows/min)")

        # Deduplicate by technique_id within the stage, preferring CIC-IDS2017 entries
        seen_tids: set[str] = set()
        candidates: list[dict[str, Any]] = []
        for m in self._by_stage.get(stage, []):
            if m["dataset"] != "CIC-IDS2017" and m["technique_id"] in seen_tids:
                continue
            if m["technique_id"] not in seen_tids:
                seen_tids.add(m["technique_id"])
                conf_level = "HIGH" if (probability >= 0.70 and observed_evidence) else (
                    "MEDIUM" if probability >= 0.40 else "LOW"
                )
                candidates.append(
                    {
                        "attack_category": m["attack_category"],
                        "technique_id": m["technique_id"],
                        "technique_name": m["technique_name"],
                        "tactic": m["tactic"],
                        "confidence_score": round(float(probability), 4),
                        "confidence_level": conf_level,
                        "required_indicators": m["required_indicators"],
                        "observed_indicators": observed_evidence or ["Model temporal/flow probability only; inspect packet/app logs to verify."],
                        "limitations": m["limitations"],
                    }
                )

        return {
            "stage": stage,
            "assigned": bool(candidates),
            "confidence_score": round(float(probability), 4),
            "techniques": candidates,
        }

    def map_label(self, attack_category: str, confidence: float = 0.0) -> dict[str, Any] | None:
        m = self._by_cat.get(attack_category.strip().lower())
        if not m:
            return None
        return {
            **m,
            "confidence_score": round(float(confidence), 4),
        }

    def map_rule_alert(self, alert: dict[str, Any]) -> dict[str, Any] | None:
        """Map a live RULE_BASED alert to a candidate MITRE technique ONLY when evidence supports it.

        Never claims that a rule-based behavioral alert proves attacker intent or confirmed use.
        """
        cat = str(alert.get("detection_category", "")).upper()
        ev = alert.get("evidence") or {}
        ports = int(ev.get("distinct_dst_ports") or alert.get("distinct_dst_ports") or 0)
        attempts = int(ev.get("syn_attempts") or alert.get("syn_attempts") or 0)
        refused = int(ev.get("refused_connections") or alert.get("refused_connections") or 0)
        timeouts = int(ev.get("timeout_connections") or alert.get("timeout_connections") or 0)
        src = str(alert.get("source_ip", ""))
        dst = str(alert.get("destination_ip", ""))
        alert_id = str(alert.get("alert_id", ""))
        direction = str(alert.get("traffic_direction", "UNKNOWN"))

        if cat == "TCP_PORT_SCAN" and ports >= 5:
            return {
                "alert_id": alert_id,
                "source_type": "RULE_BASED",
                "detection_category": cat,
                "traffic_direction": direction,
                "source_ip": src,
                "destination_ip": dst,
                "technique_id": "T1046",
                "technique_name": "Network Service Discovery",
                "tactic": "Discovery",
                "explanation": (
                    f"Consistent with probing {ports} distinct TCP ports on {dst} within "
                    f"{int(ev.get('window_seconds', 30))}s (SYN={attempts}, refused={refused}, timeout={timeouts})."
                ),
                "evidence": [
                    f"{ports} distinct destination ports",
                    f"{attempts} unique TCP SYN attempts",
                    f"Sample ports: {ev.get('ports_sample', [])[:10]}",
                ],
                "confidence_level": "MEDIUM" if ports < 10 else "HIGH",
                "limitations": (
                    "Behavioral similarity only — does NOT prove malicious intent. "
                    "Authorized vulnerability scanners, health checks, or lab tests produce the same pattern."
                ),
            }

        if cat == "SUSPICIOUS_SYN_PATTERN" and timeouts >= 10:
            return {
                "alert_id": alert_id,
                "source_type": "RULE_BASED",
                "detection_category": cat,
                "traffic_direction": direction,
                "source_ip": src,
                "destination_ip": dst,
                "technique_id": "T1046",
                "technique_name": "Network Service Discovery (Filtered / Half-Open Pattern)",
                "tactic": "Discovery",
                "explanation": (
                    f"{timeouts}/{attempts} unanswered TCP SYN attempts received neither SYN+ACK nor RST."
                ),
                "evidence": [
                    f"{timeouts} timed-out SYN attempts",
                    f"{ports} distinct port(s)",
                ],
                "confidence_level": "LOW",
                "limitations": (
                    "Packet drops, Wi-Fi loss, or unreachable hosts look identical to stealth SYN scans; "
                    "verify firewall/host logs before attributing to T1046."
                ),
            }

        if cat == "FAILED_CONNECTION_BURST" and refused >= 5 and ports >= 3:
            return {
                "alert_id": alert_id,
                "source_type": "RULE_BASED",
                "detection_category": cat,
                "traffic_direction": direction,
                "source_ip": src,
                "destination_ip": dst,
                "technique_id": "T1595.002",
                "technique_name": "Active Scanning: Vulnerability / Port Probing",
                "tactic": "Reconnaissance",
                "explanation": (
                    f"Repeated refused TCP attempts ({refused} SYN→RST without SYN+ACK) across {ports} ports."
                ),
                "evidence": [
                    f"{refused} refused TCP connections",
                    f"{ports} distinct destination ports",
                ],
                "confidence_level": "LOW",
                "limitations": "Refused connections also occur during misconfigured clients or stopped services.",
            }

        if cat == "ABNORMAL_TRAFFIC_VOLUME":
            return {
                "alert_id": alert_id,
                "source_type": "RULE_BASED",
                "detection_category": cat,
                "traffic_direction": direction,
                "source_ip": src,
                "destination_ip": dst,
                "technique_id": "T1498",
                "technique_name": "Network Denial of Service (Unconfirmed Volume Anomaly)",
                "tactic": "Impact",
                "explanation": alert.get("detection_reason", "Throughput exceeded configured threshold."),
                "evidence": [alert.get("detection_reason", "")],
                "confidence_level": "LOW",
                "limitations": (
                    "Raw throughput spikes frequently come from legitimate downloads, updates, or video streams; "
                    "cannot be treated as DDoS without multi-source corroboration."
                ),
            }

        if cat == "HIGH_CONNECTION_FREQUENCY" and ports >= 5:
            return {
                "alert_id": alert_id,
                "source_type": "RULE_BASED",
                "detection_category": cat,
                "traffic_direction": direction,
                "source_ip": src,
                "destination_ip": dst,
                "technique_id": "T1046",
                "technique_name": "Network Service Discovery (Multi-Port Sweep)",
                "tactic": "Discovery",
                "explanation": (
                    f"{attempts} unique TCP flows across {ports} non-standard ports within the detection window."
                ),
                "evidence": [
                    f"{attempts} unique flows",
                    f"{ports} non-standard ports",
                ],
                "confidence_level": "LOW",
                "limitations": "Peer-to-peer apps or development tools may open many non-standard ports legitimately.",
            }

        # Do NOT assign techniques when evidence is insufficient (e.g., single-port benign retries)
        return None
