"""Layer 4: Cross-layer Threat Correlation & Recurring Pattern Grouping.

Groups related RULE_BASED alerts, supervised AI KNOWN_ATTACK events, and
UNKNOWN_SUSPICIOUS anomalies using behavioral signatures, src/dst relationships,
protocol, and rolling time windows — avoiding treating repeated packets from
one flow or campaign as independent confirmed attacks.
"""
from __future__ import annotations

import collections
import hashlib
import threading
from datetime import datetime, timezone
from typing import Any


class ThreatCorrelator:
    """Bounded in-memory correlator emitting stable correlation_group_id & pattern metrics."""

    def __init__(self, window_s: float = 300.0, max_groups: int = 500) -> None:
        self.window_s = window_s
        self.max_groups = max_groups
        self._lock = threading.RLock()
        self._groups: collections.OrderedDict[str, dict[str, Any]] = collections.OrderedDict()
        self._seen_event_ids: collections.deque[str] = collections.deque(maxlen=5000)
        self._seen_set: set[str] = set()

    @staticmethod
    def build_signature(
        source_ip: str,
        destination_ip: str,
        protocol: str,
        category: str,
        classification_state: str,
    ) -> str:
        raw = f"{source_ip}|{destination_ip}|{protocol}|{category}|{classification_state}"
        return "PAT-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10].upper()

    def correlate(self, event: dict[str, Any]) -> dict[str, Any]:
        """Assign or update correlation_group_id for a security event (deduplicated by event_id)."""
        eid = str(event.get("event_id", ""))
        ts = float(event.get("epoch_ts", 0.0))
        src = str(event.get("source_ip") or "UNKNOWN")
        dst = str(event.get("destination_ip") or "UNKNOWN")
        proto = str(event.get("protocol") or "UNKNOWN")
        cat = str(event.get("category") or "UNKNOWN")
        state = str(event.get("classification_state") or "UNKNOWN_SUSPICIOUS")
        sig = self.build_signature(src, dst, proto, cat, state)

        with self._lock:
            self._prune(ts)
            # Deduplicate identical event IDs so retries never inflate counts
            if eid and eid in self._seen_set:
                grp = self._groups.get(sig)
                return {
                    "correlation_group_id": grp["group_id"] if grp else sig,
                    "pattern_signature": sig,
                    "is_duplicate": True,
                    "recurrence_count": grp["event_count"] if grp else 1,
                }
            if eid:
                if len(self._seen_event_ids) == self._seen_event_ids.maxlen:
                    oldest = self._seen_event_ids[0]
                    self._seen_set.discard(oldest)
                self._seen_event_ids.append(eid)
                self._seen_set.add(eid)

            grp = self._groups.get(sig)
            iso = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat() if ts > 0 else ""
            if grp is None:
                if len(self._groups) >= self.max_groups:
                    self._groups.popitem(last=False)
                grp = {
                    "group_id": sig,
                    "pattern_signature": sig,
                    "source_ip": src,
                    "destination_ip": dst,
                    "protocol": proto,
                    "category": cat,
                    "classification_state": state,
                    "first_seen": iso,
                    "last_seen": iso,
                    "last_epoch": ts,
                    "event_count": 0,
                    "methods": [],
                    "max_severity": event.get("severity", "LOW"),
                    "max_anomaly_score": event.get("anomaly_score"),
                    "is_recurring": False,
                }
                self._groups[sig] = grp
            else:
                self._groups.move_to_end(sig)

            grp["last_seen"] = iso
            grp["last_epoch"] = max(grp["last_epoch"], ts)
            grp["event_count"] += 1
            grp["is_recurring"] = grp["event_count"] >= 2
            method = str(event.get("detection_method") or "")
            if method and method not in grp["methods"]:
                grp["methods"].append(method)
            sev_rank = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
            new_sev = str(event.get("severity") or "LOW").upper()
            if sev_rank.get(new_sev, 0) > sev_rank.get(str(grp["max_severity"]).upper(), 0):
                grp["max_severity"] = new_sev
            anom = event.get("anomaly_score")
            if anom is not None:
                prev_a = grp["max_anomaly_score"]
                grp["max_anomaly_score"] = max(prev_a, anom) if prev_a is not None else anom

            return {
                "correlation_group_id": grp["group_id"],
                "pattern_signature": sig,
                "is_duplicate": False,
                "recurrence_count": grp["event_count"],
            }

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_s
        stale = [k for k, v in self._groups.items() if v["last_epoch"] < cutoff]
        for k in stale:
            self._groups.pop(k, None)

    def patterns(self, now: float | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            if now is not None:
                self._prune(now)
            items = sorted(self._groups.values(), key=lambda g: (g["event_count"], g["last_epoch"]), reverse=True)
            return list(items)[: max(1, min(int(limit), 200))]

    def clear(self) -> None:
        with self._lock:
            self._groups.clear()
            self._seen_event_ids.clear()
            self._seen_set.clear()
