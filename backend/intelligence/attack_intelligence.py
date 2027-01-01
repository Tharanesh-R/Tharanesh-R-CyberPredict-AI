"""Attack Frequency & Behavioural Intelligence Engine backed by SQLite storage.

Computes real statistics over configurable windows:
  realtime (30s) | 1m | 5m | 15m | 1h | 24h | custom (start_ts..end_ts)

Strictly separates:
  - confirmed_attacks (verification_status == 'VERIFIED_ATTACK' ONLY)
  - suspected_attacks (unverified RULE_BASED or AI KNOWN_ATTACK events)
  - unknown_activity (UNKNOWN_SUSPICIOUS anomalies)
  - benign_traffic (flows classified NORMAL)
"""
from __future__ import annotations

import collections
import json
import time
from datetime import datetime, timezone
from typing import Any

from backend.storage.database import CyberPredictStore, get_store

WINDOW_SECONDS = {
    "realtime": 30.0,
    "1m": 60.0,
    "5m": 300.0,
    "15m": 900.0,
    "1h": 3600.0,
    "24h": 86400.0,
}


class AttackIntelligenceEngine:
    """Computes deduplicated multi-window threat frequency, patterns, and trends."""

    def __init__(self, store: CyberPredictStore | None = None) -> None:
        self.store = store or get_store()

    def _window_bounds(
        self,
        window: str = "15m",
        start_ts: float | None = None,
        end_ts: float | None = None,
    ) -> tuple[float, float, str]:
        now = time.time()
        if window == "custom" and start_ts is not None and end_ts is not None and end_ts > start_ts:
            return float(start_ts), float(end_ts), "custom"
        dur = WINDOW_SECONDS.get(window, 900.0)
        label = window if window in WINDOW_SECONDS else "15m"
        return now - dur, now, label

    def summary(
        self,
        window: str = "15m",
        start_ts: float | None = None,
        end_ts: float | None = None,
    ) -> dict[str, Any]:
        lo, hi, label = self._window_bounds(window, start_ts, end_ts)
        dur_s = max(hi - lo, 1.0)
        prev_lo = lo - dur_s

        events = self.store.query_all(
            "SELECT * FROM security_events WHERE epoch_ts >= ? AND epoch_ts <= ? ORDER BY epoch_ts DESC",
            (lo, hi),
        )
        prev_count_row = self.store.query_one(
            "SELECT COUNT(*) AS cnt FROM security_events WHERE epoch_ts >= ? AND epoch_ts < ?",
            (prev_lo, lo),
        )
        prev_cnt = int(prev_count_row["cnt"]) if prev_count_row else 0

        benign_row = self.store.query_one(
            "SELECT COUNT(*) AS cnt FROM flows WHERE epoch_ts >= ? AND epoch_ts <= ? AND classification_state = 'NORMAL'",
            (lo, hi),
        )
        benign_cnt = int(benign_row["cnt"]) if benign_row else 0

        confirmed = 0
        suspected = 0
        unknown = 0
        src_ips: set[str] = set()
        dst_ips: set[str] = set()
        cats: collections.Counter[str] = collections.Counter()
        protos: collections.Counter[str] = collections.Counter()
        sevs: collections.Counter[str] = collections.Counter()
        patterns: collections.Counter[str] = collections.Counter()
        minute_buckets: collections.Counter[int] = collections.Counter()

        for ev in events:
            st = ev["classification_state"]
            ver = ev["verification_status"]
            if ver == "VERIFIED_ATTACK":
                confirmed += 1
            elif st == "KNOWN_ATTACK":
                suspected += 1
            elif st == "UNKNOWN_SUSPICIOUS":
                unknown += 1
                # Keep rule-based/unknown clearly counted under suspected vs unknown
            if ev.get("source_ip"):
                src_ips.add(ev["source_ip"])
            if ev.get("destination_ip"):
                dst_ips.add(ev["destination_ip"])
            cats[ev["category"]] += 1
            if ev.get("protocol"):
                protos[ev["protocol"]] += 1
            sevs[ev["severity"]] += 1
            if ev.get("correlation_group_id"):
                patterns[ev["correlation_group_id"]] += 1
            minute_buckets[int(ev["epoch_ts"] // 60)] += 1

        total = len(events)
        repeated_patterns = sum(1 for c in patterns.values() if c >= 2)
        freq_per_min = round(total / (dur_s / 60.0), 3)
        freq_per_hr = round(total / (dur_s / 3600.0), 2)
        peak_min_count = max(minute_buckets.values()) if minute_buckets else 0
        peak_min_ts = (
            datetime.fromtimestamp(max(minute_buckets, key=lambda k: minute_buckets[k]) * 60, tz=timezone.utc).isoformat()
            if minute_buckets
            else None
        )
        trend_delta_pct = (
            round(((total - prev_cnt) / prev_cnt) * 100.0, 1)
            if prev_cnt > 0
            else (100.0 if total > 0 else 0.0)
        )
        trend_direction = "RISING" if total > prev_cnt else ("FALLING" if total < prev_cnt else "STABLE")

        return {
            "window": label,
            "start_iso": datetime.fromtimestamp(lo, tz=timezone.utc).isoformat(),
            "end_iso": datetime.fromtimestamp(hi, tz=timezone.utc).isoformat(),
            "total_security_events": total,
            "confirmed_attacks": confirmed,
            "suspected_attacks": suspected,
            "unknown_activity": unknown,
            "benign_traffic": benign_cnt,
            "unique_suspicious_source_ips": len(src_ips),
            "unique_affected_destination_ips": len(dst_ips),
            "attack_frequency_per_minute": freq_per_min,
            "attack_frequency_per_hour": freq_per_hr,
            "peak_activity": {"count_per_minute": peak_min_count, "minute_iso": peak_min_ts},
            "repeated_pattern_count": repeated_patterns,
            "distinct_pattern_count": len(patterns),
            "category_distribution": dict(cats.most_common()),
            "protocol_distribution": dict(protos.most_common()),
            "severity_distribution": dict(sevs.most_common()),
            "trend": {
                "previous_window_events": prev_cnt,
                "current_window_events": total,
                "delta_pct": trend_delta_pct,
                "direction": trend_direction,
            },
            "integrity_note": (
                "Confirmed attacks include ONLY events with verification_status='VERIFIED_ATTACK'. "
                "Unverified rule/AI alerts appear under suspected_attacks or unknown_activity."
            ),
        }

    def frequency_series(self, window: str = "1h", bucket_seconds: int = 60) -> dict[str, Any]:
        lo, hi, label = self._window_bounds(window)
        bsec = max(10, min(int(bucket_seconds), 3600))
        events = self.store.query_all(
            "SELECT epoch_ts, classification_state, verification_status FROM security_events WHERE epoch_ts >= ? AND epoch_ts <= ?",
            (lo, hi),
        )
        buckets: dict[int, dict[str, int]] = {}
        for ev in events:
            bk = int(ev["epoch_ts"] // bsec)
            slot = buckets.setdefault(bk, {"total": 0, "confirmed": 0, "suspected": 0, "unknown": 0})
            slot["total"] += 1
            if ev["verification_status"] == "VERIFIED_ATTACK":
                slot["confirmed"] += 1
            elif ev["classification_state"] == "KNOWN_ATTACK":
                slot["suspected"] += 1
            elif ev["classification_state"] == "UNKNOWN_SUSPICIOUS":
                slot["unknown"] += 1

        series = [
            {
                "bucket_iso": datetime.fromtimestamp(bk * bsec, tz=timezone.utc).isoformat(),
                "label": datetime.fromtimestamp(bk * bsec).strftime("%H:%M"),
                **buckets[bk],
            }
            for bk in sorted(buckets.keys())
        ]
        return {"window": label, "bucket_seconds": bsec, "points": series}

    def unknown_events(self, limit: int = 100) -> dict[str, Any]:
        rows = self.store.query_all(
            """
            SELECT * FROM security_events
            WHERE classification_state = 'UNKNOWN_SUSPICIOUS'
            ORDER BY epoch_ts DESC LIMIT ?
            """,
            (max(1, min(int(limit), 500)),),
        )
        clusters: collections.Counter[str] = collections.Counter()
        for r in rows:
            exp = json.loads(r.pop("explanation_json") or "{}")
            r["explanation"] = exp
            cid = exp.get("cluster_id") or r.get("correlation_group_id")
            if cid:
                clusters[cid] += 1
        return {
            "total": len(rows),
            "clusters": [{"cluster_id": k, "count": v} for k, v in clusters.most_common(20)],
            "events": rows,
        }

    def list_events(
        self,
        *,
        limit: int = 100,
        category: str | None = None,
        state: str | None = None,
        severity: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses = []
        params: list[Any] = []
        if category:
            clauses.append("category = ?")
            params.append(category)
        if state:
            clauses.append("classification_state = ?")
            params.append(state)
        if severity:
            clauses.append("severity = ?")
            params.append(severity.upper())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(int(limit), 500)))
        rows = self.store.query_all(
            f"SELECT * FROM security_events {where} ORDER BY epoch_ts DESC LIMIT ?",
            tuple(params),
        )
        for r in rows:
            r["explanation"] = json.loads(r.pop("explanation_json") or "{}")
        return rows
