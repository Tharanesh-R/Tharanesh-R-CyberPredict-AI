"""Persistent SQLite WAL storage layer for CyberPredict AI.

Stores flow summaries, security events, attack aggregates, collected learning
samples, concept-drift records, training jobs, versioned model registry entries,
deployment history, and security audit logs — with NO raw packet payloads.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.app.config import PROJECT_ROOT

DEFAULT_DB_PATH = Path(
    os.getenv("CYBERPREDICT_DB_PATH", str(PROJECT_ROOT / "datasets" / "runtime" / "cyberpredict.db"))
)
ANONYMIZE_IPS_DEFAULT = os.getenv("CYBERPREDICT_ANONYMIZE_IPS", "false").lower() in ("1", "true", "yes")
_IP_SALT = os.getenv("CYBERPREDICT_IP_SALT", "cyberpredict-local-salt")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def maybe_anonymize_ip(ip: str | None, anonymize: bool | None = None) -> str | None:
    if ip is None:
        return None
    use_anon = ANONYMIZE_IPS_DEFAULT if anonymize is None else anonymize
    if not use_anon:
        return ip
    if ip in ("INTERFACE", "MULTIPLE", "HOST"):
        return ip
    digest = hashlib.sha256(f"{_IP_SALT}:{ip}".encode("utf-8")).hexdigest()[:12]
    return f"anon-{digest}"


class CyberPredictStore:
    """Thread-safe SQLite WAL persistence with indexes, retention, and online backup."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=15.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS flows (
                flow_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                epoch_ts REAL NOT NULL,
                src_ip TEXT,
                dst_ip TEXT,
                src_port INTEGER,
                dst_port INTEGER,
                protocol TEXT,
                packets INTEGER,
                bytes INTEGER,
                duration_ms REAL,
                classification_state TEXT,
                model_version TEXT,
                features_json TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_flows_ts ON flows(epoch_ts);

            CREATE TABLE IF NOT EXISTS security_events (
                event_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                epoch_ts REAL NOT NULL,
                source_ip TEXT,
                destination_ip TEXT,
                src_port INTEGER,
                dst_port INTEGER,
                protocol TEXT,
                category TEXT NOT NULL,
                classification_state TEXT NOT NULL,
                severity TEXT NOT NULL,
                detection_method TEXT NOT NULL,
                confidence REAL,
                anomaly_score REAL,
                model_version TEXT,
                verification_status TEXT NOT NULL DEFAULT 'UNVERIFIED',
                label_provenance TEXT,
                correlation_group_id TEXT,
                pattern_signature TEXT,
                reason TEXT,
                explanation_json TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_events_ts ON security_events(epoch_ts);
            CREATE INDEX IF NOT EXISTS idx_events_cat ON security_events(category);
            CREATE INDEX IF NOT EXISTS idx_events_state ON security_events(classification_state);
            CREATE INDEX IF NOT EXISTS idx_events_corr ON security_events(correlation_group_id);

            CREATE TABLE IF NOT EXISTS attack_aggregates (
                bucket_start_epoch REAL PRIMARY KEY,
                bucket_iso TEXT NOT NULL,
                total_events INTEGER NOT NULL DEFAULT 0,
                known_attacks INTEGER NOT NULL DEFAULT 0,
                suspected_attacks INTEGER NOT NULL DEFAULT 0,
                unknown_suspicious INTEGER NOT NULL DEFAULT 0,
                benign_flows INTEGER NOT NULL DEFAULT 0,
                total_packets INTEGER NOT NULL DEFAULT 0,
                total_bytes INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS collected_samples (
                sample_id TEXT PRIMARY KEY,
                fingerprint TEXT UNIQUE NOT NULL,
                timestamp TEXT NOT NULL,
                epoch_ts REAL NOT NULL,
                feature_schema_hash TEXT NOT NULL,
                dataset_origin TEXT NOT NULL,
                source_model_version TEXT,
                detection_method TEXT NOT NULL,
                detection_confidence REAL,
                anomaly_score REAL,
                suspected_category TEXT,
                verification_status TEXT NOT NULL DEFAULT 'UNLABELLED',
                label_provenance TEXT NOT NULL,
                verified_label TEXT,
                verified_by TEXT,
                verified_at TEXT,
                data_quality_status TEXT NOT NULL DEFAULT 'VALID',
                src_ip_ref TEXT,
                dst_ip_ref TEXT,
                features_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_samples_status ON collected_samples(verification_status);
            CREATE INDEX IF NOT EXISTS idx_samples_ts ON collected_samples(epoch_ts);
            CREATE INDEX IF NOT EXISTS idx_samples_schema ON collected_samples(feature_schema_hash);

            CREATE TABLE IF NOT EXISTS drift_events (
                drift_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                epoch_ts REAL NOT NULL,
                severity TEXT NOT NULL,
                drift_score REAL NOT NULL,
                detection_method TEXT NOT NULL,
                model_version TEXT,
                affected_features_json TEXT,
                window_summary_json TEXT,
                recommended_action TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_drift_ts ON drift_events(epoch_ts);

            CREATE TABLE IF NOT EXISTS training_jobs (
                job_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                target TEXT NOT NULL,
                dataset_origin TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                progress_pct REAL NOT NULL DEFAULT 0.0,
                candidate_model_id TEXT,
                promoted INTEGER NOT NULL DEFAULT 0,
                message TEXT,
                error TEXT,
                metrics_json TEXT
            );

            CREATE TABLE IF NOT EXISTS model_versions (
                model_id TEXT PRIMARY KEY,
                version TEXT NOT NULL,
                model_family TEXT NOT NULL,
                dataset_origin TEXT NOT NULL,
                feature_schema_hash TEXT NOT NULL,
                training_timestamp TEXT NOT NULL,
                config_json TEXT,
                metrics_json TEXT,
                calibration_json TEXT,
                split_info_json TEXT,
                sha256 TEXT,
                status TEXT NOT NULL,
                parent_model_id TEXT,
                provenance_json TEXT,
                artifact_path TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_models_status ON model_versions(status);

            CREATE TABLE IF NOT EXISTS deployments (
                deployment_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                model_id TEXT NOT NULL,
                previous_model_id TEXT,
                action TEXT NOT NULL,
                actor TEXT NOT NULL,
                reason TEXT,
                metrics_delta_json TEXT
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                resource TEXT NOT NULL,
                status TEXT NOT NULL,
                detail_json TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_logs(timestamp);
            """
        )
        self._conn.commit()

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur

    def query_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def query_one(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
            return dict(row) if row is not None else None

    def record_flow(self, flow: dict[str, Any], anonymize: bool | None = None) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO flows (
                    flow_id, timestamp, epoch_ts, src_ip, dst_ip, src_port, dst_port,
                    protocol, packets, bytes, duration_ms, classification_state, model_version, features_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(flow["flow_id"]),
                    str(flow.get("timestamp") or utc_now_iso()),
                    float(flow.get("epoch_ts", 0.0)),
                    maybe_anonymize_ip(flow.get("src_ip"), anonymize),
                    maybe_anonymize_ip(flow.get("dst_ip"), anonymize),
                    int(flow.get("src_port", 0)),
                    int(flow.get("dst_port", 0)),
                    str(flow.get("protocol", "")),
                    int(flow.get("packets", 0)),
                    int(flow.get("bytes", 0)),
                    float(flow.get("duration_ms", 0.0)),
                    str(flow.get("classification_state", "UNCLASSIFIED")),
                    flow.get("model_version"),
                    json.dumps(flow.get("features") or {}),
                ),
            )
            self._conn.commit()

    def record_security_event(self, event: dict[str, Any], anonymize: bool | None = None) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO security_events (
                    event_id, timestamp, epoch_ts, source_ip, destination_ip, src_port, dst_port,
                    protocol, category, classification_state, severity, detection_method,
                    confidence, anomaly_score, model_version, verification_status,
                    label_provenance, correlation_group_id, pattern_signature, reason, explanation_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(event["event_id"]),
                    str(event.get("timestamp") or utc_now_iso()),
                    float(event.get("epoch_ts", 0.0)),
                    maybe_anonymize_ip(event.get("source_ip"), anonymize),
                    maybe_anonymize_ip(event.get("destination_ip"), anonymize),
                    event.get("src_port"),
                    event.get("dst_port"),
                    event.get("protocol"),
                    str(event.get("category", "UNKNOWN")),
                    str(event.get("classification_state", "UNCLASSIFIED")),
                    str(event.get("severity", "LOW")),
                    str(event.get("detection_method", "UNKNOWN")),
                    event.get("confidence"),
                    event.get("anomaly_score"),
                    event.get("model_version"),
                    str(event.get("verification_status", "UNVERIFIED")),
                    event.get("label_provenance"),
                    event.get("correlation_group_id"),
                    event.get("pattern_signature"),
                    event.get("reason"),
                    json.dumps(event.get("explanation") or {}),
                ),
            )
            self._conn.commit()

    def record_audit(
        self,
        actor: str,
        action: str,
        resource: str,
        status: str,
        detail: dict[str, Any] | None = None,
    ) -> None:
        sanitized: dict[str, Any] = {}
        for k, v in (detail or {}).items():
            low = k.lower()
            if any(tok in low for tok in ("token", "secret", "password", "api_key", "payload")):
                sanitized[k] = "[REDACTED]"
            else:
                sanitized[k] = v
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO audit_logs (timestamp, actor, action, resource, status, detail_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (utc_now_iso(), actor, action, resource, status, json.dumps(sanitized)),
            )
            self._conn.commit()

    def list_audit_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self.query_all(
            "SELECT * FROM audit_logs ORDER BY audit_id DESC LIMIT ?",
            (max(1, min(int(limit), 500)),),
        )
        for r in rows:
            r["detail"] = json.loads(r.pop("detail_json") or "{}")
        return rows

    def prune_retention(self, max_age_hours: float = 168.0, max_rows_per_table: int = 50000) -> dict[str, int]:
        """Enforce age & row-count bounds on high-volume runtime tables."""
        cutoff = datetime.now(timezone.utc).timestamp() - (max_age_hours * 3600.0)
        removed: dict[str, int] = {}
        with self._lock:
            for tbl in ("flows", "security_events", "drift_events"):
                cur = self._conn.execute(f"DELETE FROM {tbl} WHERE epoch_ts < ?", (cutoff,))
                removed[tbl] = cur.rowcount
            for tbl, pk in (("flows", "epoch_ts"), ("security_events", "epoch_ts")):
                cnt = int(self._conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
                if cnt > max_rows_per_table:
                    excess = cnt - max_rows_per_table
                    cur = self._conn.execute(
                        f"DELETE FROM {tbl} WHERE rowid IN (SELECT rowid FROM {tbl} ORDER BY {pk} ASC LIMIT ?)",
                        (excess,),
                    )
                    removed[tbl] = removed.get(tbl, 0) + cur.rowcount
            self._conn.commit()
        return removed

    def backup_to(self, dest_path: Path | str) -> dict[str, Any]:
        """Create a consistent online backup of the SQLite database."""
        target = Path(dest_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            dst = sqlite3.connect(str(target))
            try:
                self._conn.backup(dst)
            finally:
                dst.close()
        return {
            "backup_path": str(target),
            "size_bytes": int(target.stat().st_size),
            "timestamp": utc_now_iso(),
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()


_default_store: CyberPredictStore | None = None
_store_lock = threading.RLock()


def get_store() -> CyberPredictStore:
    global _default_store
    with _store_lock:
        if _default_store is None:
            _default_store = CyberPredictStore()
        return _default_store
