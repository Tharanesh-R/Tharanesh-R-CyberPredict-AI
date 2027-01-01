"""Automated Continuous-Learning Data Collection Engine with Anti-Poisoning Guards.

CRITICAL SAFETY RULES:
- Original CIC-IDS2017 and ToN-IoT files are NEVER modified.
- Live unverified predictions ALWAYS enter as `verification_status='UNLABELLED'`.
- Only explicit authorized verification (`analyst_verified` or `trusted_feed`)
  can mark a sample `VERIFIED_ATTACK` or `VERIFIED_BENIGN`.
- Deduplicates via feature fingerprint and rejects NaN-flooded / extreme poisoned vectors.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from backend.storage.database import CyberPredictStore, get_store, maybe_anonymize_ip

TRUSTED_PROVENANCE_SOURCES = frozenset({"analyst_verified", "trusted_feed", "authorized_lab_ground_truth"})
VALID_VERIFY_STATUSES = frozenset({"VERIFIED_ATTACK", "VERIFIED_BENIGN", "REJECTED_POISON"})


def _feature_fingerprint(features: dict[str, float], schema_hash: str) -> str:
    # Round floats slightly to catch near-duplicate flooding from repeated probes
    canonical = "|".join(f"{k}={round(float(features[k]), 3)}" for k in sorted(features.keys()))
    return hashlib.sha256(f"{schema_hash}:{canonical}".encode("utf-8")).hexdigest()[:24]


def validate_sample_quality(
    features: dict[str, Any],
    expected_columns: list[str] | None = None,
) -> tuple[bool, str, dict[str, float]]:
    """Sanitize and validate feature types/ranges; reject poisoned or malformed vectors."""
    if not isinstance(features, dict) or not features:
        return False, "INVALID_EMPTY_FEATURES", {}
    if expected_columns is not None:
        missing = [c for c in expected_columns if c not in features]
        if missing:
            return False, f"SCHEMA_MISMATCH_MISSING_{len(missing)}", {}

    cleaned: dict[str, float] = {}
    non_finite = 0
    extreme = 0
    for k, v in features.items():
        if v is None:
            cleaned[k] = 0.0
            non_finite += 1
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return False, f"INVALID_TYPE_{k}", {}
        if not math.isfinite(fv):
            non_finite += 1
            cleaned[k] = 0.0
        elif abs(fv) > 1e12:
            extreme += 1
            cleaned[k] = max(min(fv, 1e12), -1e12)
        else:
            cleaned[k] = fv

    if non_finite > max(3, len(features) // 5):
        return False, "INVALID_EXCESSIVE_NON_FINITE", cleaned
    if extreme > 5:
        return False, "INVALID_POISON_SUSPECT_EXTREME_VALUES", cleaned
    return True, "VALID", cleaned


class ContinuousDataCollector:
    """Collects eligible live flows into SQLite `collected_samples` safely."""

    def __init__(self, store: CyberPredictStore | None = None, max_samples: int = 10000) -> None:
        self.store = store or get_store()
        self.max_samples = max_samples

    def collect_sample(
        self,
        *,
        features: dict[str, Any],
        feature_schema_hash: str,
        dataset_origin: str,
        source_model_version: str | None,
        detection_method: str,
        detection_confidence: float | None,
        anomaly_score: float | None,
        suspected_category: str | None,
        src_ip: str | None = None,
        dst_ip: str | None = None,
        expected_columns: list[str] | None = None,
        epoch_ts: float | None = None,
    ) -> dict[str, Any]:
        """Store one candidate sample as UNLABELLED (never auto-trusted as ground truth)."""
        ts = float(epoch_ts if epoch_ts is not None else time.time())
        ok, quality, cleaned = validate_sample_quality(features, expected_columns=expected_columns)
        if not ok:
            return {"stored": False, "reason": quality, "sample_id": None}

        fp = _feature_fingerprint(cleaned, feature_schema_hash)
        existing = self.store.query_one(
            "SELECT sample_id FROM collected_samples WHERE fingerprint = ?", (fp,)
        )
        if existing is not None:
            return {"stored": False, "reason": "DUPLICATE_FINGERPRINT", "sample_id": existing["sample_id"]}

        # Bound total table size safely
        cnt_row = self.store.query_one("SELECT COUNT(*) AS cnt FROM collected_samples")
        if cnt_row and int(cnt_row["cnt"]) >= self.max_samples:
            self.store.execute(
                """
                DELETE FROM collected_samples
                WHERE verification_status = 'UNLABELLED'
                  AND sample_id IN (
                    SELECT sample_id FROM collected_samples
                    WHERE verification_status = 'UNLABELLED'
                    ORDER BY epoch_ts ASC LIMIT 100
                  )
                """
            )

        sample_id = f"SMP-{uuid.uuid4().hex[:10].upper()}"
        iso = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
        self.store.execute(
            """
            INSERT INTO collected_samples (
                sample_id, fingerprint, timestamp, epoch_ts, feature_schema_hash,
                dataset_origin, source_model_version, detection_method,
                detection_confidence, anomaly_score, suspected_category,
                verification_status, label_provenance, data_quality_status,
                src_ip_ref, dst_ip_ref, features_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'UNLABELLED', 'live_unverified', ?, ?, ?, ?)
            """,
            (
                sample_id,
                fp,
                iso,
                ts,
                feature_schema_hash,
                dataset_origin,
                source_model_version,
                detection_method,
                detection_confidence,
                anomaly_score,
                suspected_category,
                quality,
                maybe_anonymize_ip(src_ip),
                maybe_anonymize_ip(dst_ip),
                json.dumps(cleaned),
            ),
        )
        return {"stored": True, "sample_id": sample_id, "verification_status": "UNLABELLED"}

    def verify_sample(
        self,
        sample_id: str,
        *,
        verification_status: str,
        label: str,
        provenance: str,
        actor: str,
    ) -> dict[str, Any]:
        """Explicitly verify a collected sample with trustworthy provenance."""
        if verification_status not in VALID_VERIFY_STATUSES:
            raise ValueError(f"Invalid verification_status: {verification_status!r}")
        if provenance not in TRUSTED_PROVENANCE_SOURCES:
            raise ValueError(
                f"Untrusted provenance {provenance!r}. Allowed: {sorted(TRUSTED_PROVENANCE_SOURCES)}"
            )
        row = self.store.query_one("SELECT * FROM collected_samples WHERE sample_id = ?", (sample_id,))
        if row is None:
            raise KeyError(f"Sample {sample_id!r} not found")
        now_iso = datetime.now(timezone.utc).isoformat()
        self.store.execute(
            """
            UPDATE collected_samples
            SET verification_status = ?, verified_label = ?, label_provenance = ?,
                verified_by = ?, verified_at = ?
            WHERE sample_id = ?
            """,
            (verification_status, label, provenance, actor, now_iso, sample_id),
        )
        self.store.record_audit(
            actor=actor,
            action="VERIFY_SAMPLE",
            resource=sample_id,
            status="OK",
            detail={"verification_status": verification_status, "label": label, "provenance": provenance},
        )
        return {
            "sample_id": sample_id,
            "verification_status": verification_status,
            "verified_label": label,
            "label_provenance": provenance,
            "verified_by": actor,
            "verified_at": now_iso,
        }

    def list_samples(
        self,
        *,
        verification_status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        if verification_status:
            rows = self.store.query_all(
                "SELECT * FROM collected_samples WHERE verification_status = ? ORDER BY epoch_ts DESC LIMIT ?",
                (verification_status, max(1, min(int(limit), 500))),
            )
        else:
            rows = self.store.query_all(
                "SELECT * FROM collected_samples ORDER BY epoch_ts DESC LIMIT ?",
                (max(1, min(int(limit), 500)),),
            )
        for r in rows:
            # Avoid sending huge 78-feature blobs in list views unless fetched individually
            r.pop("features_json", None)
        return rows

    def counts(self) -> dict[str, int]:
        rows = self.store.query_all(
            "SELECT verification_status, COUNT(*) AS cnt FROM collected_samples GROUP BY verification_status"
        )
        out = {"total": 0, "UNLABELLED": 0, "VERIFIED_ATTACK": 0, "VERIFIED_BENIGN": 0, "REJECTED_POISON": 0}
        for r in rows:
            st = str(r["verification_status"])
            c = int(r["cnt"])
            out[st] = c
            out["total"] += c
        return out
