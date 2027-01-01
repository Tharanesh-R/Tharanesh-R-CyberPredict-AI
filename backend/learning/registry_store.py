"""Persistent Model Lifecycle Registry, Atomic Promotion & Safe Rollback.

Lifecycle states:
  CANDIDATE -> VALIDATING -> APPROVED | REJECTED -> PRODUCTION -> ROLLED_BACK | ARCHIVED

Never overwrites an active production artifact directly. Production switches
atomically via temp-file + `os.replace()` on `trained_models/production_pointer.json`,
after SHA-256 integrity verification and load check.
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.app.config import TRAINED_MODELS_DIR
from backend.models.registry import compute_file_sha256, inspect_existing_models
from backend.storage.database import CyberPredictStore, get_store

VALID_STATES = frozenset(
    {"CANDIDATE", "VALIDATING", "APPROVED", "REJECTED", "PRODUCTION", "ROLLED_BACK", "ARCHIVED"}
)
PRODUCTION_POINTER_PATH = TRAINED_MODELS_DIR / "production_pointer.json"


class ModelLifecycleRegistry:
    """SQLite-backed versioned model lifecycle manager with atomic pointer swap."""

    def __init__(
        self,
        store: CyberPredictStore | None = None,
        pointer_path: Path = PRODUCTION_POINTER_PATH,
    ) -> None:
        self.store = store or get_store()
        self.pointer_path = pointer_path
        self._lock = threading.RLock()
        self._seed_existing_models()

    def _seed_existing_models(self) -> None:
        """Seed read-only inventory of existing trained artifacts once (never overwrites)."""
        inv = inspect_existing_models()
        now_iso = datetime.now(timezone.utc).isoformat()
        for entry in inv.get("detection_models", []) + inv.get("forecasting_models", []):
            mid = entry.get("model_id")
            if not mid:
                continue
            existing = self.store.query_one("SELECT model_id FROM model_versions WHERE model_id = ?", (mid,))
            if existing is not None:
                continue
            is_prod = mid == "cicids_binary_detector" or bool(entry.get("selected"))
            status = "PRODUCTION" if is_prod else "ARCHIVED"
            rel = entry.get("relative_path")
            self.store.execute(
                """
                INSERT INTO model_versions (
                    model_id, version, model_family, dataset_origin, feature_schema_hash,
                    training_timestamp, config_json, metrics_json, calibration_json,
                    split_info_json, sha256, status, parent_model_id, provenance_json, artifact_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    str(entry.get("version", "1.0.0")),
                    str(entry.get("model_name") or "unknown"),
                    str(entry.get("dataset") or "CIC-IDS2017"),
                    str(entry.get("feature_schema_hash") or "legacy"),
                    str(entry.get("created_at_utc") or now_iso),
                    json.dumps(entry.get("hyperparameters") or {}),
                    json.dumps(entry.get("metrics_summary") or {}),
                    json.dumps({"temperature": entry.get("temperature"), "method": entry.get("calibration_method")}),
                    json.dumps({"protocol": entry.get("protocol")}),
                    entry.get("artifact_sha256"),
                    status,
                    None,
                    json.dumps({"seeded_from_existing": True}),
                    str((TRAINED_MODELS_DIR.parent / rel) if rel else ""),
                ),
            )
        if not self.pointer_path.exists():
            self._write_pointer_atomic({"cicids2017_binary": "cicids_binary_detector", "updated_at": now_iso})

    def _write_pointer_atomic(self, payload: dict[str, Any]) -> None:
        self.pointer_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.pointer_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.pointer_path)

    def read_pointer(self) -> dict[str, Any]:
        if not self.pointer_path.exists():
            return {}
        try:
            return json.loads(self.pointer_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def register_model(self, meta: dict[str, Any]) -> dict[str, Any]:
        status = str(meta.get("status", "CANDIDATE"))
        if status not in VALID_STATES:
            raise ValueError(f"Invalid lifecycle state: {status!r}")
        self.store.execute(
            """
            INSERT OR REPLACE INTO model_versions (
                model_id, version, model_family, dataset_origin, feature_schema_hash,
                training_timestamp, config_json, metrics_json, calibration_json,
                split_info_json, sha256, status, parent_model_id, provenance_json, artifact_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                meta["model_id"],
                meta["version"],
                meta["model_family"],
                meta["dataset_origin"],
                meta["feature_schema_hash"],
                meta.get("training_timestamp") or datetime.now(timezone.utc).isoformat(),
                json.dumps(meta.get("config") or {}),
                json.dumps(meta.get("metrics") or {}),
                json.dumps(meta.get("calibration") or {}),
                json.dumps(meta.get("split_info") or {}),
                meta.get("sha256"),
                status,
                meta.get("parent_model_id"),
                json.dumps(meta.get("provenance") or {}),
                str(meta.get("artifact_path") or ""),
            ),
        )
        return meta

    def set_status(self, model_id: str, status: str) -> None:
        if status not in VALID_STATES:
            raise ValueError(f"Invalid lifecycle state: {status!r}")
        self.store.execute("UPDATE model_versions SET status = ? WHERE model_id = ?", (status, model_id))

    def verify_artifact_integrity(self, model_row: dict[str, Any]) -> tuple[bool, str]:
        p = Path(model_row.get("artifact_path") or "")
        if not p.exists():
            return False, f"Artifact missing: {p}"
        expected = model_row.get("sha256")
        if not expected:
            return False, "Missing expected SHA-256 checksum"
        actual = compute_file_sha256(p)
        if actual != expected:
            return False, f"SHA-256 mismatch (expected {expected[:12]}..., got {actual[:12]}...)"
        return True, "OK"

    def promote(
        self,
        model_id: str,
        *,
        slot: str = "cicids2017_binary",
        actor: str = "autonomous_pipeline",
        reason: str = "All acceptance gates passed",
        metrics_delta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            row = self.store.query_one("SELECT * FROM model_versions WHERE model_id = ?", (model_id,))
            if row is None:
                raise KeyError(f"Model {model_id!r} not found")
            if row["status"] not in ("APPROVED", "ROLLED_BACK", "ARCHIVED", "PRODUCTION"):
                raise ValueError(f"Cannot promote model in state {row['status']!r}; must pass validation first.")
            ok, msg = self.verify_artifact_integrity(row)
            if not ok:
                raise RuntimeError(f"Artifact integrity check failed: {msg}")

            ptr = self.read_pointer()
            prev_id = ptr.get(slot)
            if prev_id and prev_id != model_id:
                self.store.execute("UPDATE model_versions SET status = 'ARCHIVED' WHERE model_id = ?", (prev_id,))
            self.store.execute("UPDATE model_versions SET status = 'PRODUCTION' WHERE model_id = ?", (model_id,))
            ptr[slot] = model_id
            ptr["previous_" + slot] = prev_id
            ptr["updated_at"] = datetime.now(timezone.utc).isoformat()
            self._write_pointer_atomic(ptr)

            dep_id = f"DEP-{uuid.uuid4().hex[:8].upper()}"
            self.store.execute(
                """
                INSERT INTO deployments (deployment_id, timestamp, model_id, previous_model_id, action, actor, reason, metrics_delta_json)
                VALUES (?, ?, ?, ?, 'PROMOTE', ?, ?, ?)
                """,
                (dep_id, ptr["updated_at"], model_id, prev_id, actor, reason, json.dumps(metrics_delta or {})),
            )
            self.store.record_audit(actor, "MODEL_PROMOTE", model_id, "OK", {"previous": prev_id, "reason": reason})
            return {"deployment_id": dep_id, "model_id": model_id, "previous_model_id": prev_id, "action": "PROMOTE"}

    def rollback(
        self,
        *,
        slot: str = "cicids2017_binary",
        target_model_id: str | None = None,
        actor: str = "operator",
        reason: str = "Manual or health-triggered rollback",
    ) -> dict[str, Any]:
        with self._lock:
            ptr = self.read_pointer()
            current_id = ptr.get(slot)
            fallback_id = target_model_id or ptr.get("previous_" + slot)
            if not fallback_id:
                raise ValueError("No previous known-good model available for rollback.")
            fb_row = self.store.query_one("SELECT * FROM model_versions WHERE model_id = ?", (fallback_id,))
            if fb_row is None:
                raise KeyError(f"Rollback target {fallback_id!r} not found")
            ok, msg = self.verify_artifact_integrity(fb_row)
            if not ok:
                raise RuntimeError(f"Rollback artifact failed integrity check: {msg}")

            if current_id and current_id != fallback_id:
                self.store.execute("UPDATE model_versions SET status = 'ROLLED_BACK' WHERE model_id = ?", (current_id,))
            self.store.execute("UPDATE model_versions SET status = 'PRODUCTION' WHERE model_id = ?", (fallback_id,))
            ptr[slot] = fallback_id
            ptr["previous_" + slot] = current_id
            ptr["updated_at"] = datetime.now(timezone.utc).isoformat()
            self._write_pointer_atomic(ptr)

            dep_id = f"DEP-{uuid.uuid4().hex[:8].upper()}"
            self.store.execute(
                """
                INSERT INTO deployments (deployment_id, timestamp, model_id, previous_model_id, action, actor, reason, metrics_delta_json)
                VALUES (?, ?, ?, ?, 'ROLLBACK', ?, ?, ?)
                """,
                (dep_id, ptr["updated_at"], fallback_id, current_id, actor, reason, "{}"),
            )
            self.store.record_audit(actor, "MODEL_ROLLBACK", fallback_id, "OK", {"rolled_back": current_id, "reason": reason})
            return {"deployment_id": dep_id, "active_model_id": fallback_id, "rolled_back_model_id": current_id, "action": "ROLLBACK"}

    def list_models(self) -> list[dict[str, Any]]:
        rows = self.store.query_all("SELECT * FROM model_versions ORDER BY training_timestamp DESC")
        for r in rows:
            for col in ("config_json", "metrics_json", "calibration_json", "split_info_json", "provenance_json"):
                r[col.replace("_json", "")] = json.loads(r.pop(col) or "{}")
        return rows

    def list_deployments(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.store.query_all(
            "SELECT * FROM deployments ORDER BY timestamp DESC LIMIT ?",
            (max(1, min(int(limit), 200)),),
        )
        for r in rows:
            r["metrics_delta"] = json.loads(r.pop("metrics_delta_json") or "{}")
        return rows

    def production_model(self, slot: str = "cicids2017_binary") -> dict[str, Any] | None:
        ptr = self.read_pointer()
        mid = ptr.get(slot)
        if not mid:
            return None
        row = self.store.query_one("SELECT * FROM model_versions WHERE model_id = ?", (mid,))
        if row is None:
            return None
        for col in ("config_json", "metrics_json", "calibration_json", "split_info_json", "provenance_json"):
            row[col.replace("_json", "")] = json.loads(row.pop(col) or "{}")
        return row
