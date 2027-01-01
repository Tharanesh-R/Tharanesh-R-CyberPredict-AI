"""Optional API-key authentication & authorization for privileged operations.

Security behavior:
- When `CYBERPREDICT_API_KEY` is configured in the environment, privileged
  operations (capture controls, sample verification, training, deployment,
  rollback, config changes, DB backups) strictly require a matching `X-API-Key`
  header verified with constant-time `hmac.compare_digest`.
- When `CYBERPREDICT_API_KEY` is unset (offline single-host lab demo), only
  loopback clients (`127.0.0.1`, `::1`, `testclient`) are permitted for
  privileged actions; remote LAN callers receive HTTP 403 unless a key is set.
- Every privileged check records an audit event without ever logging secrets.
"""
from __future__ import annotations

import hmac
import os
from typing import Any

from fastapi import Header, HTTPException, Request

from backend.storage.database import get_store

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


def get_configured_api_key() -> str:
    return os.getenv("CYBERPREDICT_API_KEY", "").strip()


def auth_mode_summary() -> dict[str, Any]:
    configured = bool(get_configured_api_key())
    return {
        "api_key_configured": configured,
        "mode": "api_key_enforced" if configured else "local_loopback_only_demo",
        "note": (
            "Privileged endpoints require X-API-Key header."
            if configured
            else "CYBERPREDICT_API_KEY is unset; privileged operations are restricted to loopback (127.0.0.1)."
        ),
    }


def require_privileged_access(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> str:
    """FastAPI dependency guarding privileged CyberPredict operations."""
    configured_key = get_configured_api_key()
    client_host = request.client.host if request.client else "unknown"
    path = request.url.path

    if configured_key:
        if not x_api_key or not hmac.compare_digest(x_api_key, configured_key):
            get_store().record_audit(
                actor=f"unauth:{client_host}",
                action="PRIVILEGED_ACCESS",
                resource=path,
                status="DENIED",
                detail={"reason": "invalid_or_missing_api_key"},
            )
            raise HTTPException(
                status_code=401,
                detail="Valid X-API-Key header is required for this privileged operation.",
            )
        return f"api_key:{client_host}"

    if client_host not in _LOOPBACK_HOSTS:
        get_store().record_audit(
            actor=f"remote:{client_host}",
            action="PRIVILEGED_ACCESS",
            resource=path,
            status="DENIED",
            detail={"reason": "remote_client_without_api_key"},
        )
        raise HTTPException(
            status_code=403,
            detail=(
                "Remote privileged operations require CYBERPREDICT_API_KEY to be set on the server."
            ),
        )
    return f"local:{client_host}"
