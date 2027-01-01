"""FastAPI REST and WebSocket endpoints for real-time network traffic monitoring."""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from backend.live.interfaces import check_capture_backend, discover_interfaces
from backend.live.monitor import LiveTrafficMonitor
from backend.live.rules import RuleConfig
from backend.mitre.mitre_mapper import MitreMapper

logger = logging.getLogger(__name__)
live_router = APIRouter(prefix="/api/live")

monitor = LiveTrafficMonitor()
_mitre = MitreMapper()


class RuleConfigInput(BaseModel):
    port_scan_min_ports: int = Field(default=5, ge=2, le=500)
    port_scan_window_s: float = Field(default=30.0, ge=5.0, le=600.0)
    min_conn_attempts: int = Field(default=5, ge=2, le=500)
    repeated_attempt_threshold: int = Field(default=10, ge=2, le=1000)
    common_port_repeated_threshold: int = Field(default=25, ge=5, le=2000)
    configured_dns_tcp_threshold: int = Field(default=80, ge=10, le=5000)
    high_freq_conn_threshold: int = Field(default=25, ge=5, le=5000)
    high_freq_single_dst_threshold: int = Field(default=25, ge=5, le=5000)
    high_freq_common_dst_threshold: int = Field(default=45, ge=10, le=5000)
    high_freq_min_distinct_ports: int = Field(default=5, ge=2, le=500)
    failed_conn_rst_threshold: int = Field(default=5, ge=2, le=500)
    syn_timeout_s: float = Field(default=5.0, ge=1.0, le=60.0)
    syn_anomaly_min_attempts: int = Field(default=10, ge=3, le=500)
    syn_anomaly_unanswered_ratio: float = Field(default=0.75, ge=0.3, le=1.0)
    abnormal_bytes_per_sec_threshold: int = Field(default=10_000_000, ge=100_000, le=5_000_000_000)
    icmp_burst_threshold: int = Field(default=40, ge=5, le=2000)
    alert_cooldown_s: float = Field(default=30.0, ge=1.0, le=300.0)


class StartLiveRequest(BaseModel):
    interface: Optional[str] = Field(default=None, max_length=64, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,63}$")
    rolling_window_s: int = Field(default=60, ge=10, le=600)
    target_ip: Optional[str] = Field(default=None, max_length=64)
    rules: Optional[RuleConfigInput] = None


class LabConfigInput(BaseModel):
    preferred_interface: Optional[str] = Field(default=None, max_length=64, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,63}$")
    rolling_window_s: Optional[int] = Field(default=None, ge=10, le=600)
    target_ip: Optional[str] = Field(default=None, max_length=64)
    authorized_lab_ips: Optional[list[str]] = Field(default=None, max_length=32)


@live_router.get("/interfaces")
def list_interfaces() -> dict[str, Any]:
    return {
        "interfaces": discover_interfaces(),
        "capture_backend": check_capture_backend(),
    }


@live_router.get("/status")
def get_live_status() -> dict[str, Any]:
    return monitor.snapshot()


@live_router.get("/health")
def get_live_health() -> dict[str, Any]:
    snap = monitor.snapshot()
    cap = check_capture_backend()
    return {
        "status": "ok" if cap["available"] and cap.get("permission_ok") is not False else "degraded",
        "running": snap["running"],
        "interface": snap["interface"],
        "uptime_seconds": snap["uptime_seconds"],
        "last_error": snap["last_error"],
        "capture_backend": cap,
        "capture_health": snap.get("capture_health", {}),
        "active_flows": snap["observed"]["active_flows"],
        "active_alerts": snap["rule_detection"]["active_alert_count"],
        "anomaly_detection": snap["anomaly_detection"],
    }


@live_router.get("/alerts")
def get_live_alerts(
    active_only: bool = Query(default=False),
    severity: Optional[str] = Query(default=None, pattern="^(LOW|MEDIUM|HIGH|CRITICAL)$"),
    category: Optional[str] = Query(default=None, max_length=64),
    limit: int = Query(default=100, ge=1, le=200),
) -> dict[str, Any]:
    snap = monitor.snapshot()
    rd = snap["rule_detection"]
    alerts = rd["alerts"]
    if active_only:
        alerts = [a for a in alerts if a.get("active")]
    if severity:
        alerts = [a for a in alerts if str(a.get("severity", "")).upper() == severity]
    if category:
        alerts = [a for a in alerts if a.get("detection_category") == category]
    alerts = alerts[:limit]
    return {
        "method": "RULE_BASED",
        "rolling_window_s": snap["rolling_window_s"],
        "active_alert_count": rd["active_alert_count"],
        "resolved_alert_count": rd["resolved_alert_count"],
        "cumulative_alert_count": rd["cumulative_alert_count"],
        "rolling_suspicious_flow_count": rd["rolling_suspicious_flow_count"],
        "cumulative_suspicious_flow_count": rd["cumulative_suspicious_flow_count"],
        "rolling_category_counts": rd["rolling_category_counts"],
        "category_counts": rd["category_counts"],
        "diagnostics": rd["diagnostics"],
        "alerts": alerts,
    }


@live_router.get("/rules")
def get_rule_config() -> dict[str, Any]:
    return {"config": monitor._rules.config.to_dict()}


@live_router.put("/rules")
def update_rule_config(req: RuleConfigInput) -> dict[str, Any]:
    rc = RuleConfig(**req.model_dump())
    return {"status": "updated", "config": monitor.update_rules(rc)}


@live_router.get("/config")
def get_lab_config() -> dict[str, Any]:
    return {
        "config": monitor.get_lab_config(),
        "anomaly_detection": monitor.anomaly_status(),
    }


@live_router.put("/config")
def update_lab_config(req: LabConfigInput) -> dict[str, Any]:
    try:
        updated = monitor.update_lab_config(
            preferred_interface=req.preferred_interface,
            rolling_window_s=req.rolling_window_s,
            target_ip=req.target_ip,
            authorized_lab_ips=req.authorized_lab_ips,
        )
        return {"status": "updated", "config": updated}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@live_router.get("/anomaly/status")
def get_anomaly_status() -> dict[str, Any]:
    return monitor.anomaly_status()


@live_router.post("/start")
def start_live_monitor(req: StartLiveRequest) -> dict[str, Any]:
    try:
        rc = RuleConfig(**req.rules.model_dump()) if req.rules is not None else None
        return monitor.start(
            interface=req.interface,
            rolling_window_s=req.rolling_window_s,
            rule_config=rc,
            target_ip=req.target_ip,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to start live monitor")
        raise HTTPException(status_code=500, detail=f"Capture start failed: {exc}") from exc


@live_router.post("/stop")
def stop_live_monitor() -> dict[str, Any]:
    return monitor.stop()


@live_router.post("/reset")
def reset_live_monitor() -> dict[str, Any]:
    return monitor.reset()


@live_router.get("/logs")
def get_live_logs(limit: int = Query(default=100, ge=1, le=250)) -> dict[str, Any]:
    return {"logs": monitor.get_logs(limit=limit)}


@live_router.get("/mitre")
def get_live_mitre_mappings() -> dict[str, Any]:
    snap = monitor.snapshot()
    mappings = []
    for alert in snap["rule_detection"]["alerts"]:
        m = _mitre.map_rule_alert(alert)
        if m is not None:
            mappings.append(m)
    return {
        "total_mappings": len(mappings),
        "mappings": mappings,
        "note": (
            "Mappings reflect candidate MITRE ATT&CK behavioral similarities grounded ONLY in "
            "live RULE_BASED alert evidence — they never prove malicious intent or confirmed attacker technique use."
        ),
    }


@live_router.get("/forecast-readiness")
def get_live_forecast_readiness() -> dict[str, Any]:
    return monitor.forecast_readiness(required_minutes=15)


@live_router.websocket("/ws")
async def live_websocket(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            await ws.send_json(monitor.snapshot())
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.debug("Live WebSocket closed: %s", exc)
