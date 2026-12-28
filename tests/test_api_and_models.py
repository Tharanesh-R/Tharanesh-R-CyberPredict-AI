"""Comprehensive tests for Phases 3–7: models, forecasting, XAI, MITRE, and FastAPI endpoints."""
from __future__ import annotations

import json

from fastapi.testclient import TestClient

from backend.app.config import EXPERIMENTS_DIR, REPORTS_DIR, TRAINED_MODELS_DIR
from backend.main import app


def test_phase3_to_6_artifacts_exist() -> None:
    assert (EXPERIMENTS_DIR / "phase3_detection_baselines.json").exists()
    assert (EXPERIMENTS_DIR / "phase3_forecast_baselines.json").exists()
    assert (EXPERIMENTS_DIR / "phase4_temporal_models.json").exists()
    assert (EXPERIMENTS_DIR / "phase5_calibration_multistep.json").exists()
    assert (EXPERIMENTS_DIR / "phase6_explainability.json").exists()
    assert (REPORTS_DIR / "phase3_baselines_report.md").exists()
    assert (REPORTS_DIR / "phase4_5_temporal_report.md").exists()
    assert (REPORTS_DIR / "phase6_explainability_report.md").exists()
    assert (TRAINED_MODELS_DIR / "detection_cicids" / "binary_detector.joblib").exists()
    assert (TRAINED_MODELS_DIR / "detection_ton_iot" / "binary_detector.joblib").exists()
    temporal_pts = list((TRAINED_MODELS_DIR / "temporal").glob("*.pt"))
    assert len(temporal_pts) == 6, f"Expected 6 temporal checkpoints, got {len(temporal_pts)}"


def test_metrics_integrity_no_fake_values() -> None:
    det = json.loads((EXPERIMENTS_DIR / "phase3_detection_baselines.json").read_text())
    assert det["ton_iot"]["is_temporal_suitable"] is False
    assert det["cicids2017"]["is_forecasting"] is False

    fc = json.loads((EXPERIMENTS_DIR / "phase3_forecast_baselines.json").read_text())
    assert fc["is_forecasting"] is True
    for name, m in fc["protocol_f1_cross_day"]["models"].items():
        assert 0.0 <= m["avg_f1"] <= 1.0, f"Invalid F1 for {name}"
        assert 0.0 <= m["avg_brier"] <= 1.0, f"Invalid Brier for {name}"

    tm = json.loads((EXPERIMENTS_DIR / "phase4_temporal_models.json").read_text())
    assert tm["selected_cross_day_model"] in {"gru", "lstm", "transformer"}
    assert tm["selected_within_block_model"] in {"gru", "lstm", "transformer"}


def test_all_rest_api_endpoints() -> None:
    client = TestClient(app)

    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["offline_ready"] is True
    assert r.json()["xgboost"] is not None
    assert r.json()["shap"] is not None

    r = client.get("/api/overview")
    assert r.status_code == 200
    ov = r.json()
    assert ov["total_flows_analyzed"] == 2_830_743
    assert ov["total_windows_1min"] == 2454
    assert ov["live_forecast_preview"] is not None

    r = client.get("/api/datasets")
    assert r.status_code == 200
    ds = r.json()["datasets"]
    assert any(d["id"] == "cicids2017" and d["is_temporal_suitable"] for d in ds)
    assert any(d["id"] == "ton_iot" and not d["is_temporal_suitable"] for d in ds)

    r = client.get("/api/traffic/timeline?day_index=4")
    assert r.status_code == 200
    assert r.json()["total_points"] > 400

    r = client.get("/api/detection/samples?limit=10")
    assert r.status_code == 200
    samples = r.json()["samples"]
    assert len(samples) == 10

    idx = samples[0]["sample_index"]
    r = client.post("/api/detect", json={"sample_index": idx, "dataset": "cicids2017"})
    assert r.status_code == 200
    assert 0.0 <= r.json()["attack_probability"] <= 1.0

    r = client.get("/api/forecast/demo-events")
    assert r.status_code == 200
    events = r.json()["events"]
    assert len(events) >= 5

    r = client.get(f"/api/forecast?window_index={events[-2]['window_index']}&protocol=cross_day")
    assert r.status_code == 200
    fc = r.json()
    assert len(fc["forecast_steps"]) == 5
    assert len(fc["temporal_attention"]) == 15
    assert abs(sum(a["weight"] for a in fc["temporal_attention"]) - 1.0) < 0.02

    r = client.get("/api/models/metrics")
    assert r.status_code == 200
    assert r.json()["temporal_models"] is not None

    r = client.get("/api/explainability")
    assert r.status_code == 200
    assert len(r.json()["global_detection_shap"]) >= 10

    r = client.post("/api/explainability/flow", json={"sample_index": idx})
    assert r.status_code == 200
    assert len(r.json()["top_contributions"]) == 10

    r = client.get("/api/mitre")
    assert r.status_code == 200
    assert r.json()["total_mappings"] >= 15

    r = client.post("/api/mitre/map", json={"stage": "Benign", "probability": 0.9})
    assert r.status_code == 200
    assert r.json()["assigned"] is False

    r = client.post(
        "/api/mitre/map",
        json={"stage": "Reconnaissance", "probability": 0.85, "indicators": {"unique_dst_ports": 120, "dst_port_entropy": 5.2}},
    )
    assert r.status_code == 200
    assert r.json()["assigned"] is True
    assert r.json()["techniques"][0]["technique_id"] == "T1046"

    r = client.post("/api/preprocess")
    assert r.status_code == 200
    assert r.json()["status"] == "ready"
