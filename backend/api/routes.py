"""REST API routes for CyberPredict AI (SIH26153).

Every metric, prediction, explanation, and traffic series returned by these
endpoints is computed directly from real local datasets and trained models.
"""
from __future__ import annotations

import json
import logging
import platform
import shutil
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from backend.api.schemas import (
    DatasetInspectRequest,
    FlowPredictRequest,
    MitreMapRequest,
    TrainRequest,
)
from backend.app.config import (
    EXPERIMENTS_DIR,
    PROCESSED_CICIDS_DIR,
    PROCESSED_TON_IOT_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    STAGE_ORDER,
    TRAINED_MODELS_DIR,
)
from backend.explainability.explainer import explain_single_flow_vector
from backend.forecasting.forecaster import TemporalForecastEngine
from backend.mitre.mitre_mapper import MitreMapper
from backend.models.registry import (
    EXPERIMENTAL_CONTEXT,
    REGISTRY_SCHEMA_VERSION,
    inspect_existing_models,
    summarize_prediction_confidence,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")

UPLOADS_DIR = PROJECT_ROOT / "datasets" / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

_forecast_engine = TemporalForecastEngine()
_mitre_mapper = MitreMapper()
_model_cache: dict[str, Any] = {}
_flow_sample_cache: pd.DataFrame | None = None


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Artifact not found: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _get_cicids_detector(kind: str = "binary") -> dict[str, Any]:
    key = f"cicids_{kind}"
    if key not in _model_cache:
        fname = "binary_detector.joblib" if kind == "binary" else "stage_detector.joblib"
        p = TRAINED_MODELS_DIR / "detection_cicids" / fname
        if not p.exists():
            raise HTTPException(status_code=503, detail=f"Trained detector missing: {p.name}")
        _model_cache[key] = joblib.load(p)
    return _model_cache[key]


def _get_ton_iot_detector(kind: str = "binary") -> dict[str, Any]:
    key = f"ton_iot_{kind}"
    if key not in _model_cache:
        fname = "binary_detector.joblib" if kind == "binary" else "type_detector.joblib"
        p = TRAINED_MODELS_DIR / "detection_ton_iot" / fname
        if not p.exists():
            raise HTTPException(status_code=503, detail="ToN-IoT detector not trained")
        _model_cache[key] = joblib.load(p)
    return _model_cache[key]


def _get_flow_sample() -> pd.DataFrame:
    global _flow_sample_cache
    if _flow_sample_cache is None:
        p = PROCESSED_CICIDS_DIR / "cicids2017_flows_sample.csv"
        if not p.exists():
            raise HTTPException(status_code=404, detail="Processed CIC-IDS2017 flow sample not found")
        _flow_sample_cache = pd.read_csv(p, low_memory=False)
    return _flow_sample_cache


@router.get("/health")
def health() -> dict[str, Any]:
    import sklearn
    import torch

    mem_total_mb = None
    mem_avail_mb = None
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        kv = {}
        for line in meminfo.read_text().splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                val = parts[1].strip().split()[0]
                if val.isdigit():
                    kv[parts[0].strip()] = int(val)
        if "MemTotal" in kv:
            mem_total_mb = round(kv["MemTotal"] / 1024.0, 1)
        if "MemAvailable" in kv:
            mem_avail_mb = round(kv["MemAvailable"] / 1024.0, 1)

    has_xgb = False
    xgb_ver = None
    try:
        import xgboost

        has_xgb = True
        xgb_ver = xgboost.__version__
    except Exception:
        pass

    has_shap = False
    shap_ver = None
    try:
        import shap

        has_shap = True
        shap_ver = shap.__version__
    except Exception:
        pass

    temporal_ckpts = sorted(p.name for p in (TRAINED_MODELS_DIR / "temporal").glob("*.pt")) if (TRAINED_MODELS_DIR / "temporal").exists() else []
    det_files = sorted(p.name for p in (TRAINED_MODELS_DIR / "detection_cicids").glob("*.joblib")) if (TRAINED_MODELS_DIR / "detection_cicids").exists() else []

    return {
        "status": "ok",
        "project": "CyberPredict AI (SIH26153)",
        "offline_ready": True,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "sklearn": sklearn.__version__,
        "xgboost": xgb_ver if has_xgb else None,
        "shap": shap_ver if has_shap else None,
        "memory_total_mb": mem_total_mb,
        "memory_available_mb": mem_avail_mb,
        "trained_temporal_checkpoints": temporal_ckpts,
        "trained_detection_models": det_files,
        "datasets_ready": {
            "cicids2017_windows": (PROCESSED_CICIDS_DIR / "cicids2017_windows_1min.csv").exists(),
            "cicids2017_flows": (PROCESSED_CICIDS_DIR / "cicids2017_flows_sample.csv").exists(),
            "ton_iot_static": (PROCESSED_TON_IOT_DIR / "ton_iot_clean.csv").exists(),
        },
    }


@router.get("/overview")
def overview() -> dict[str, Any]:
    cic_meta = _read_json(PROCESSED_CICIDS_DIR / "cicids2017_metadata.json")
    ton_meta = _read_json(PROCESSED_TON_IOT_DIR / "ton_iot_metadata.json")

    det_exp = _read_json(EXPERIMENTS_DIR / "phase3_detection_baselines.json") if (EXPERIMENTS_DIR / "phase3_detection_baselines.json").exists() else {}
    fc_exp = _read_json(EXPERIMENTS_DIR / "phase3_forecast_baselines.json") if (EXPERIMENTS_DIR / "phase3_forecast_baselines.json").exists() else {}
    temp_exp = _read_json(EXPERIMENTS_DIR / "phase4_temporal_models.json") if (EXPERIMENTS_DIR / "phase4_temporal_models.json").exists() else {}

    best_cd_arch = temp_exp.get("selected_cross_day_model")
    best_cd_metrics = None
    if best_cd_arch and "cross_day" in temp_exp:
        m = temp_exp["cross_day"]["models"][best_cd_arch]["test_calibrated"]
        best_cd_metrics = {
            "model": f"{best_cd_arch.upper()} (Temporal World Model)",
            "avg_f1": m["avg_f1"],
            "avg_pr_auc": m["avg_pr_auc"],
            "avg_roc_auc": m["avg_roc_auc"],
            "avg_brier": m["avg_brier"],
            "avg_ece": m["avg_ece"],
            "avg_intensity_mae": m["avg_intensity_mae"],
        }

    # Default forecast snapshot at real PortScan->DDoS window for overview card
    live_preview = None
    try:
        live_preview = _forecast_engine.forecast_at_window(window_index=None, protocol="cross_day")
    except Exception as exc:
        logger.warning("Overview live forecast unavailable: %s", exc)

    best_det_name = det_exp.get("cicids2017", {}).get("static_binary", {}).get("best_model")
    best_det_test = (
        det_exp.get("cicids2017", {})
        .get("static_binary", {})
        .get("models", {})
        .get(best_det_name, {})
        .get("test")
        if best_det_name
        else None
    )

    return {
        "total_flows_analyzed": cic_meta["total_valid_rows"],
        "total_attack_flows": cic_meta["total_attack_flows"],
        "total_benign_flows": cic_meta["total_benign_flows"],
        "attack_rate": cic_meta["attack_rate"],
        "total_windows_1min": cic_meta["window_count"],
        "attack_windows": cic_meta["window_attack_count"],
        "ton_iot_clean_rows": ton_meta["clean_rows"],
        "global_labels": cic_meta["global_labels"],
        "stage_window_counts": cic_meta["window_active_stage_counts"],
        "stage_flow_counts": cic_meta["global_stage_flow_counts"],
        "best_detection": {
            "model": best_det_name,
            "metrics": best_det_test,
        }
        if best_det_test
        else None,
        "best_temporal_forecast": best_cd_metrics,
        "baseline_xgb_forecast": (
            fc_exp.get("protocol_f1_cross_day", {}).get("models", {}).get("XGBoost")
            if fc_exp
            else None
        ),
        "live_forecast_preview": {
            "timestamp": live_preview["timestamp"],
            "session_name": live_preview["session_name"],
            "current_stage": live_preview["current_state"]["active_stage"],
            "peak_future_probability": live_preview["summary"]["peak_future_probability"],
            "any_attack_nextK_probability": live_preview["summary"]["any_attack_nextK_probability"],
            "overall_risk_level": live_preview["summary"]["overall_risk_level"],
            "progression_chain": live_preview["summary"]["progression_chain"],
            "model_arch": live_preview["model_arch"],
        }
        if live_preview
        else None,
        "temporal_caveats": cic_meta["temporal_caveats"],
    }


@router.get("/datasets")
def list_datasets() -> dict[str, Any]:
    cic_meta = _read_json(PROCESSED_CICIDS_DIR / "cicids2017_metadata.json")
    ton_meta = _read_json(PROCESSED_TON_IOT_DIR / "ton_iot_metadata.json")
    uploads = [
        {"name": p.name, "size_bytes": p.stat().st_size}
        for p in sorted(UPLOADS_DIR.iterdir())
        if p.is_file()
    ]
    return {
        "datasets": [
            {
                "id": "cicids2017",
                "name": cic_meta["dataset"],
                "role": "Primary Temporal Forecasting & Attack Detection",
                "is_temporal_suitable": True,
                "resolution": cic_meta["temporal_resolution"],
                "valid_rows": cic_meta["total_valid_rows"],
                "window_count": cic_meta["window_count"],
                "attack_flows": cic_meta["total_attack_flows"],
                "attack_rate": cic_meta["attack_rate"],
                "sessions": cic_meta["sessions"],
                "labels": cic_meta["global_labels"],
                "nan_counts": cic_meta["global_nan_counts"],
                "inf_counts": cic_meta["global_inf_counts"],
                "caveats": cic_meta["temporal_caveats"],
                "rare_class_limitations": cic_meta["rare_class_limitations"],
            },
            {
                "id": "ton_iot",
                "name": ton_meta["dataset"],
                "role": "Static Attack Detection & Cross-Dataset Evaluation ONLY",
                "is_temporal_suitable": False,
                "ordering_warning": ton_meta["ordering_warning"],
                "raw_rows": ton_meta["raw_rows"],
                "clean_rows": ton_meta["clean_rows"],
                "duplicates_removed": ton_meta["duplicates_removed"],
                "attack_types": ton_meta["attack_type_counts"],
                "numeric_features": ton_meta["numeric_feature_columns"],
                "categorical_features": ton_meta["categorical_feature_columns"],
                "excluded_columns": ton_meta["excluded_columns"],
            },
        ],
        "uploads": uploads,
    }


@router.post("/datasets/upload")
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    safe_name = Path(file.filename).name
    suffix = Path(safe_name).suffix.lower()
    if suffix not in {".csv", ".pcap", ".pcapng", ".json"}:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type {suffix!r}. Allowed: .csv, .pcap, .pcapng, .json",
        )
    dest = UPLOADS_DIR / safe_name
    max_bytes = 50 * 1024 * 1024  # 50 MB guard for low-RAM host
    written = 0
    with open(dest, "wb") as out:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > max_bytes:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="Upload exceeds 50 MB host safety limit")
            out.write(chunk)

    summary: dict[str, Any] = {"filename": safe_name, "size_bytes": written, "type": suffix}
    if suffix == ".csv":
        try:
            df = pd.read_csv(dest, nrows=200)
            summary["columns"] = list(df.columns)
            summary["preview_rows"] = len(df)
            summary["has_timestamp_candidate"] = any(
                k in c.lower() for c in df.columns for k in ("time", "date", "stamp")
            )
            summary["missing_in_preview"] = {k: int(v) for k, v in df.isna().sum().items() if v > 0}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}") from exc
    return {"status": "uploaded", "summary": summary}


@router.post("/datasets/inspect")
def inspect_dataset(req: DatasetInspectRequest) -> dict[str, Any]:
    if req.name == "cicids2017":
        return _read_json(PROCESSED_CICIDS_DIR / "cicids2017_metadata.json")
    if req.name == "ton_iot":
        return _read_json(PROCESSED_TON_IOT_DIR / "ton_iot_metadata.json")
    target = UPLOADS_DIR / Path(req.name).name
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Dataset {req.name!r} not found")
    if target.suffix.lower() == ".csv":
        df = pd.read_csv(target, nrows=500)
        return {
            "name": target.name,
            "size_bytes": target.stat().st_size,
            "columns": list(df.columns),
            "dtypes": {c: str(t) for c, t in df.dtypes.items()},
            "preview_rows": len(df),
            "missing_in_preview": {c: int(v) for c, v in df.isna().sum().items() if v > 0},
        }
    return {"name": target.name, "size_bytes": target.stat().st_size, "type": target.suffix}


@router.post("/preprocess")
def preprocess_status() -> dict[str, Any]:
    """Return status of preprocessed artifacts (original datasets remain read-only)."""
    p = REPORTS_DIR / "phase2_preprocessing_summary.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Preprocessing summary not generated yet")
    data = json.loads(p.read_text(encoding="utf-8"))
    return {
        "status": "ready",
        "runtime_seconds": data["runtime_seconds"],
        "peak_rss_mb": data["peak_rss_mb"],
        "cicids_valid_rows": data["cicids2017"]["total_valid_rows"],
        "cicids_windows": data["cicids2017"]["window_count"],
        "ton_iot_clean_rows": data["ton_iot"]["clean_rows"],
        "message": "Preprocessed datasets are verified and cached locally. Re-run CLI `python -m backend.preprocessing.run_preprocessing` to rebuild.",
    }


@router.get("/traffic/timeline")
def traffic_timeline(
    day_index: Optional[int] = Query(default=None, ge=0, le=4),
    session_id: Optional[int] = Query(default=None, ge=0, le=7),
    downsample: int = Query(default=1, ge=1, le=10),
) -> dict[str, Any]:
    df = _forecast_engine.load_windows()
    sub = df
    if day_index is not None:
        sub = sub[sub["day_index"] == day_index]
    if session_id is not None:
        sub = sub[sub["session_id"] == session_id]
    if downsample > 1 and len(sub) > downsample:
        sub = sub.iloc[::downsample]

    points = []
    for idx, r in sub.iterrows():
        points.append(
            {
                "window_index": int(idx),
                "timestamp": str(r["timestamp"]),
                "session_id": int(r["session_id"]),
                "session_name": str(r["session_name"]),
                "day_index": int(r["day_index"]),
                "flow_count": int(r["flow_count"]),
                "benign_count": int(r["benign_count"]),
                "attack_count": int(r["attack_count"]),
                "attack_ratio": round(float(r["attack_ratio"]), 4),
                "is_attack_window": int(r["is_attack_window"]),
                "active_stage": str(r["active_attack_stage"]),
                "dominant_label": str(r["dominant_label"]),
                "flow_bytes_s_mean": round(float(r["flow_bytes_s_mean"]), 2),
                "flow_pkts_s_mean": round(float(r["flow_packets_s_mean"]), 2),
                "dst_port_entropy": round(float(r["dst_port_entropy"]), 3),
                "unique_dst_ports": int(r["unique_dst_ports"]),
                "syn_rate": round(float(r["syn_rate"]), 4),
                "rst_rate": round(float(r["rst_rate"]), 4),
                "y_any_attack_nextK": int(r["y_any_attack_nextK"]) if pd.notna(r["y_any_attack_nextK"]) else None,
            }
        )
    return {
        "total_points": len(points),
        "available_sessions": sorted(df["session_name"].unique().tolist()),
        "points": points,
    }


@router.get("/detection/samples")
def detection_samples(
    stage: Optional[str] = Query(default=None),
    limit: int = Query(default=40, ge=5, le=200),
) -> dict[str, Any]:
    df = _get_flow_sample()
    sub = df if not stage else df[df["stage"] == stage]
    if sub.empty:
        return {"total_available": 0, "samples": []}

    # Evenly spaced across chronological sample for diversity
    sel = np.linspace(0, len(sub) - 1, num=min(limit, len(sub)), dtype=int)
    chosen = sub.iloc[sel]

    bin_bundle = _get_cicids_detector("binary")
    stg_bundle = _get_cicids_detector("stage")
    feat_cols = bin_bundle["feature_columns"]
    X = np.clip(bin_bundle["preprocessor"].transform(chosen[feat_cols].to_numpy(dtype=np.float32)), -1e4, 1e4)
    probs = bin_bundle["model"].predict_proba(X)[:, 1]
    stg_probs = stg_bundle["model"].predict_proba(X)
    stg_names = stg_bundle["class_names"]

    rows = []
    for i, (orig_idx, r) in enumerate(chosen.iterrows()):
        p = float(probs[i])
        ps_idx = int(np.argmax(stg_probs[i]))
        pred_stage = stg_names[ps_idx]
        rows.append(
            {
                "sample_index": int(orig_idx),
                "timestamp": str(r["timestamp_iso"]),
                "session_id": int(r["session_id"]),
                "dst_port": int(r["Destination Port"]) if pd.notna(r["Destination Port"]) else 0,
                "protocol": int(r["Protocol"]) if pd.notna(r["Protocol"]) else 0,
                "flow_duration": round(float(r["Flow Duration"]), 2) if pd.notna(r["Flow Duration"]) else 0.0,
                "flow_bytes_s": round(float(r["Flow Bytes/s"]), 2) if pd.notna(r["Flow Bytes/s"]) else 0.0,
                "flow_pkts_s": round(float(r["Flow Packets/s"]), 2) if pd.notna(r["Flow Packets/s"]) else 0.0,
                "true_label": str(r["Label"]),
                "true_stage": str(r["stage"]),
                "attack_probability": round(p, 4),
                "predicted_binary": "ATTACK" if p >= 0.5 else "BENIGN",
                "predicted_stage": pred_stage,
                "stage_confidence": round(float(stg_probs[i, ps_idx]), 4),
                "is_correct": (int(p >= 0.5) == int(r["binary_label"])),
            }
        )
    return {
        "model_binary": bin_bundle["model_name"],
        "model_stage": stg_bundle["model_name"],
        "total_available": int(len(sub)),
        "samples": rows,
    }


@router.post("/detect")
def detect_flow(req: FlowPredictRequest) -> dict[str, Any]:
    if req.dataset == "ton_iot":
        if req.features is None:
            raise HTTPException(status_code=400, detail="Provide `features` dict for ToN-IoT inference")
        bundle = _get_ton_iot_detector("binary")
        threshold = float(bundle.get("decision_threshold", 0.5))
        row_df = pd.DataFrame([{c: req.features.get(c, np.nan) for c in bundle["feature_columns"]}])
        X = bundle["preprocessor"].transform(row_df)
        prob = float(bundle["model"].predict_proba(X)[0, 1])
        return {
            "schema_version": REGISTRY_SCHEMA_VERSION,
            "dataset": "ToN-IoT (Static Detection Only)",
            "kind": "current_flow_detection",
            "evaluation_context": EXPERIMENTAL_CONTEXT,
            "model": bundle["model_name"],
            "attack_probability": round(prob, 4),
            "predicted_label": "ATTACK" if prob >= threshold else "BENIGN",
            "decision_threshold": round(threshold, 4),
            "confidence_summary": summarize_prediction_confidence(
                attack_probability=prob,
                threshold=threshold,
                evaluation_context=EXPERIMENTAL_CONTEXT,
            ),
            "warning": "Static detection only; ToN-IoT lacks timestamps for forecasting.",
        }

    bin_bundle = _get_cicids_detector("binary")
    stg_bundle = _get_cicids_detector("stage")
    feat_cols = bin_bundle["feature_columns"]
    true_label = None
    true_stage = None
    ts = None

    if req.sample_index is not None:
        df = _get_flow_sample()
        if req.sample_index >= len(df):
            raise HTTPException(status_code=404, detail=f"sample_index out of range (max {len(df)-1})")
        row = df.iloc[req.sample_index]
        raw_vec = row[feat_cols].to_numpy(dtype=np.float32).reshape(1, -1)
        true_label = str(row["Label"])
        true_stage = str(row["stage"])
        ts = str(row["timestamp_iso"])
        feat_dict = {c: (float(row[c]) if pd.notna(row[c]) else 0.0) for c in feat_cols}
    elif req.features is not None:
        raw_vec = np.array([[float(req.features.get(c, np.nan)) for c in feat_cols]], dtype=np.float32)
        feat_dict = req.features
    else:
        raise HTTPException(status_code=400, detail="Provide either `sample_index` or `features`")

    X = np.clip(bin_bundle["preprocessor"].transform(raw_vec).astype(np.float32), -1e4, 1e4)
    atk_prob = float(bin_bundle["model"].predict_proba(X)[0, 1])
    stg_probs = stg_bundle["model"].predict_proba(X)[0]
    stg_names = stg_bundle["class_names"]
    pred_stage = stg_names[int(np.argmax(stg_probs))]

    threshold = float(bin_bundle.get("decision_threshold", 0.5))
    stage_prob_map = {stg_names[i]: round(float(stg_probs[i]), 4) for i in range(len(stg_names))}
    mitre = _mitre_mapper.map_stage_with_evidence(
        stage=pred_stage if atk_prob >= threshold else "Benign",
        probability=atk_prob,
        indicators={
            "syn_rate": float(feat_dict.get("SYN Flag Count", 0.0)),
            "rst_rate": float(feat_dict.get("RST Flag Count", 0.0)),
        },
    )
    return {
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "dataset": "CIC-IDS2017",
        "kind": "current_flow_detection",
        "evaluation_context": EXPERIMENTAL_CONTEXT,
        "model_binary": bin_bundle["model_name"],
        "model_stage": stg_bundle["model_name"],
        "decision_threshold": round(threshold, 4),
        "timestamp": ts,
        "true_label": true_label,
        "true_stage": true_stage,
        "attack_probability": round(atk_prob, 4),
        "predicted_label": "ATTACK" if atk_prob >= threshold else "BENIGN",
        "predicted_stage": pred_stage,
        "stage_probabilities": stage_prob_map,
        "confidence_summary": summarize_prediction_confidence(
            attack_probability=atk_prob,
            threshold=threshold,
            stage_probabilities=stage_prob_map,
            evaluation_context=EXPERIMENTAL_CONTEXT,
        ),
        "mitre_mapping": mitre,
    }


@router.get("/forecast")
def forecast(
    window_index: Optional[int] = Query(default=None, ge=0),
    arch: Optional[str] = Query(default=None, pattern="^(gru|gru_v2|lstm|transformer)$"),
    protocol: str = Query(default="cross_day", pattern="^(cross_day|within_block)$"),
    compute_saliency: bool = Query(default=True),
) -> dict[str, Any]:
    try:
        res = _forecast_engine.forecast_at_window(
            window_index=window_index,
            arch=arch,
            protocol=protocol,
            compute_saliency=compute_saliency,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    # Grounded MITRE mapping for the highest-risk predicted future stage
    peak_step = max(res["forecast_steps"], key=lambda s: s["attack_probability"])
    cur = res["current_state"]
    res["mitre_forecast_mapping"] = _mitre_mapper.map_stage_with_evidence(
        stage=peak_step["predicted_stage"],
        probability=peak_step["attack_probability"],
        indicators={
            "unique_dst_ports": float(cur["unique_dst_ports"]),
            "dst_port_entropy": float(cur["dst_port_entropy"]),
            "syn_rate": float(cur["syn_rate"]),
            "rst_rate": float(cur["rst_rate"]),
            "flow_count": float(cur["flow_count"]),
        },
    )
    return res


@router.get("/forecast/demo-events")
def forecast_demo_events() -> dict[str, Any]:
    """Curated REAL historical windows across CIC-IDS2017 for offline demo replay."""
    df = _forecast_engine.load_windows()
    full = df[df["has_full_horizon"] == 1]

    def _pick(mask: pd.Series, title: str, desc: str, pos: str = "first") -> dict[str, Any] | None:
        sub = full[mask]
        if sub.empty:
            return None
        idx = int(sub.index[0] if pos == "first" else sub.index[len(sub) // 2])
        r = df.loc[idx]
        return {
            "window_index": idx,
            "title": title,
            "description": desc,
            "timestamp": str(r["timestamp"]),
            "session_name": str(r["session_name"]),
            "active_stage": str(r["active_attack_stage"]),
            "dominant_label": str(r["dominant_label"]),
            "attack_ratio": round(float(r["attack_ratio"]), 4),
            "flow_count": int(r["flow_count"]),
        }

    candidates = [
        _pick(full["dominant_label"] == "BENIGN", "Baseline Benign (Monday)", "Normal enterprise traffic with zero attack activity.", "mid"),
        _pick(full["active_attack_stage"] == "BruteForce", "Tuesday Brute Force Onset", "FTP/SSH-Patator credential guessing window.", "mid"),
        _pick(full["dominant_label"] == "DoS Hulk", "Wednesday DoS Hulk Surge", "High-volume HTTP endpoint DoS wave.", "mid"),
        _pick(full["active_attack_stage"] == "WebAttack", "Thursday Web Attack", "Web Brute Force / XSS activity against app server.", "mid"),
        _pick(full["dominant_label"] == "Bot", "Friday Morning Botnet C2", "Periodic Bot beaconing window (test day).", "mid"),
        _pick(full["dominant_label"] == "PortScan", "Friday PortScan → DDoS Lead-In", "Pre-DDoS reconnaissance scan on test day.", "mid"),
        _pick(full["dominant_label"] == "DDoS", "Friday DDoS Flood Peak", "Sustained DDoS flood following PortScan.", "first"),
    ]
    return {"events": [c for c in candidates if c is not None]}


@router.get("/models/metrics")
def model_metrics() -> dict[str, Any]:
    return {
        "evaluation_context": EXPERIMENTAL_CONTEXT,
        "disclaimer": (
            "All metrics reported here are experimental offline benchmark results on "
            "CIC-IDS2017 / ToN-IoT splits, not live real-world SOC performance."
        ),
        "detection_baselines": _read_json(EXPERIMENTS_DIR / "phase3_detection_baselines.json")
        if (EXPERIMENTS_DIR / "phase3_detection_baselines.json").exists()
        else None,
        "forecast_baselines": _read_json(EXPERIMENTS_DIR / "phase3_forecast_baselines.json")
        if (EXPERIMENTS_DIR / "phase3_forecast_baselines.json").exists()
        else None,
        "temporal_models": _read_json(EXPERIMENTS_DIR / "phase4_temporal_models.json")
        if (EXPERIMENTS_DIR / "phase4_temporal_models.json").exists()
        else None,
        "calibration": _read_json(EXPERIMENTS_DIR / "phase5_calibration_multistep.json")
        if (EXPERIMENTS_DIR / "phase5_calibration_multistep.json").exists()
        else None,
        "stage_order": STAGE_ORDER,
    }


@router.get("/models/registry")
def model_registry() -> dict[str, Any]:
    """Return versioned model metadata, checksums, schema hashes, and disclaimers."""
    return inspect_existing_models()


@router.post("/models/train")
def trigger_training(req: TrainRequest) -> dict[str, Any]:
    """Safe retraining guard on low-RAM CPU hosts (prevents accidental OOM)."""
    if not req.confirm_cpu_run or req.target == "verify":
        return {
            "status": "ready",
            "message": (
                "All Phase 3–5 models are already trained and saved locally. "
                "To retrain offline, run the module scripts directly in `.venv` "
                "(e.g. `python -m backend.forecasting.train_temporal_models`)."
            ),
            "commands": {
                "detection_baselines": "PYTHONPATH=. .venv/bin/python -m backend.models.train_detection_baselines",
                "forecast_baselines": "PYTHONPATH=. .venv/bin/python -m backend.models.train_forecast_baselines",
                "temporal_models": "PYTHONPATH=. .venv/bin/python -m backend.forecasting.train_temporal_models",
            },
        }
    return {
        "status": "manual_cli_recommended",
        "message": f"Target `{req.target}` requires ~15–90s CPU RAM allocation; launch via CLI to preserve live API responsiveness on this 3.5 GiB host.",
    }


@router.get("/explainability")
def explainability() -> dict[str, Any]:
    p = EXPERIMENTS_DIR / "phase6_explainability.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Explainability artifacts not generated yet")
    return json.loads(p.read_text(encoding="utf-8"))


@router.post("/explainability/flow")
def explain_flow(req: FlowPredictRequest) -> dict[str, Any]:
    if req.sample_index is not None:
        df = _get_flow_sample()
        if req.sample_index >= len(df):
            raise HTTPException(status_code=404, detail="sample_index out of range")
        row = df.iloc[req.sample_index]
        bin_bundle = _get_cicids_detector("binary")
        feat_dict = {
            c: (float(row[c]) if pd.notna(row[c]) else float("nan"))
            for c in bin_bundle["feature_columns"]
        }
        exp = explain_single_flow_vector(feat_dict, dataset="cicids2017")
        exp["true_label"] = str(row["Label"])
        exp["timestamp"] = str(row["timestamp_iso"])
        return exp
    if req.features is not None:
        return explain_single_flow_vector(req.features, dataset=req.dataset)
    raise HTTPException(status_code=400, detail="Provide `sample_index` or `features`")


@router.get("/mitre")
def mitre_all() -> dict[str, Any]:
    return _mitre_mapper.list_all_mappings()


@router.post("/mitre/map")
def mitre_map(req: MitreMapRequest) -> dict[str, Any]:
    return _mitre_mapper.map_stage_with_evidence(
        stage=req.stage,
        probability=req.probability,
        indicators=req.indicators,
    )
