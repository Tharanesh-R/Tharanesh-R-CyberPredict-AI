"""Explainable AI module using cached SHAP TreeExplainer & feature importance.

Supports:
  1. Global & local SHAP explanations for CIC-IDS2017 & ToN-IoT flow detection
  2. Global & local SHAP explanations for CIC-IDS2017 lag-based forecasting (t+1..t+5)
  3. Permutation importance helper for models without native `feature_importances_`
     (e.g., HistGradientBoostingClassifier)
  4. Thread-safe in-memory caching of loaded bundles and TreeExplainer instances
     to avoid reloading joblib & rebuilding explainers on every FastAPI request.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from backend.app.config import (
    EXPERIMENTS_DIR,
    PROCESSED_CICIDS_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    TRAINED_MODELS_DIR,
    ensure_directories,
)
from backend.models.registry import (
    EXPERIMENTAL_CONTEXT,
    REGISTRY_SCHEMA_VERSION,
    summarize_prediction_confidence,
)

logger = logging.getLogger(__name__)

_cache_lock = threading.RLock()
_bundle_cache: dict[str, dict[str, Any]] = {}
_explainer_cache: dict[str, Any] = {}


def clear_explainer_cache() -> None:
    """Clear cached detector bundles and SHAP explainers (useful after retraining)."""
    with _cache_lock:
        _bundle_cache.clear()
        _explainer_cache.clear()


def _load_detector_bundle(dataset: str = "cicids2017") -> tuple[str, dict[str, Any]]:
    key = dataset.lower()
    with _cache_lock:
        if key in _bundle_cache:
            return key, _bundle_cache[key]
        if key == "cicids2017":
            path = TRAINED_MODELS_DIR / "detection_cicids" / "binary_detector.joblib"
        elif key == "ton_iot":
            path = TRAINED_MODELS_DIR / "detection_ton_iot" / "binary_detector.joblib"
        else:
            raise ValueError(f"Unsupported dataset for flow explanation: {dataset!r}")
        if not path.exists():
            raise FileNotFoundError(f"Trained detector not found: {path}")
        bundle = joblib.load(path)
        _bundle_cache[key] = bundle
        return key, bundle


def _get_tree_explainer(cache_key: str, model: Any) -> Any:
    """Return a cached SHAP TreeExplainer for the given model key."""
    with _cache_lock:
        if cache_key in _explainer_cache:
            return _explainer_cache[cache_key]
        import shap  # optional heavy import deferred until needed

        explainer = shap.TreeExplainer(model)
        _explainer_cache[cache_key] = explainer
        return explainer


def _extract_binary_shap_output(
    raw: Any, expected: Any
) -> tuple[np.ndarray, float]:
    """Normalize SHAP binary outputs across list / 2D / 3D return formats."""
    if isinstance(raw, list):
        vals = np.asarray(raw[1], dtype=np.float64)
        base = float(expected[1]) if isinstance(expected, (list, np.ndarray)) else float(expected)
    else:
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim == 3:
            vals = arr[:, :, 1]
            base = float(np.asarray(expected).ravel()[1])
        else:
            vals = arr
            base = float(np.asarray(expected).ravel()[0])
    return vals, base


def _compute_tree_shap_values(
    model: Any,
    X: np.ndarray,
    cache_key: str | None = None,
) -> tuple[np.ndarray, float]:
    """Compute real SHAP values using TreeExplainer (handling binary & 3D outputs)."""
    if cache_key is not None:
        explainer = _get_tree_explainer(cache_key, model)
    else:
        import shap

        explainer = shap.TreeExplainer(model)
    raw = explainer.shap_values(X)
    expected = explainer.expected_value
    return _extract_binary_shap_output(raw, expected)


def compute_permutation_feature_importance(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    top_k: int = 20,
    n_repeats: int = 5,
    scoring: str | None = "average_precision",
    random_state: int = RANDOM_SEED,
) -> list[dict[str, Any]]:
    """Model-agnostic permutation importance helper (works for HistGradientBoosting, etc.)."""
    from sklearn.inspection import permutation_importance

    perm = permutation_importance(
        model,
        X,
        y,
        n_repeats=n_repeats,
        random_state=random_state,
        scoring=scoring,
        n_jobs=1,
    )
    means = np.maximum(np.asarray(perm.importances_mean, dtype=np.float64), 0.0)
    stds = np.asarray(perm.importances_std, dtype=np.float64)
    total = float(means.sum()) if float(means.sum()) > 0 else 1.0
    order = np.argsort(-means)[:top_k]
    return [
        {
            "feature": feature_names[int(i)],
            "importance_mean": round(float(means[int(i)]), 6),
            "importance_std": round(float(stds[int(i)]), 6),
            "relative_importance": round(float(means[int(i)] / total), 6),
        }
        for i in order
        if int(i) < len(feature_names)
    ]


def _resolve_forecast_bundle_path() -> tuple[Path | None, str]:
    """Prefer protocol-explicit cross_day forecaster bundle over legacy overwrite file."""
    fb_dir = TRAINED_MODELS_DIR / "forecast_baselines"
    cd_path = fb_dir / "xgb_lag_forecaster_cross_day.joblib"
    if cd_path.exists():
        return cd_path, "cross_day"
    legacy_path = fb_dir / "xgb_lag_forecaster.joblib"
    if legacy_path.exists():
        return legacy_path, "legacy_default"
    return None, "unavailable"


def generate_phase6_explainability_artifacts(n_samples: int = 300) -> dict[str, Any]:
    """Compute and cache real SHAP global & example local explanations."""
    ensure_directories()
    _, det_bundle = _load_detector_bundle("cicids2017")
    model = det_bundle["model"]
    prep = det_bundle["preprocessor"]
    feat_cols: list[str] = det_bundle["feature_columns"]
    model_name: str = det_bundle["model_name"]

    df = pd.read_csv(PROCESSED_CICIDS_DIR / "cicids2017_flows_sample.csv", low_memory=False)
    rng = np.random.default_rng(RANDOM_SEED)
    atk_idx = df.index[df["binary_label"] == 1].to_numpy()
    ben_idx = df.index[df["binary_label"] == 0].to_numpy()
    sel_atk = rng.choice(atk_idx, size=min(n_samples // 2, len(atk_idx)), replace=False)
    sel_ben = rng.choice(ben_idx, size=min(n_samples // 2, len(ben_idx)), replace=False)
    sel_idx = np.concatenate([sel_atk, sel_ben])
    sub = df.iloc[sel_idx].reset_index(drop=True)

    X_raw = sub[feat_cols].to_numpy(dtype=np.float32)
    X_scaled = np.clip(prep.transform(X_raw).astype(np.float32), -1e4, 1e4)
    probs = model.predict_proba(X_scaled)[:, 1]

    shap_method = "SHAP TreeExplainer"
    try:
        shap_vals, base_val = _compute_tree_shap_values(
            model, X_scaled, cache_key="det_cicids2017"
        )
    except Exception as exc:
        logger.warning("SHAP TreeExplainer fallback triggered (%s); using permutation/gain", exc)
        shap_method = f"Fallback (TreeExplainer unavailable: {type(exc).__name__})"
        if hasattr(model, "feature_importances_"):
            imp = np.asarray(model.feature_importances_, dtype=np.float64)
            shap_vals = X_scaled.astype(np.float64) * imp[None, :]
        else:
            shap_vals = np.zeros_like(X_scaled, dtype=np.float64)
        base_val = float(probs.mean())

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    tot = float(mean_abs.sum()) if float(mean_abs.sum()) > 0 else 1.0
    order = np.argsort(-mean_abs)[:20]
    global_detection_shap = [
        {
            "feature": feat_cols[int(i)],
            "mean_abs_shap": round(float(mean_abs[int(i)]), 6),
            "relative_importance": round(float(mean_abs[int(i)] / tot), 6),
        }
        for i in order
    ]

    local_examples: list[dict[str, Any]] = []
    seen_labels: set[str] = set()
    for i in range(len(sub)):
        lbl = str(sub.loc[i, "Label"])
        if lbl in seen_labels and len(local_examples) >= 4:
            continue
        if len(local_examples) >= 10:
            break
        seen_labels.add(lbl)
        sv = shap_vals[i]
        top_i = np.argsort(-np.abs(sv))[:10]
        local_examples.append(
            {
                "example_id": i,
                "timestamp": str(sub.loc[i, "timestamp_iso"]),
                "true_label": lbl,
                "stage": str(sub.loc[i, "stage"]),
                "predicted_attack_prob": round(float(probs[i]), 4),
                "base_value": round(base_val, 4),
                "shap_sum": round(float(np.sum(sv)), 5),
                "top_contributions": [
                    {
                        "feature": feat_cols[int(j)],
                        "shap_value": round(float(sv[int(j)]), 5),
                        "feature_value": round(float(X_raw[i, int(j)]), 4)
                        if np.isfinite(X_raw[i, int(j)])
                        else None,
                        "direction": "increases_risk" if sv[int(j)] >= 0 else "decreases_risk",
                    }
                    for j in top_i
                ],
            }
        )

    # Global SHAP on XGBoost t+1 lag forecaster (explicitly tracks protocol provenance)
    forecast_global_shap: list[dict[str, Any]] = []
    fc_method = "Not available"
    fc_bundle_path, fc_protocol = _resolve_forecast_bundle_path()
    if fc_bundle_path is not None:
        from backend.models.train_forecast_baselines import build_lag_features

        meta = json.loads((PROCESSED_CICIDS_DIR / "cicids2017_metadata.json").read_text(encoding="utf-8"))
        win_df = pd.read_csv(PROCESSED_CICIDS_DIR / "cicids2017_windows_1min.csv")
        fc_bundle = joblib.load(fc_bundle_path)
        fc_cols: list[str] = list(fc_bundle["feature_columns"])
        include_clock = "sin_time" in fc_cols
        lag_df, lag_cols = build_lag_features(
            win_df, meta["window_feature_columns"], include_clock_features=include_clock
        )
        use_cols = [c for c in fc_cols if c in lag_df.columns] if set(fc_cols) <= set(lag_df.columns) else lag_cols
        fc_clf = fc_bundle["models"]["t+1"]["clf"]
        fc_prep = fc_bundle["preprocessor"]
        # Use Friday holdout rows explicitly when available for transparent provenance
        eval_slice = lag_df[lag_df["day_index"] == 4] if (lag_df["day_index"] == 4).any() else lag_df
        X_fc = np.clip(fc_prep.transform(eval_slice[use_cols].tail(250)).astype(np.float32), -1e4, 1e4)
        try:
            fsv, _ = _compute_tree_shap_values(fc_clf, X_fc, cache_key=f"fc_{fc_protocol}_t1")
            fc_method = f"SHAP TreeExplainer (XGBoost t+1 lag forecaster, protocol={fc_protocol})"
            fma = np.mean(np.abs(fsv), axis=0)
            ftot = float(fma.sum()) if float(fma.sum()) > 0 else 1.0
            forder = np.argsort(-fma)[:20]
            forecast_global_shap = [
                {
                    "feature": use_cols[int(i)],
                    "mean_abs_shap": round(float(fma[int(i)]), 6),
                    "relative_importance": round(float(fma[int(i)] / ftot), 6),
                }
                for i in forder
            ]
        except Exception as exc:
            logger.warning("Forecast SHAP failed: %s", exc)
            fc_method = f"Fallback ({type(exc).__name__})"

    payload = {
        "phase": 6,
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "evaluation_context": EXPERIMENTAL_CONTEXT,
        "detection_model": model_name,
        "detection_shap_method": shap_method,
        "n_detection_samples_explained": int(len(sub)),
        "global_detection_shap": global_detection_shap,
        "local_flow_examples": local_examples,
        "forecast_shap_method": fc_method,
        "forecast_protocol": fc_protocol,
        "global_forecast_shap_t1": forecast_global_shap,
    }
    out_path = EXPERIMENTS_DIR / "phase6_explainability.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# CyberPredict AI — Phase 6 Explainability Report",
        "",
        f"- **Detection Model:** `{model_name}` ({shap_method}, n={len(sub)} real flows)",
        f"- **Forecasting Model:** {fc_method}",
        "",
        "## Top 10 Global Flow Detection Features (Mean |SHAP|)",
        "",
        "| Rank | Feature | Mean |SHAP| | Relative Share |",
        "|---:|---|---:|---:|",
    ]
    for r, row in enumerate(global_detection_shap[:10], start=1):
        lines.append(
            f"| {r} | `{row['feature']}` | {row['mean_abs_shap']:.5f} | {row['relative_importance']*100:.2f}% |"
        )
    if forecast_global_shap:
        lines += [
            "",
            "## Top 10 Global Next-Minute (t+1) Forecasting Features (Mean |SHAP|)",
            "",
            "| Rank | Lag Feature | Mean |SHAP| | Relative Share |",
            "|---:|---|---:|---:|",
        ]
        for r, row in enumerate(forecast_global_shap[:10], start=1):
            lines.append(
                f"| {r} | `{row['feature']}` | {row['mean_abs_shap']:.5f} | {row['relative_importance']*100:.2f}% |"
            )
    (REPORTS_DIR / "phase6_explainability_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def explain_single_flow_vector(
    flow_features: dict[str, float],
    dataset: str = "cicids2017",
    top_k: int = 10,
) -> dict[str, Any]:
    """Compute cached, real-time SHAP explanation for one supplied flow feature dictionary."""
    ds_key, det_bundle = _load_detector_bundle(dataset)
    model = det_bundle["model"]
    prep = det_bundle["preprocessor"]
    feat_cols: list[str] = list(det_bundle["feature_columns"])
    threshold = float(det_bundle.get("decision_threshold", 0.5))

    if ds_key == "ton_iot":
        row_df = pd.DataFrame([{c: flow_features.get(c, np.nan) for c in feat_cols}])
        x_sc = np.clip(prep.transform(row_df).astype(np.float32), -1e4, 1e4)
        out_feat_names = list(det_bundle.get("encoded_feature_names", feat_cols))
        raw_lookup = {c: flow_features.get(c) for c in feat_cols}
    else:
        vec = np.array([[float(flow_features.get(c, np.nan)) for c in feat_cols]], dtype=np.float32)
        x_sc = np.clip(prep.transform(vec).astype(np.float32), -1e4, 1e4)
        out_feat_names = feat_cols
        raw_lookup = {
            feat_cols[j]: (round(float(vec[0, j]), 4) if np.isfinite(vec[0, j]) else None)
            for j in range(len(feat_cols))
        }

    prob = float(model.predict_proba(x_sc)[0, 1])

    shap_method = "SHAP TreeExplainer"
    try:
        shap_vals, base_val = _compute_tree_shap_values(
            model, x_sc, cache_key=f"det_{ds_key}"
        )
        sv = shap_vals[0]
    except Exception as exc:
        logger.warning("SHAP TreeExplainer unavailable for %s (%s); using fallback", ds_key, exc)
        shap_method = f"Fallback ({type(exc).__name__})"
        if hasattr(model, "feature_importances_"):
            sv = x_sc[0].astype(np.float64) * np.asarray(model.feature_importances_, dtype=np.float64)
        elif hasattr(model, "coef_"):
            sv = x_sc[0].astype(np.float64) * np.asarray(model.coef_, dtype=np.float64).ravel()
        else:
            sv = np.zeros(x_sc.shape[1], dtype=np.float64)
        base_val = 0.5

    top_idx = np.argsort(-np.abs(sv))[: max(1, int(top_k))]
    contributions = []
    for i in top_idx:
        fname = out_feat_names[int(i)] if int(i) < len(out_feat_names) else f"f_{int(i)}"
        fval = raw_lookup.get(fname)
        contributions.append(
            {
                "feature": fname,
                "shap_value": round(float(sv[int(i)]), 5),
                "feature_value": fval if isinstance(fval, (int, float)) or fval is None else str(fval),
                "direction": "increases_risk" if sv[int(i)] >= 0 else "decreases_risk",
            }
        )

    return {
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "dataset": ds_key,
        "model_name": det_bundle["model_name"],
        "shap_method": shap_method,
        "evaluation_context": det_bundle.get("evaluation_context", EXPERIMENTAL_CONTEXT),
        "predicted_attack_prob": round(prob, 4),
        "predicted_label": "ATTACK" if prob >= threshold else "BENIGN",
        "decision_threshold": round(threshold, 4),
        "base_value": round(base_val, 4),
        "shap_sum": round(float(np.sum(sv)), 5),
        "confidence_summary": summarize_prediction_confidence(
            attack_probability=prob,
            threshold=threshold,
            evaluation_context=det_bundle.get("evaluation_context", EXPERIMENTAL_CONTEXT),
        ),
        "top_contributions": contributions,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    res = generate_phase6_explainability_artifacts()
    logger.info("Phase 6 explainability complete (%d global features)", len(res["global_detection_shap"]))
