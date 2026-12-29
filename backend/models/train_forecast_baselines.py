"""Train & evaluate strictly chronological forecasting baselines (CIC-IDS2017 1-min windows).

Uses ONLY past/current traffic behavioral features (no oracle future or current label
leakage!) plus optional lag summaries (t-1, t-3, rolling mean/std over past 5 & 15 min)
computed strictly inside contiguous time_block_id boundaries.

Two honest chronological evaluation protocols:
  - F1 (Cross-Day Binary & Intensity Forecasting):
      Train Mon-Wed (blocks 0-2), Val Thu (block 3), Test Fri (block 4: Bot, PortScan -> DDoS).
  - F2 (Within-Block Chronological Multi-Step Stage Forecasting):
      First 60% train, middle 20% val, final 20% test per contiguous block with 5-min purge gap.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from xgboost import XGBClassifier, XGBRegressor

from backend.app.config import (
    EXPERIMENTS_DIR,
    FORECAST_HORIZON,
    PROCESSED_CICIDS_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    STAGE_ORDER,
    TRAINED_MODELS_DIR,
    ensure_directories,
)
from backend.models.metrics_utils import (
    compute_binary_metrics,
    compute_multiclass_metrics,
    compute_regression_metrics,
    find_optimal_threshold,
    make_numeric_pipeline,
)
from backend.models.registry import (
    EXPERIMENTAL_CONTEXT,
    REGISTRY_SCHEMA_VERSION,
    build_model_metadata,
    save_model_metadata,
)

logger = logging.getLogger(__name__)

# Compact, high-signal behavioral features selected for rolling lag engineering.
# BUGFIX: renamed "flow_pkts_s_mean" -> "flow_packets_s_mean" to match cicids_pipeline.py
# (previously 7 lag/rolling features were silently skipped).
LAG_CORE_FEATURES = [
    "flow_count",
    "flow_bytes_s_mean",
    "flow_packets_s_mean",
    "pkt_len_mean",
    "flow_iat_mean_mean",
    "syn_rate",
    "fin_rate",
    "rst_rate",
    "psh_rate",
    "ack_rate",
    "unique_dst_ports",
    "dst_port_entropy",
    "well_known_port_ratio",
    "fwd_bwd_pkt_ratio",
    "tcp_ratio",
    "udp_ratio",
]


def build_lag_features(
    df: pd.DataFrame,
    base_cols: list[str],
    include_clock_features: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Construct causal lag and rolling features strictly within each contiguous time block."""
    df = df.sort_values(["time_block_id", "timestamp"]).reset_index(drop=True).copy()
    new_cols: dict[str, np.ndarray] = {}
    core = [c for c in LAG_CORE_FEATURES if c in df.columns]

    missing_core = [c for c in LAG_CORE_FEATURES if c not in df.columns]
    if missing_core:
        logger.warning("Skipping absent LAG_CORE_FEATURES columns: %s", missing_core)

    for col in core:
        grp = df.groupby("time_block_id")[col]
        l1 = grp.shift(1)
        l3 = grp.shift(3)
        l5 = grp.shift(5)
        r5_mean = grp.transform(lambda s: s.rolling(5, min_periods=1).mean())
        r15_mean = grp.transform(lambda s: s.rolling(15, min_periods=1).mean())
        r5_std = grp.transform(lambda s: s.rolling(5, min_periods=1).std().fillna(0.0))

        new_cols[f"{col}_lag1"] = l1.fillna(df[col]).to_numpy(dtype=np.float32)
        new_cols[f"{col}_lag3"] = l3.fillna(df[col]).to_numpy(dtype=np.float32)
        new_cols[f"{col}_lag5"] = l5.fillna(df[col]).to_numpy(dtype=np.float32)
        new_cols[f"{col}_diff1"] = (df[col] - l1.fillna(df[col])).to_numpy(dtype=np.float32)
        new_cols[f"{col}_rmean5"] = r5_mean.to_numpy(dtype=np.float32)
        new_cols[f"{col}_rmean15"] = r15_mean.to_numpy(dtype=np.float32)
        new_cols[f"{col}_rstd5"] = r5_std.to_numpy(dtype=np.float32)

    lag_df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    feat_cols = list(base_cols) + list(new_cols.keys())

    if include_clock_features:
        # Time-of-day cyclic encodings (optional — disable for clock-ablation evaluation!)
        hr = lag_df["hour_of_day"].to_numpy(dtype=np.float32)
        mn = lag_df["minute_of_hour"].to_numpy(dtype=np.float32)
        lag_df["sin_time"] = np.sin(2 * np.pi * (hr * 60 + mn) / 1440.0).astype(np.float32)
        lag_df["cos_time"] = np.cos(2 * np.pi * (hr * 60 + mn) / 1440.0).astype(np.float32)
        feat_cols += ["sin_time", "cos_time"]

    return lag_df, feat_cols


def split_cross_day(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Protocol F1: Train Mon-Wed, Val Thu, Test Fri (strict chronological, full horizon)."""
    valid = (df["has_full_horizon"] == 1).to_numpy()
    day = df["day_index"].to_numpy()
    tr = np.where(valid & (day <= 2))[0]
    va = np.where(valid & (day == 3))[0]
    te = np.where(valid & (day == 4))[0]
    return tr, va, te


def split_within_block_purged(
    df: pd.DataFrame, purge_gap: int = FORECAST_HORIZON
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Protocol F2: Chronological 60/20/20 inside each contiguous block with purge gap."""
    tr_idx, va_idx, te_idx = [], [], []
    for _, grp in df.groupby("time_block_id"):
        g = grp[grp["has_full_horizon"] == 1]
        idxs = g.index.to_numpy()
        n = len(idxs)
        if n < 30:
            continue
        tr_end = int(n * 0.60)
        va_start = min(tr_end + purge_gap, n)
        va_end = int(n * 0.80)
        te_start = min(va_end + purge_gap, n)
        tr_idx.extend(idxs[:tr_end].tolist())
        va_idx.extend(idxs[va_start:va_end].tolist())
        te_idx.extend(idxs[te_start:].tolist())
    return np.array(tr_idx), np.array(va_idx), np.array(te_idx)


def _eval_binary_horizons(
    df: pd.DataFrame,
    feat_cols: list[str],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    horizon: int = FORECAST_HORIZON,
    protocol_name: str = "cross_day",
    save_artifact: bool = True,
    set_as_default_legacy: bool = False,
) -> dict[str, Any]:
    """Train lagged binary forecasting baselines & intensity regressors across k=1..K."""
    prep = make_numeric_pipeline()
    X_tr = np.clip(prep.fit_transform(df.iloc[tr_idx][feat_cols]).astype(np.float32), -1e4, 1e4)
    X_va = np.clip(prep.transform(df.iloc[va_idx][feat_cols]).astype(np.float32), -1e4, 1e4)
    X_te = np.clip(prep.transform(df.iloc[te_idx][feat_cols]).astype(np.float32), -1e4, 1e4)

    # Persistence baseline uses current true window state y_t (reference oracle persistence!)
    cur_atk_te = df.iloc[te_idx]["is_attack_window"].to_numpy(dtype=np.float32)
    cur_rat_te = df.iloc[te_idx]["attack_ratio"].to_numpy(dtype=np.float32)

    model_names = ["Persistence_y_t", "LogisticRegression", "RandomForest", "HistGradientBoosting", "XGBoost"]
    per_model: dict[str, Any] = {
        m: {"horizons": {}, "horizons_at_val_threshold": {}, "val_tuned_thresholds": {}, "intensity_mae": {}}
        for m in model_names
    }

    best_overall_models: dict[str, Any] = {}
    for k in range(1, horizon + 1):
        y_tr = df.iloc[tr_idx][f"y_attack_t{k}"].to_numpy(dtype=np.int8)
        y_va = df.iloc[va_idx][f"y_attack_t{k}"].to_numpy(dtype=np.int8)
        y_te = df.iloc[te_idx][f"y_attack_t{k}"].to_numpy(dtype=np.int8)
        r_tr = df.iloc[tr_idx][f"y_ratio_t{k}"].to_numpy(dtype=np.float32)
        r_te = df.iloc[te_idx][f"y_ratio_t{k}"].to_numpy(dtype=np.float32)

        # Persistence (uses oracle current attack indicator — tough benchmark!)
        per_model["Persistence_y_t"]["horizons"][f"t+{k}"] = compute_binary_metrics(y_te, cur_atk_te)
        per_model["Persistence_y_t"]["horizons_at_val_threshold"][f"t+{k}"] = compute_binary_metrics(y_te, cur_atk_te)
        per_model["Persistence_y_t"]["val_tuned_thresholds"][f"t+{k}"] = 0.5
        per_model["Persistence_y_t"]["intensity_mae"][f"t+{k}"] = compute_regression_metrics(r_te, cur_rat_te)["mae"]

        pos = max(int(y_tr.sum()), 1)
        neg = max(int((y_tr == 0).sum()), 1)
        spw = neg / pos

        clfs = {
            "LogisticRegression": LogisticRegression(max_iter=800, class_weight="balanced", C=0.5, random_state=RANDOM_SEED),
            "RandomForest": RandomForestClassifier(
                n_estimators=150, max_depth=12, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=4, random_state=RANDOM_SEED
            ),
            "HistGradientBoosting": HistGradientBoostingClassifier(
                max_iter=120, max_depth=6, learning_rate=0.06, class_weight="balanced", random_state=RANDOM_SEED
            ),
            "XGBoost": XGBClassifier(
                n_estimators=120,
                max_depth=4,
                learning_rate=0.06,
                subsample=0.85,
                colsample_bytree=0.7,
                scale_pos_weight=spw,
                tree_method="hist",
                eval_metric="logloss",
                n_jobs=4,
                random_state=RANDOM_SEED,
            ),
        }
        regs = {
            "LogisticRegression": Ridge(alpha=10.0),
            "RandomForest": HistGradientBoostingRegressor(max_iter=100, max_depth=5, learning_rate=0.06, random_state=RANDOM_SEED),
            "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=100, max_depth=5, learning_rate=0.06, random_state=RANDOM_SEED),
            "XGBoost": XGBRegressor(
                n_estimators=100, max_depth=4, learning_rate=0.06, subsample=0.85, colsample_bytree=0.7, tree_method="hist", n_jobs=4, random_state=RANDOM_SEED
            ),
        }

        for mname, clf in clfs.items():
            clf.fit(X_tr, y_tr)
            prob_va = clf.predict_proba(X_va)[:, 1]
            prob_te = clf.predict_proba(X_te)[:, 1]
            opt = find_optimal_threshold(y_va, prob_va, metric="f1")
            val_thr = opt["threshold"]

            per_model[mname]["horizons"][f"t+{k}"] = compute_binary_metrics(
                y_te, prob_te, threshold=0.5, include_curves=(k == 1)
            )
            per_model[mname]["horizons_at_val_threshold"][f"t+{k}"] = compute_binary_metrics(
                y_te, prob_te, threshold=val_thr
            )
            per_model[mname]["val_tuned_thresholds"][f"t+{k}"] = val_thr

            reg = regs[mname]
            reg.fit(X_tr, r_tr)
            pred_r = np.clip(reg.predict(X_te), 0.0, 1.0)
            per_model[mname]["intensity_mae"][f"t+{k}"] = compute_regression_metrics(r_te, pred_r)["mae"]
            if mname == "XGBoost":
                best_overall_models[f"t+{k}"] = {"clf": clf, "reg": reg, "val_threshold": val_thr}

    # Summarize averages across k=1..K
    for mname in model_names:
        hs = [per_model[mname]["horizons"][f"t+{k}"] for k in range(1, horizon + 1)]
        hst = [per_model[mname]["horizons_at_val_threshold"][f"t+{k}"] for k in range(1, horizon + 1)]
        per_model[mname]["avg_f1"] = round(float(np.mean([h["f1"] for h in hs])), 6)
        per_model[mname]["avg_f1_at_val_threshold"] = round(float(np.mean([h["f1"] for h in hst])), 6)
        pr_vals = [h["pr_auc"] for h in hs if h["pr_auc"] is not None]
        roc_vals = [h["roc_auc"] for h in hs if h["roc_auc"] is not None]
        per_model[mname]["avg_pr_auc"] = round(float(np.mean(pr_vals)), 6) if pr_vals else 0.0
        per_model[mname]["avg_roc_auc"] = round(float(np.mean(roc_vals)), 6) if roc_vals else 0.0
        per_model[mname]["avg_brier"] = round(float(np.mean([h["brier_score"] for h in hs])), 6)
        per_model[mname]["avg_intensity_mae"] = round(
            float(np.mean(list(per_model[mname]["intensity_mae"].values()))), 6
        )

    # Save protocol-specific bundle (fixes previous silent overwrite bug!)
    if save_artifact:
        out_dir = TRAINED_MODELS_DIR / "forecast_baselines"
        out_dir.mkdir(parents=True, exist_ok=True)
        bundle = {
            "schema_version": REGISTRY_SCHEMA_VERSION,
            "protocol": protocol_name,
            "preprocessor": prep,
            "feature_columns": feat_cols,
            "models": best_overall_models,
            "evaluation_context": EXPERIMENTAL_CONTEXT,
        }
        proto_path = out_dir / f"xgb_lag_forecaster_{protocol_name}.joblib"
        joblib.dump(bundle, proto_path)
        save_model_metadata(
            proto_path,
            build_model_metadata(
                model_id=f"cicids_xgb_lag_forecaster_{protocol_name}",
                task="multi_step_attack_forecasting",
                dataset="CIC-IDS2017",
                model_name="XGBoost (lagged)",
                artifact_path=proto_path,
                feature_columns=feat_cols,
                protocol=protocol_name,
                is_temporal_suitable=True,
                is_forecasting=True,
                random_seed=RANDOM_SEED,
                optimal_threshold=float(per_model["XGBoost"]["val_tuned_thresholds"].get("t+1", 0.5)),
                metrics_summary={
                    "avg_f1": per_model["XGBoost"]["avg_f1"],
                    "avg_f1_at_val_threshold": per_model["XGBoost"]["avg_f1_at_val_threshold"],
                    "avg_pr_auc": per_model["XGBoost"]["avg_pr_auc"],
                    "avg_roc_auc": per_model["XGBoost"]["avg_roc_auc"],
                    "avg_brier": per_model["XGBoost"]["avg_brier"],
                },
            ),
        )
        if set_as_default_legacy:
            legacy_path = out_dir / "xgb_lag_forecaster.joblib"
            joblib.dump(bundle, legacy_path)

    return {
        "protocol": protocol_name,
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "n_test": int(len(te_idx)),
        "train_attack_rate": round(float(df.iloc[tr_idx]["is_attack_window"].mean()), 4),
        "val_attack_rate": round(float(df.iloc[va_idx]["is_attack_window"].mean()), 4),
        "test_attack_rate": round(float(df.iloc[te_idx]["is_attack_window"].mean()), 4),
        "models": per_model,
    }


def _eval_stage_horizons(
    df: pd.DataFrame,
    feat_cols: list[str],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    horizon: int = FORECAST_HORIZON,
) -> dict[str, Any]:
    """Within-block purged chronological multi-step attack-stage forecasting baselines."""
    prep = make_numeric_pipeline()
    X_tr = np.clip(prep.fit_transform(df.iloc[tr_idx][feat_cols]).astype(np.float32), -1e4, 1e4)
    X_te = np.clip(prep.transform(df.iloc[te_idx][feat_cols]).astype(np.float32), -1e4, 1e4)
    cur_stg_te = df.iloc[te_idx]["active_attack_stage_id"].to_numpy(dtype=np.int8)

    results: dict[str, Any] = {
        "Persistence_stage_t": {"horizons": {}},
        "RandomForest": {"horizons": {}},
        "HistGradientBoosting": {"horizons": {}},
    }

    for k in range(1, horizon + 1):
        y_tr_raw = df.iloc[tr_idx][f"y_stage_t{k}"].to_numpy(dtype=np.int8)
        y_te_raw = df.iloc[te_idx][f"y_stage_t{k}"].to_numpy(dtype=np.int8)
        results["Persistence_stage_t"]["horizons"][f"t+{k}"] = compute_multiclass_metrics(
            y_te_raw, cur_stg_te, STAGE_ORDER
        )

        # Ensure contiguous labels if any stage absent in train
        rf = RandomForestClassifier(
            n_estimators=150, max_depth=12, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=4, random_state=RANDOM_SEED
        )
        rf.fit(X_tr, y_tr_raw)
        results["RandomForest"]["horizons"][f"t+{k}"] = compute_multiclass_metrics(
            y_te_raw, rf.predict(X_te), STAGE_ORDER
        )

        hgb = HistGradientBoostingClassifier(
            max_iter=120, max_depth=6, learning_rate=0.06, class_weight="balanced", random_state=RANDOM_SEED
        )
        hgb.fit(X_tr, y_tr_raw)
        results["HistGradientBoosting"]["horizons"][f"t+{k}"] = compute_multiclass_metrics(
            y_te_raw, hgb.predict(X_te), STAGE_ORDER, include_per_class=(k == 1)
        )

    for mname in results:
        hs = [results[mname]["horizons"][f"t+{k}"] for k in range(1, horizon + 1)]
        results[mname]["avg_f1_macro"] = round(float(np.mean([h["f1_macro"] for h in hs])), 6)
        results[mname]["avg_f1_weighted"] = round(float(np.mean([h["f1_weighted"] for h in hs])), 6)
        results[mname]["avg_accuracy"] = round(float(np.mean([h["accuracy"] for h in hs])), 6)

    train_stages = sorted({STAGE_ORDER[int(s)] for s in df.iloc[tr_idx]["active_attack_stage_id"].unique()})
    test_stages = sorted({STAGE_ORDER[int(s)] for s in df.iloc[te_idx]["active_attack_stage_id"].unique()})
    return {
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "n_test": int(len(te_idx)),
        "stages_in_train": train_stages,
        "stages_in_test": test_stages,
        "models": results,
    }


def _write_phase3_report(det: dict[str, Any], fc: dict[str, Any]) -> None:
    lines = [
        "# CyberPredict AI — Phase 3 Baseline Models Report",
        "",
        "All metrics below are computed directly on held-out test splits. Detection metrics and temporal forecasting metrics are strictly separated.",
        "",
        "## 1. Flow-Level Detection Baselines — CIC-IDS2017 (Static 70/15/15)",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, d in det["cicids2017"]["static_binary"]["models"].items():
        t = d["test"]
        lines.append(
            f"| {name} | {t['accuracy']:.4f} | {t['precision']:.4f} | {t['recall']:.4f} | {t['f1']:.4f} | {t['roc_auc']:.4f} | {t['pr_auc']:.4f} | {t['brier_score']:.4f} |"
        )

    lines += [
        "",
        "## 2. Unseen-Day Chronological Detection — CIC-IDS2017 (Train Mon–Thu, Test Fri PM PortScan+DDoS)",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, d in det["cicids2017"]["chronological_unseen_day_binary"]["models"].items():
        t = d["test"]
        lines.append(
            f"| {name} | {t['accuracy']:.4f} | {t['precision']:.4f} | {t['recall']:.4f} | {t['f1']:.4f} | {t['roc_auc']:.4f} | {t['pr_auc']:.4f} |"
        )

    lines += [
        "",
        "## 3. Static Detection Only — ToN-IoT Network (NO Temporal Forecasting)",
        "",
        "| Model | Binary F1 | Binary PR-AUC | Multi-class Macro-F1 (10 classes) | Multi-class Acc |",
        "|---|---:|---:|---:|---:|",
    ]
    ton_b = det["ton_iot"]["static_binary"]["models"]
    ton_m = det["ton_iot"]["static_multiclass_type"]["models"]
    for name in ton_b:
        lines.append(
            f"| {name} | {ton_b[name]['test']['f1']:.4f} | {ton_b[name]['test']['pr_auc']:.4f} | {ton_m[name]['test']['f1_macro']:.4f} | {ton_m[name]['test']['accuracy']:.4f} |"
        )

    cd = det["cross_dataset_transfer"]
    lines += [
        "",
        "## 4. Cross-Dataset Domain Shift (Zero-Shot Transfer)",
        "",
        "| Direction | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| CIC-IDS2017 → ToN-IoT | {cd['cicids_to_ton_iot']['accuracy']:.4f} | {cd['cicids_to_ton_iot']['precision']:.4f} | {cd['cicids_to_ton_iot']['recall']:.4f} | {cd['cicids_to_ton_iot']['f1']:.4f} | {cd['cicids_to_ton_iot']['roc_auc']:.4f} | {cd['cicids_to_ton_iot']['pr_auc']:.4f} |",
        f"| ToN-IoT → CIC-IDS2017 | {cd['ton_iot_to_cicids']['accuracy']:.4f} | {cd['ton_iot_to_cicids']['precision']:.4f} | {cd['ton_iot_to_cicids']['recall']:.4f} | {cd['ton_iot_to_cicids']['f1']:.4f} | {cd['ton_iot_to_cicids']['roc_auc']:.4f} | {cd['ton_iot_to_cicids']['pr_auc']:.4f} |",
        "",
        "## 5. Forecasting Baselines — Protocol F1: Cross-Day (Train Mon–Wed, Val Thu, Test Fri)",
        "",
        "Traffic-only lagged features (no oracle labels) predicting `t+1 … t+5` minutes ahead:",
        "",
        "| Model | Avg F1 | Avg PR-AUC | Avg ROC-AUC | Avg Brier | Avg Intensity MAE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, m in fc["protocol_f1_cross_day"]["models"].items():
        lines.append(
            f"| {name} | {m['avg_f1']:.4f} | {m['avg_pr_auc']:.4f} | {m['avg_roc_auc']:.4f} | {m['avg_brier']:.4f} | {m['avg_intensity_mae']:.4f} |"
        )

    lines += [
        "",
        "## 6. Forecasting Baselines — Protocol F2: Within-Block Purged Chronological (60/20/20)",
        "",
        "| Model | Binary Avg F1 | Binary Avg PR-AUC | Binary Avg Brier | Stage Avg Macro-F1 | Stage Avg Weighted-F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    f2b = fc["protocol_f2_within_block_binary"]["models"]
    f2s = fc["protocol_f2_within_block_stage"]["models"]
    for name in f2b:
        sm = f2s.get(name) or f2s.get("Persistence_stage_t" if "Persistence" in name else "")
        mf1 = f"{sm['avg_f1_macro']:.4f}" if sm else "N/A"
        wf1 = f"{sm['avg_f1_weighted']:.4f}" if sm else "N/A"
        lines.append(
            f"| {name} | {f2b[name]['avg_f1']:.4f} | {f2b[name]['avg_pr_auc']:.4f} | {f2b[name]['avg_brier']:.4f} | {mf1} | {wf1} |"
        )

    (REPORTS_DIR / "phase3_baselines_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate lagged forecasting baselines.")
    parser.add_argument("--no-clock", action="store_true", help="Exclude sin_time/cos_time for clock-ablation evaluation.")
    parser.add_argument("--output-suffix", type=str, default="")
    parser.add_argument("--no-save-models", action="store_true")
    args = parser.parse_args()

    ensure_directories()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    t0 = time.perf_counter()

    include_clock = not args.no_clock
    save_models = not args.no_save_models
    meta = json.loads((PROCESSED_CICIDS_DIR / "cicids2017_metadata.json").read_text(encoding="utf-8"))
    base_cols: list[str] = meta["window_feature_columns"]
    win_df = pd.read_csv(PROCESSED_CICIDS_DIR / "cicids2017_windows_1min.csv")

    lag_df, feat_cols = build_lag_features(win_df, base_cols, include_clock_features=include_clock)
    logger.info("Built %d causal lag features (clock=%s) across %d windows", len(feat_cols), include_clock, len(lag_df))

    tr1, va1, te1 = split_cross_day(lag_df)
    f1_res = _eval_binary_horizons(
        lag_df,
        feat_cols,
        tr1,
        va1,
        te1,
        protocol_name="cross_day",
        save_artifact=save_models,
        set_as_default_legacy=save_models and include_clock,
    )

    tr2, va2, te2 = split_within_block_purged(lag_df)
    f2_bin_res = _eval_binary_horizons(
        lag_df,
        feat_cols,
        tr2,
        va2,
        te2,
        protocol_name="within_block",
        save_artifact=save_models,
        set_as_default_legacy=False,
    )
    f2_stg_res = _eval_stage_horizons(lag_df, feat_cols, tr2, va2, te2)

    fc_payload = {
        "phase": 3,
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "kind": "forecasting_baselines",
        "is_forecasting": True,
        "evaluation_context": EXPERIMENTAL_CONTEXT,
        "random_seed": RANDOM_SEED,
        "include_clock_features": include_clock,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "horizon_minutes": FORECAST_HORIZON,
        "feature_count": len(feat_cols),
        "protocol_f1_cross_day": f1_res,
        "protocol_f2_within_block_binary": f2_bin_res,
        "protocol_f2_within_block_stage": f2_stg_res,
        "note": (
            "Persistence_y_t / Persistence_stage_t uses the true ground-truth label at time t as an "
            "oracle reference benchmark. All ML models receive ONLY behavioral network traffic features."
        ),
    }
    suffix = f"_{args.output_suffix}" if args.output_suffix else ("_no_clock" if args.no_clock else "")
    fc_path = EXPERIMENTS_DIR / f"phase3_forecast_baselines{suffix}.json"
    fc_path.write_text(json.dumps(fc_payload, indent=2), encoding="utf-8")

    det_path = EXPERIMENTS_DIR / "phase3_detection_baselines.json"
    if det_path.exists() and not suffix:
        det_payload = json.loads(det_path.read_text(encoding="utf-8"))
        _write_phase3_report(det_payload, fc_payload)
    logger.info("Forecasting baselines complete in %.1fs -> %s", fc_payload["runtime_seconds"], fc_path)


if __name__ == "__main__":
    main()
