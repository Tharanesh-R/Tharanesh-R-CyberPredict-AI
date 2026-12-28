"""Train and evaluate baseline static & chronological-holdout detection models.

Strictly separates:
  1. CIC-IDS2017 Flow Detection — Stratified split (classic IDS benchmark)
  2. CIC-IDS2017 Chronological Detection — Train Mon-Thu, Val Fri AM, Test Fri PM
     (evaluates zero-day generalization to unseen PortScan & DDoS campaigns)
  3. ToN-IoT Static Detection — NEVER used for temporal forecasting
  4. Cross-Dataset Domain Shift — Shared behavioral features CIC-IDS2017 <-> ToN-IoT
"""
from __future__ import annotations

import gc
import json
import logging
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from xgboost import XGBClassifier

from backend.app.config import (
    EXPERIMENTS_DIR,
    PROCESSED_CICIDS_DIR,
    PROCESSED_TON_IOT_DIR,
    RANDOM_SEED,
    STAGE_ORDER,
    TRAINED_MODELS_DIR,
    ensure_directories,
)
from backend.models.metrics_utils import (
    compute_binary_metrics,
    compute_multiclass_metrics,
    make_numeric_pipeline,
)

logger = logging.getLogger(__name__)


def _build_classifiers(n_classes: int, scale_pos_weight: float = 1.0) -> dict[str, Any]:
    """Return memory-safe CPU-compatible baseline classifiers."""
    xgb_kwargs: dict[str, Any] = dict(
        n_estimators=140,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        tree_method="hist",
        n_jobs=4,
        random_state=RANDOM_SEED,
    )
    if n_classes == 2:
        xgb_kwargs["objective"] = "binary:logistic"
        xgb_kwargs["eval_metric"] = "logloss"
        xgb_kwargs["scale_pos_weight"] = float(scale_pos_weight)
    else:
        xgb_kwargs["objective"] = "multi:softprob"
        xgb_kwargs["num_class"] = n_classes
        xgb_kwargs["eval_metric"] = "mlogloss"

    return {
        "LogisticRegression": LogisticRegression(
            max_iter=500,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            C=1.0,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            max_depth=16,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            n_jobs=4,
            random_state=RANDOM_SEED,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=140,
            max_depth=8,
            learning_rate=0.08,
            random_state=RANDOM_SEED,
        ),
        "XGBoost": XGBClassifier(**xgb_kwargs),
    }


def _train_and_eval_binary(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    tag: str,
) -> tuple[dict[str, Any], str, Any]:
    """Train 4 binary classifiers and select best by validation F1 (tie-break PR-AUC)."""
    pos = max(int((y_train == 1).sum()), 1)
    neg = max(int((y_train == 0).sum()), 1)
    spw = neg / pos

    models = _build_classifiers(n_classes=2, scale_pos_weight=spw)
    results: dict[str, Any] = {}
    best_name = ""
    best_key = (-1.0, -1.0)
    best_model = None

    for name, clf in models.items():
        t0 = time.perf_counter()
        logger.info("[%s] Training %s (n_train=%d, pos=%.3f)...", tag, name, len(y_train), y_train.mean())
        clf.fit(X_train, y_train)
        fit_s = round(time.perf_counter() - t0, 2)

        val_prob = clf.predict_proba(X_val)[:, 1]
        test_prob = clf.predict_proba(X_test)[:, 1]
        val_m = compute_binary_metrics(y_val, val_prob)
        test_m = compute_binary_metrics(y_test, test_prob, include_curves=True)

        results[name] = {
            "train_seconds": fit_s,
            "val": val_m,
            "test": test_m,
        }
        key = (val_m["f1"], val_m["pr_auc"] or 0.0)
        if key > best_key:
            best_key = key
            best_name = name
            best_model = clf
        logger.info(
            "  [%s] %s done in %.2fs | val_f1=%.4f test_f1=%.4f test_pr_auc=%s",
            tag,
            name,
            fit_s,
            val_m["f1"],
            test_m["f1"],
            test_m["pr_auc"],
        )

    return results, best_name, best_model


def _train_and_eval_multiclass(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
    tag: str,
) -> tuple[dict[str, Any], str, Any]:
    """Train 4 multiclass classifiers and select best by validation macro-F1."""
    models = _build_classifiers(n_classes=len(class_names))
    results: dict[str, Any] = {}
    best_name = ""
    best_score = -1.0
    best_model = None

    for name, clf in models.items():
        t0 = time.perf_counter()
        logger.info("[%s] Training %s (%d classes, n_train=%d)...", tag, name, len(class_names), len(y_train))
        clf.fit(X_train, y_train)
        fit_s = round(time.perf_counter() - t0, 2)

        val_pred = clf.predict(X_val)
        test_pred = clf.predict(X_test)
        val_m = compute_multiclass_metrics(y_val, val_pred, class_names)
        test_m = compute_multiclass_metrics(y_test, test_pred, class_names)

        results[name] = {
            "train_seconds": fit_s,
            "val": val_m,
            "test": test_m,
        }
        if val_m["f1_macro"] > best_score:
            best_score = val_m["f1_macro"]
            best_name = name
            best_model = clf
        logger.info(
            "  [%s] %s done in %.2fs | val_macro_f1=%.4f test_macro_f1=%.4f test_acc=%.4f",
            tag,
            name,
            fit_s,
            val_m["f1_macro"],
            test_m["f1_macro"],
            test_m["accuracy"],
        )

    return results, best_name, best_model


def _feature_importance_summary(model: Any, feature_names: list[str], top_k: int = 20) -> list[dict[str, Any]]:
    """Extract native feature importances or coefficient magnitudes cleanly."""
    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=np.float64)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=np.float64)
        vals = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
    else:
        return []
    total = vals.sum() if vals.sum() > 0 else 1.0
    order = np.argsort(-vals)[:top_k]
    return [
        {
            "feature": feature_names[int(i)],
            "importance": round(float(vals[int(i)] / total), 6),
        }
        for i in order
        if int(i) < len(feature_names)
    ]


def run_cicids_detection_baselines() -> dict[str, Any]:
    """Run static (stratified) and chronological-holdout detection baselines on CIC-IDS2017."""
    meta = json.loads((PROCESSED_CICIDS_DIR / "cicids2017_metadata.json").read_text(encoding="utf-8"))
    feat_cols: list[str] = meta["flow_ml_feature_columns"]
    df = pd.read_csv(PROCESSED_CICIDS_DIR / "cicids2017_flows_sample.csv", low_memory=False)

    # Cap total training subset slightly only if huge (182k float32 x 78 cols = ~56 MB, fits cleanly!)
    X_all = df[feat_cols].to_numpy(dtype=np.float32)
    y_bin = df["binary_label"].to_numpy(dtype=np.int8)
    y_stage = df["stage"].map(lambda s: STAGE_ORDER.index(s)).to_numpy(dtype=np.int8)
    sessions = df["session_id"].to_numpy(dtype=np.int8)

    # Drop exact zero-variance columns fitted on full check? Better: drop inside train only, here store mask
    # --- Protocol A: Static Stratified Detection (70 / 15 / 15) ---
    idx_all = np.arange(len(df))
    idx_tr, idx_tmp = train_test_split(
        idx_all, test_size=0.30, stratify=y_stage, random_state=RANDOM_SEED
    )
    idx_va, idx_te = train_test_split(
        idx_tmp, test_size=0.50, stratify=y_stage[idx_tmp], random_state=RANDOM_SEED
    )

    prep_bin = make_numeric_pipeline()
    X_tr = prep_bin.fit_transform(X_all[idx_tr]).astype(np.float32)
    X_va = prep_bin.transform(X_all[idx_va]).astype(np.float32)
    X_te = prep_bin.transform(X_all[idx_te]).astype(np.float32)
    # Clip extreme scaled outliers for linear stability
    np.clip(X_tr, -1e4, 1e4, out=X_tr)
    np.clip(X_va, -1e4, 1e4, out=X_va)
    np.clip(X_te, -1e4, 1e4, out=X_te)

    bin_res, best_bin_name, best_bin_model = _train_and_eval_binary(
        X_tr, y_bin[idx_tr], X_va, y_bin[idx_va], X_te, y_bin[idx_te], "CICIDS-Static-Binary"
    )
    stg_res, best_stg_name, best_stg_model = _train_and_eval_multiclass(
        X_tr, y_stage[idx_tr], X_va, y_stage[idx_va], X_te, y_stage[idx_te], STAGE_ORDER, "CICIDS-Static-Stage"
    )

    # Save best CIC-IDS2017 detection bundle
    out_dir = TRAINED_MODELS_DIR / "detection_cicids"
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "preprocessor": prep_bin,
            "feature_columns": feat_cols,
            "model_name": best_bin_name,
            "model": best_bin_model,
            "task": "binary_detection",
            "dataset": "CIC-IDS2017",
        },
        out_dir / "binary_detector.joblib",
    )
    joblib.dump(
        {
            "preprocessor": prep_bin,
            "feature_columns": feat_cols,
            "class_names": STAGE_ORDER,
            "model_name": best_stg_name,
            "model": best_stg_model,
            "task": "stage_detection",
            "dataset": "CIC-IDS2017",
        },
        out_dir / "stage_detector.joblib",
    )
    top_feats_bin = _feature_importance_summary(best_bin_model, feat_cols, top_k=20)
    top_feats_stg = _feature_importance_summary(best_stg_model, feat_cols, top_k=20)

    # Save background sample (500 rows) for fast SHAP explanations in Phase 6
    rng = np.random.default_rng(RANDOM_SEED)
    bg_idx = rng.choice(len(X_tr), size=min(400, len(X_tr)), replace=False)
    np.save(out_dir / "shap_background.npy", X_tr[bg_idx].astype(np.float32))

    # --- Protocol B: Chronological Unseen-Day Binary Detection (Train Mon-Thu, Val Fri AM, Test Fri PM) ---
    tr_mask = sessions <= 4
    va_mask = sessions == 5
    te_mask = sessions >= 6
    prep_chr = make_numeric_pipeline()
    X_tr_c = np.clip(prep_chr.fit_transform(X_all[tr_mask]).astype(np.float32), -1e4, 1e4)
    X_va_c = np.clip(prep_chr.transform(X_all[va_mask]).astype(np.float32), -1e4, 1e4)
    X_te_c = np.clip(prep_chr.transform(X_all[te_mask]).astype(np.float32), -1e4, 1e4)

    chr_res, best_chr_name, _ = _train_and_eval_binary(
        X_tr_c, y_bin[tr_mask], X_va_c, y_bin[va_mask], X_te_c, y_bin[te_mask], "CICIDS-Chrono-UnseenDay"
    )

    del df, X_all, X_tr, X_va, X_te, X_tr_c, X_va_c, X_te_c
    gc.collect()

    return {
        "dataset": "CIC-IDS2017",
        "is_forecasting": False,
        "note": "Current-flow intrusion detection metrics. Chronological protocol tests unseen Friday PortScan/DDoS campaigns.",
        "feature_count": len(feat_cols),
        "static_binary": {
            "split": "70/15/15 stratified (static IDS benchmark)",
            "best_model": best_bin_name,
            "models": bin_res,
            "top_features": top_feats_bin,
        },
        "static_multiclass_stage": {
            "split": "70/15/15 stratified (6 attack stages)",
            "class_names": STAGE_ORDER,
            "best_model": best_stg_name,
            "models": stg_res,
            "top_features": top_feats_stg,
        },
        "chronological_unseen_day_binary": {
            "split": "Train Mon-Thu (sessions 0-4), Val Fri AM (Bot), Test Fri PM (PortScan + DDoS)",
            "best_model": best_chr_name,
            "models": chr_res,
        },
    }


def run_ton_iot_static_baselines() -> dict[str, Any]:
    """Run static-only attack detection baselines on deduplicated ToN-IoT."""
    meta = json.loads((PROCESSED_TON_IOT_DIR / "ton_iot_metadata.json").read_text(encoding="utf-8"))
    num_cols: list[str] = meta["numeric_feature_columns"]
    cat_cols: list[str] = meta["categorical_feature_columns"]

    df = pd.read_csv(PROCESSED_TON_IOT_DIR / "ton_iot_clean.csv", low_memory=False)
    type_names = sorted(df["type"].unique().tolist())
    y_bin = df["label"].to_numpy(dtype=np.int8)
    y_type = df["type"].map(lambda t: type_names.index(t)).to_numpy(dtype=np.int8)

    # Stratified split ONLY (explicitly static detection — no timestamps exist!)
    idx_all = np.arange(len(df))
    idx_tr, idx_tmp = train_test_split(
        idx_all, test_size=0.30, stratify=y_type, random_state=RANDOM_SEED
    )
    idx_va, idx_te = train_test_split(
        idx_tmp, test_size=0.50, stratify=y_type[idx_tmp], random_state=RANDOM_SEED
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler())]),
                num_cols,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=20),
                cat_cols,
            ),
        ],
        remainder="drop",
    )

    X_tr = np.clip(preprocessor.fit_transform(df.iloc[idx_tr][num_cols + cat_cols]).astype(np.float32), -1e4, 1e4)
    X_va = np.clip(preprocessor.transform(df.iloc[idx_va][num_cols + cat_cols]).astype(np.float32), -1e4, 1e4)
    X_te = np.clip(preprocessor.transform(df.iloc[idx_te][num_cols + cat_cols]).astype(np.float32), -1e4, 1e4)
    feat_names = list(preprocessor.get_feature_names_out())

    bin_res, best_bin_name, best_bin_model = _train_and_eval_binary(
        X_tr, y_bin[idx_tr], X_va, y_bin[idx_va], X_te, y_bin[idx_te], "ToN-IoT-Static-Binary"
    )
    typ_res, best_typ_name, best_typ_model = _train_and_eval_multiclass(
        X_tr, y_type[idx_tr], X_va, y_type[idx_va], X_te, y_type[idx_te], type_names, "ToN-IoT-Static-Type"
    )

    out_dir = TRAINED_MODELS_DIR / "detection_ton_iot"
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "preprocessor": preprocessor,
            "feature_columns": num_cols + cat_cols,
            "encoded_feature_names": feat_names,
            "model_name": best_bin_name,
            "model": best_bin_model,
            "dataset": "ToN-IoT",
            "is_temporal_suitable": False,
        },
        out_dir / "binary_detector.joblib",
    )
    joblib.dump(
        {
            "preprocessor": preprocessor,
            "feature_columns": num_cols + cat_cols,
            "encoded_feature_names": feat_names,
            "class_names": type_names,
            "model_name": best_typ_name,
            "model": best_typ_model,
            "dataset": "ToN-IoT",
            "is_temporal_suitable": False,
        },
        out_dir / "type_detector.joblib",
    )

    top_feats = _feature_importance_summary(best_bin_model, feat_names, top_k=20)
    del df, X_tr, X_va, X_te
    gc.collect()

    return {
        "dataset": "ToN-IoT Network (Static Only)",
        "is_forecasting": False,
        "is_temporal_suitable": False,
        "warning": meta["ordering_warning"],
        "encoded_feature_count": len(feat_names),
        "static_binary": {
            "split": "70/15/15 stratified (static detection only)",
            "best_model": best_bin_name,
            "models": bin_res,
            "top_features": top_feats,
        },
        "static_multiclass_type": {
            "split": "70/15/15 stratified (10 classes, static detection only)",
            "class_names": type_names,
            "best_model": best_typ_name,
            "models": typ_res,
        },
    }


def run_cross_dataset_evaluation() -> dict[str, Any]:
    """Evaluate zero-shot domain shift across shared network features (CIC-IDS2017 <-> ToN-IoT)."""
    cic = pd.read_csv(
        PROCESSED_CICIDS_DIR / "cicids2017_flows_sample.csv",
        usecols=[
            "Destination Port",
            "Protocol",
            "Flow Duration",
            "Total Fwd Packets",
            "Total Backward Packets",
            "Total Length of Fwd Packets",
            "Total Length of Bwd Packets",
            "Flow Bytes/s",
            "Flow Packets/s",
            "binary_label",
        ],
    )
    ton = pd.read_csv(
        PROCESSED_TON_IOT_DIR / "ton_iot_clean.csv",
        usecols=[
            "dst_port",
            "proto",
            "duration",
            "src_pkts",
            "dst_pkts",
            "src_bytes",
            "dst_bytes",
            "bytes_per_sec",
            "pkts_per_sec",
            "label",
        ],
    )

    proto_map = {"tcp": 6, "udp": 17, "icmp": 1}
    # Align units: CIC Flow Duration is microseconds -> convert to seconds!
    cic_aligned = pd.DataFrame(
        {
            "dst_port": cic["Destination Port"],
            "proto_num": cic["Protocol"],
            "duration_s": cic["Flow Duration"] / 1e6,
            "fwd_pkts": cic["Total Fwd Packets"],
            "bwd_pkts": cic["Total Backward Packets"],
            "fwd_bytes": cic["Total Length of Fwd Packets"],
            "bwd_bytes": cic["Total Length of Bwd Packets"],
            "bytes_per_sec": cic["Flow Bytes/s"],
            "pkts_per_sec": cic["Flow Packets/s"],
        }
    )
    ton_aligned = pd.DataFrame(
        {
            "dst_port": ton["dst_port"],
            "proto_num": ton["proto"].str.lower().map(proto_map).fillna(0),
            "duration_s": ton["duration"],
            "fwd_pkts": ton["src_pkts"],
            "bwd_pkts": ton["dst_pkts"],
            "fwd_bytes": ton["src_bytes"],
            "bwd_bytes": ton["dst_bytes"],
            "bytes_per_sec": ton["bytes_per_sec"],
            "pkts_per_sec": ton["pkts_per_sec"],
        }
    )
    # Log-transform skewed flow magnitudes for better cross-domain transfer
    for df_a in (cic_aligned, ton_aligned):
        for col in ["duration_s", "fwd_pkts", "bwd_pkts", "fwd_bytes", "bwd_bytes", "bytes_per_sec", "pkts_per_sec"]:
            arr = pd.to_numeric(df_a[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            df_a[col] = np.log1p(np.clip(arr, 0.0, 1e12)).astype(np.float32)

    y_cic = cic["binary_label"].to_numpy(dtype=np.int8)
    y_ton = ton["label"].to_numpy(dtype=np.int8)
    shared_cols = list(cic_aligned.columns)

    # Cap to 50k balanced samples each for fast clean domain-shift benchmark
    rng = np.random.default_rng(RANDOM_SEED)
    idx_c = rng.choice(len(cic_aligned), size=min(60000, len(cic_aligned)), replace=False)
    idx_t = rng.choice(len(ton_aligned), size=min(60000, len(ton_aligned)), replace=False)

    Xc = cic_aligned.iloc[idx_c].to_numpy(dtype=np.float32)
    yc = y_cic[idx_c]
    Xt = ton_aligned.iloc[idx_t].to_numpy(dtype=np.float32)
    yt = y_ton[idx_t]

    # Direction 1: Train CIC-IDS2017 -> Test ToN-IoT
    p1 = make_numeric_pipeline()
    Xc_s = p1.fit_transform(Xc)
    Xt_s = p1.transform(Xt)
    clf1 = HistGradientBoostingClassifier(max_iter=120, max_depth=6, random_state=RANDOM_SEED)
    clf1.fit(Xc_s, yc)
    m_c2t = compute_binary_metrics(yt, clf1.predict_proba(Xt_s)[:, 1])

    # Direction 2: Train ToN-IoT -> Test CIC-IDS2017
    p2 = make_numeric_pipeline()
    Xt_s2 = p2.fit_transform(Xt)
    Xc_s2 = p2.transform(Xc)
    clf2 = HistGradientBoostingClassifier(max_iter=120, max_depth=6, random_state=RANDOM_SEED)
    clf2.fit(Xt_s2, yt)
    m_t2c = compute_binary_metrics(yc, clf2.predict_proba(Xc_s2)[:, 1])

    return {
        "shared_features": shared_cols,
        "model": "HistGradientBoosting (log1p-scaled aligned features)",
        "cicids_to_ton_iot": m_c2t,
        "ton_iot_to_cicids": m_t2c,
        "interpretation": (
            "Cross-dataset zero-shot transfer measures real domain shift between enterprise IDS "
            "traffic (CIC-IDS2017) and IoT/Zeek telemetry (ToN-IoT). Drops in F1/PR-AUC relative to "
            "in-dataset detection are expected and quantify generalization limits."
        ),
    }


def main() -> None:
    ensure_directories()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    t0 = time.perf_counter()

    cicids_res = run_cicids_detection_baselines()
    ton_res = run_ton_iot_static_baselines()
    cross_res = run_cross_dataset_evaluation()

    payload = {
        "phase": 3,
        "kind": "detection_baselines",
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "cicids2017": cicids_res,
        "ton_iot": ton_res,
        "cross_dataset_transfer": cross_res,
    }
    out_path = EXPERIMENTS_DIR / "phase3_detection_baselines.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Detection baselines complete in %.1fs -> %s", payload["runtime_seconds"], out_path)


if __name__ == "__main__":
    main()
