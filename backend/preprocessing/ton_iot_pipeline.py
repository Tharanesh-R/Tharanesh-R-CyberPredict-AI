"""Static-only preprocessing pipeline for ToN-IoT Network dataset.

IMPORTANT SCIENTIFIC CONSTRAINT:
train_test_network.csv contains NO timestamp column and is stored in 10
contiguous label-sorted blocks (only 9 type transitions across 211,043 rows).
It MUST ONLY be used for static attack detection, explainability, MITRE mapping,
and cross-dataset evaluation — NEVER for temporal forecasting.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.app.config import PROCESSED_TON_IOT_DIR, TON_IOT_CSV, ensure_directories
from backend.preprocessing.cicids_parser import identify_constant_columns

logger = logging.getLogger(__name__)

# Columns dropped from ML features to prevent testbed IP memorization or ultra-sparse noise
EXCLUDED_ID_AND_FREE_TEXT_COLS = [
    "src_ip",
    "dst_ip",
    "dns_query",
    "ssl_subject",
    "ssl_issuer",
    "http_uri",
    "http_user_agent",
    "http_orig_mime_types",
    "http_resp_mime_types",
    "weird_addl",
]

NUMERIC_COLS = [
    "src_port",
    "dst_port",
    "duration",
    "src_bytes",
    "dst_bytes",
    "missed_bytes",
    "src_pkts",
    "src_ip_bytes",
    "dst_pkts",
    "dst_ip_bytes",
    "dns_qclass",
    "dns_qtype",
    "dns_rcode",
    "http_trans_depth",
    "http_request_body_len",
    "http_response_body_len",
    "http_status_code",
]

CATEGORICAL_COLS = [
    "proto",
    "service",
    "conn_state",
    "dns_AA",
    "dns_RD",
    "dns_RA",
    "dns_rejected",
    "ssl_version",
    "ssl_cipher",
    "ssl_resumed",
    "ssl_established",
    "http_method",
    "http_version",
    "weird_name",
    "weird_notice",
]


def run_ton_iot_preprocessing(
    csv_path: Path = TON_IOT_CSV,
    output_dir: Path = PROCESSED_TON_IOT_DIR,
) -> dict[str, Any]:
    """Clean ToN-IoT network CSV for static detection and cross-dataset evaluation."""
    ensure_directories()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists():
        raise FileNotFoundError(f"ToN-IoT CSV not found: {csv_path}")

    logger.info("Loading ToN-IoT network CSV from %s", csv_path)
    df = pd.read_csv(csv_path, encoding="utf-8-sig", low_memory=False)
    raw_rows = len(df)
    raw_cols = list(df.columns)

    # Audit contiguous label block structure (proof of non-temporal ordering)
    types_arr = df["type"].astype(str).values
    type_transitions = int(sum(types_arr[i] != types_arr[i - 1] for i in range(1, len(types_arr))))

    # Count '-' placeholders before cleaning
    dash_counts = {
        col: int((df[col].astype(str) == "-").sum())
        for col in df.columns
        if (df[col].astype(str) == "-").any()
    }

    # Exact duplicate removal
    dup_count = int(df.duplicated().sum())
    df_clean = df.drop_duplicates().copy()
    del df

    # Replace '-' placeholders cleanly
    for col in NUMERIC_COLS:
        if col in df_clean.columns:
            arr = pd.to_numeric(df_clean[col].replace("-", np.nan), errors="coerce")
            df_clean[col] = arr.astype(np.float32)

    for col in CATEGORICAL_COLS:
        if col in df_clean.columns:
            df_clean[col] = (
                df_clean[col]
                .astype(str)
                .str.strip()
                .replace({"-": "unknown", "nan": "unknown", "": "unknown"})
            )

    # Audit negative numeric anomalies (negative durations/bytes/pkts are invalid)
    non_neg_ton_cols = [
        "duration",
        "src_bytes",
        "dst_bytes",
        "missed_bytes",
        "src_pkts",
        "src_ip_bytes",
        "dst_pkts",
        "dst_ip_bytes",
    ]
    negative_anomalies: dict[str, int] = {}
    for col in non_neg_ton_cols:
        if col in df_clean.columns:
            arr = df_clean[col].to_numpy(dtype=np.float64)
            neg_mask = np.isfinite(arr) & (arr < 0.0)
            n_neg = int(neg_mask.sum())
            if n_neg > 0:
                negative_anomalies[col] = n_neg
                arr = arr.copy()
                arr[neg_mask] = np.nan
                df_clean[col] = arr.astype(np.float32)

    df_clean["label"] = pd.to_numeric(df_clean["label"], errors="coerce").fillna(0).astype(np.int8)
    df_clean["type"] = df_clean["type"].astype(str).str.strip().str.lower()

    # Keep only ML-safe columns + label/type
    ml_num = [c for c in NUMERIC_COLS if c in df_clean.columns and c not in {"src_port"}]
    ml_cat = [c for c in CATEGORICAL_COLS if c in df_clean.columns]

    # Add derived behavioral & semantic features for static detection & cross-dataset analysis.
    # Preserve NaN when duration is missing/non-positive instead of masking as 0.0
    # so the train-only imputer handles missingness without biasing distributions.
    dur = df_clean["duration"].to_numpy(dtype=np.float64)
    valid_dur = np.isfinite(dur) & (dur > 1e-6)
    safe_dur = np.where(valid_dur, dur, np.nan)
    src_b = df_clean["src_bytes"].to_numpy(dtype=np.float64)
    dst_b = df_clean["dst_bytes"].to_numpy(dtype=np.float64)
    src_p = df_clean["src_pkts"].to_numpy(dtype=np.float64)
    dst_p = df_clean["dst_pkts"].to_numpy(dtype=np.float64)
    tot_bytes = np.nansum(np.stack([src_b, dst_b], axis=0), axis=0)
    tot_pkts = np.nansum(np.stack([src_p, dst_p], axis=0), axis=0)
    dport_arr = df_clean["dst_port"].to_numpy(dtype=np.float64)

    bps = np.where(valid_dur, np.clip(tot_bytes / safe_dur, 0.0, 1e12), np.nan)
    pps = np.where(valid_dur, np.clip(tot_pkts / safe_dur, 0.0, 1e9), np.nan)
    df_clean["duration_missing"] = (~valid_dur).astype(np.int8)
    df_clean["total_bytes"] = np.clip(tot_bytes, 0.0, 1e12).astype(np.float32)
    df_clean["total_pkts"] = np.clip(tot_pkts, 0.0, 1e9).astype(np.float32)
    df_clean["avg_bytes_per_pkt"] = np.where(
        tot_pkts > 0, np.clip(tot_bytes / np.maximum(tot_pkts, 1.0), 0.0, 1e8), 0.0
    ).astype(np.float32)
    df_clean["bytes_per_sec"] = bps.astype(np.float32)
    df_clean["pkts_per_sec"] = pps.astype(np.float32)
    df_clean["src_dst_pkt_ratio"] = (
        np.nan_to_num(src_p, nan=0.0) / (np.nan_to_num(dst_p, nan=0.0) + 1.0)
    ).astype(np.float32)
    df_clean["src_dst_byte_ratio"] = (
        np.nan_to_num(src_b, nan=0.0) / (np.nan_to_num(dst_b, nan=0.0) + 1.0)
    ).astype(np.float32)
    df_clean["is_well_known_dst_port"] = (
        np.isfinite(dport_arr) & (dport_arr >= 0) & (dport_arr < 1024)
    ).astype(np.int8)
    df_clean["is_ephemeral_dst_port"] = (
        np.isfinite(dport_arr) & (dport_arr >= 49152)
    ).astype(np.int8)
    df_clean["is_dns"] = (df_clean["service"] == "dns").astype(np.int8)
    df_clean["is_http"] = (df_clean["service"] == "http").astype(np.int8)
    df_clean["is_ssl"] = (df_clean["service"] == "ssl").astype(np.int8)

    derived_num = [
        "duration_missing",
        "total_bytes",
        "total_pkts",
        "avg_bytes_per_pkt",
        "bytes_per_sec",
        "pkts_per_sec",
        "src_dst_pkt_ratio",
        "src_dst_byte_ratio",
        "is_well_known_dst_port",
        "is_ephemeral_dst_port",
        "is_dns",
        "is_http",
        "is_ssl",
    ]
    all_ml_num = ml_num + derived_num
    constant_num_cols = identify_constant_columns(df_clean, all_ml_num)

    # Save cleaned compact CSV (excluding raw IPs / free-text fields from ML copy)
    out_cols = all_ml_num + ml_cat + ["label", "type"]
    clean_out_path = output_dir / "ton_iot_clean.csv"
    df_clean[out_cols].to_csv(clean_out_path, index=False)

    # Also compute missingness after '-' conversion
    post_nan = {
        col: int(df_clean[col].isna().sum())
        for col in all_ml_num
        if df_clean[col].isna().any()
    }

    metadata: dict[str, Any] = {
        "schema_version": "2.0.0",
        "dataset": "ToN-IoT Network (train_test_network.csv)",
        "source_path": str(csv_path),
        "is_temporal_suitable": False,
        "ordering_warning": (
            f"No timestamp column exists. Only {type_transitions} label transitions occur "
            f"across {raw_rows:,} rows (strictly block-sorted by attack category). "
            "Permitted ONLY for static detection, explainability, MITRE mapping, and cross-dataset evaluation."
        ),
        "raw_rows": raw_rows,
        "raw_columns": len(raw_cols),
        "duplicates_removed": dup_count,
        "clean_rows": int(len(df_clean)),
        "binary_label_counts": {str(k): int(v) for k, v in df_clean["label"].value_counts().to_dict().items()},
        "attack_type_counts": {str(k): int(v) for k, v in df_clean["type"].value_counts().to_dict().items()},
        "raw_dash_placeholder_counts": dict(sorted(dash_counts.items(), key=lambda x: -x[1])[:20]),
        "negative_artifact_counts": negative_anomalies,
        "post_conversion_numeric_nan_counts": post_nan,
        "constant_numeric_features": constant_num_cols,
        "excluded_columns": EXCLUDED_ID_AND_FREE_TEXT_COLS + ["src_port"],
        "numeric_feature_columns": all_ml_num,
        "categorical_feature_columns": ml_cat,
        "outputs": {
            "clean_csv": str(clean_out_path),
        },
    }

    meta_path = output_dir / "ton_iot_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info(
        "ToN-IoT static preprocessing complete: %d raw -> %d deduplicated clean rows",
        raw_rows,
        len(df_clean),
    )
    return metadata
