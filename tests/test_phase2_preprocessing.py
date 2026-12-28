"""Phase 2 verification tests for CyberPredict AI preprocessing outputs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from backend.app.config import (
    CICIDS2017_ZIP,
    FORECAST_HORIZON,
    PROCESSED_CICIDS_DIR,
    PROCESSED_TON_IOT_DIR,
    REPORTS_DIR,
    TON_IOT_CSV,
)
from backend.preprocessing.cicids_parser import (
    deduplicate_column_names,
    normalize_label,
    parse_cicids_timestamps,
)


def test_original_datasets_intact() -> None:
    assert CICIDS2017_ZIP.exists() and CICIDS2017_ZIP.stat().st_size > 200_000_000
    assert TON_IOT_CSV.exists() and TON_IOT_CSV.stat().st_size > 25_000_000


def test_parser_quirks() -> None:
    cols, idxs = deduplicate_column_names(["A", "Fwd Header Length", " B ", "Fwd Header Length"])
    assert cols == ["A", "Fwd Header Length", "B"]
    assert idxs == [0, 1, 2]

    assert normalize_label("Web Attack \x96 Brute Force") == "Web Attack - Brute Force"
    assert normalize_label("Web Attack \u2013 XSS") == "Web Attack - XSS"

    ts = parse_cicids_timestamps(
        pd.Series(["03/07/2017 08:55:58", "03/07/2017 01:05:10", "7/7/2017 3:30", "7/7/2017 12:15"])
    )
    assert ts.iloc[0] == pd.Timestamp("2017-07-03 08:55:58")
    assert ts.iloc[1] == pd.Timestamp("2017-07-03 13:05:10")
    assert ts.iloc[2] == pd.Timestamp("2017-07-07 15:30:00")
    assert ts.iloc[3] == pd.Timestamp("2017-07-07 12:15:00")


def test_cicids_windows_integrity() -> None:
    win_path = PROCESSED_CICIDS_DIR / "cicids2017_windows_1min.csv"
    meta_path = PROCESSED_CICIDS_DIR / "cicids2017_metadata.json"
    assert win_path.exists()
    assert meta_path.exists()

    df = pd.read_csv(win_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    assert meta["is_temporal_suitable"] is True
    assert meta["total_valid_rows"] == 2_830_743
    assert len(df) == meta["window_count"]
    assert df["flow_count"].sum() == meta["total_valid_rows"]

    # Strictly sorted chronologically
    ts = pd.to_datetime(df["timestamp"])
    assert ts.is_monotonic_increasing, "Windows must be strictly chronologically ordered"

    # No duplicate (timestamp, session_id) pairs
    assert not df.duplicated(subset=["timestamp", "session_id"]).any()

    # Future targets exist and never cross time_block_id boundaries
    for k in range(1, FORECAST_HORIZON + 1):
        assert f"y_attack_t{k}" in df.columns
        assert f"y_ratio_t{k}" in df.columns
        assert f"y_stage_t{k}" in df.columns

    full = df[df["has_full_horizon"] == 1]
    assert len(full) > 2000
    assert not full["y_any_attack_nextK"].isna().any()

    # Verify zero target leakage across overnight gaps
    for blk_id, grp in df.groupby("time_block_id"):
        tail_idx = grp.index[-1]
        assert pd.isna(df.loc[tail_idx, "y_attack_t1"]), f"Block {blk_id} tail leaked future target"

    # Check feature columns contain no NaN or Inf
    feat_cols = meta["window_feature_columns"]
    vals = df[feat_cols].to_numpy(dtype=np.float64)
    assert np.isfinite(vals).all(), "Window features must be finite"

    # Verify Friday PortScan -> DDoS chronological order restored (PortScan ~13:00-15:29, DDoS ~15:30-17:02)
    fri_ps = df[df["dominant_label"] == "PortScan"]["hour_of_day"]
    fri_ddos = df[df["dominant_label"] == "DDoS"]["hour_of_day"]
    assert not fri_ps.empty and fri_ps.min() >= 13
    assert not fri_ddos.empty and fri_ddos.min() >= 15

    # Verify stage flow counts match exact global label totals
    assert int(df["cnt_BruteForce"].sum()) == 7938 + 5897
    assert int(df["cnt_Reconnaissance"].sum()) == 158930
    assert int(df["cnt_DoS_DDoS"].sum()) == 231073 + 10293 + 5796 + 5499 + 128027
    assert int(df["cnt_WebAttack"].sum()) == 1507 + 652 + 21 + 11
    assert int(df["cnt_Bot_Infiltration"].sum()) == 1966 + 36
    assert (df["active_attack_stage"] == "BruteForce").sum() > 0


def test_cicids_flow_sample_integrity() -> None:
    sample_path = PROCESSED_CICIDS_DIR / "cicids2017_flows_sample.csv"
    meta_path = PROCESSED_CICIDS_DIR / "cicids2017_metadata.json"
    assert sample_path.exists()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    df = pd.read_csv(sample_path, usecols=["Label", "stage", "binary_label", "session_id"])
    assert len(df) == meta["flow_sample_rows"]
    # All rare classes preserved
    assert (df["Label"] == "Heartbleed").sum() == 11
    assert (df["Label"] == "Web Attack - Sql Injection").sum() >= 18
    assert (df["Label"] == "Infiltration").sum() >= 30
    assert set(df["binary_label"].unique()) == {0, 1}
    # Verify BruteForce labels are mapped to BruteForce (never silently misclassified)
    assert set(df.loc[df["Label"].isin(["FTP - Patator", "SSH - Patator"]), "stage"].unique()) == {"BruteForce"}
    assert set(df.loc[df["Label"] == "PortScan", "stage"].unique()) == {"Reconnaissance"}
    assert not df["stage"].isna().any()


def test_ton_iot_static_integrity() -> None:
    clean_path = PROCESSED_TON_IOT_DIR / "ton_iot_clean.csv"
    meta_path = PROCESSED_TON_IOT_DIR / "ton_iot_metadata.json"
    assert clean_path.exists()
    assert meta_path.exists()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["is_temporal_suitable"] is False
    assert "block-sorted" in meta["ordering_warning"].lower()
    df = pd.read_csv(clean_path, nrows=100)
    assert "src_ip" not in df.columns
    assert "dst_ip" not in df.columns
    assert "label" in df.columns and "type" in df.columns


def test_phase2_reports_exist() -> None:
    assert (REPORTS_DIR / "phase2_dataset_inventory.md").exists()
    assert (REPORTS_DIR / "phase2_preprocessing_summary.json").exists()
