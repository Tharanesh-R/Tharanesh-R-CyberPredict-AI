"""Memory-efficient streaming preprocessing pipeline for CIC-IDS2017.

Reads all 8 TrafficLabelling CSVs directly from GeneratedLabelledFlows.zip
in chunks (default 50,000 rows), never modifying or extracting the 1.15 GB
archive to disk. Produces:
  1. datasets/processed/cicids2017/cicids2017_windows_1min.csv
     (exact chronological 1-minute aggregated traffic windows + next-K targets)
  2. datasets/processed/cicids2017/cicids2017_flows_sample.csv
     (real, chronologically spaced flow sample keeping 100% of rare attacks)
  3. datasets/processed/cicids2017/cicids2017_metadata.json
     (full audit: row counts, labels, missing/inf, duplicates, time coverage)
"""
from __future__ import annotations

import gc
import io
import json
import logging
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.app.config import (
    CHUNK_SIZE,
    CICIDS2017_ZIP,
    CICIDS_LABEL_TO_STAGE,
    CICIDS_SESSION_ORDER,
    FORECAST_HORIZON,
    MAX_BENIGN_PER_SESSION,
    MAX_DETECTION_SAMPLE_PER_SESSION,
    PROCESSED_CICIDS_DIR,
    RARE_CLASSES_NOTE,
    STAGE_ORDER,
    ensure_directories,
)
from backend.preprocessing.cicids_parser import (
    audit_and_sanitize_negative_anomalies,
    clean_numeric_frame,
    deduplicate_column_names,
    identify_constant_columns,
    normalize_label,
    parse_cicids_timestamps,
    shannon_entropy,
)

logger = logging.getLogger(__name__)

# Flow columns aggregated inside each 1-minute window
SUM_STATS_COLS = [
    ("Flow Duration", "flow_duration"),
    ("Flow Bytes/s", "flow_bytes_s"),
    ("Flow Packets/s", "flow_packets_s"),
    ("Total Fwd Packets", "fwd_pkts"),
    ("Total Backward Packets", "bwd_pkts"),
    ("Total Length of Fwd Packets", "fwd_bytes"),
    ("Total Length of Bwd Packets", "bwd_bytes"),
    ("Packet Length Mean", "pkt_len"),
    ("Average Packet Size", "avg_pkt_size"),
    ("Flow IAT Mean", "flow_iat_mean"),
    ("Flow IAT Max", "flow_iat_max"),
    ("Init_Win_bytes_forward", "init_win_fwd"),
    ("Init_Win_bytes_backward", "init_win_bwd"),
    ("Active Mean", "active_mean"),
    ("Idle Mean", "idle_mean"),
    ("Down/Up Ratio", "down_up_ratio"),
]

FLAG_COLS = [
    ("SYN Flag Count", "syn"),
    ("FIN Flag Count", "fin"),
    ("RST Flag Count", "rst"),
    ("PSH Flag Count", "psh"),
    ("ACK Flag Count", "ack"),
    ("URG Flag Count", "urg"),
]


class MinuteAccumulator:
    """Online accumulator for one (session, minute) traffic window."""

    __slots__ = (
        "count",
        "benign_count",
        "attack_count",
        "label_counts",
        "stage_counts",
        "sums",
        "sumsq",
        "maxs",
        "valid_counts",
        "flag_counts",
        "src_ips",
        "dst_ips",
        "dst_ports",
        "well_known_ports",
        "tcp_count",
        "udp_count",
        "fwd_pkt_total",
        "bwd_pkt_total",
    )

    def __init__(self) -> None:
        self.count = 0
        self.benign_count = 0
        self.attack_count = 0
        self.label_counts: Counter[str] = Counter()
        self.stage_counts: Counter[str] = Counter()
        self.sums: dict[str, float] = defaultdict(float)
        self.sumsq: dict[str, float] = defaultdict(float)
        self.maxs: dict[str, float] = {}
        self.valid_counts: dict[str, int] = defaultdict(int)
        self.flag_counts: dict[str, int] = defaultdict(int)
        self.src_ips: set[str] = set()
        self.dst_ips: set[str] = set()
        self.dst_ports: Counter[int] = Counter()
        self.well_known_ports = 0
        self.tcp_count = 0
        self.udp_count = 0
        self.fwd_pkt_total = 0.0
        self.bwd_pkt_total = 0.0

    def update_from_group(self, grp: pd.DataFrame) -> None:
        n = len(grp)
        if n == 0:
            return
        self.count += n

        labels = grp["Label"].values
        for lbl in labels:
            self.label_counts[lbl] += 1
            if lbl not in CICIDS_LABEL_TO_STAGE:
                raise KeyError(f"Unmapped CIC-IDS2017 label encountered: {lbl!r}")
            stage = CICIDS_LABEL_TO_STAGE[lbl]
            self.stage_counts[stage] += 1
            if lbl == "BENIGN":
                self.benign_count += 1
            else:
                self.attack_count += 1

        for raw_col, short in SUM_STATS_COLS:
            if raw_col not in grp.columns:
                continue
            vals = grp[raw_col].to_numpy(dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            if finite.size == 0:
                continue
            self.valid_counts[short] += int(finite.size)
            self.sums[short] += float(finite.sum())
            self.sumsq[short] += float(np.square(finite).sum())
            fmax = float(finite.max())
            if short not in self.maxs or fmax > self.maxs[short]:
                self.maxs[short] = fmax

        for raw_col, short in FLAG_COLS:
            if raw_col in grp.columns:
                vals = grp[raw_col].to_numpy(dtype=np.float64)
                self.flag_counts[short] += int((np.nan_to_num(vals, nan=0.0) > 0).sum())

        if "Total Fwd Packets" in grp.columns:
            self.fwd_pkt_total += float(
                np.nansum(grp["Total Fwd Packets"].to_numpy(dtype=np.float64))
            )
        if "Total Backward Packets" in grp.columns:
            self.bwd_pkt_total += float(
                np.nansum(grp["Total Backward Packets"].to_numpy(dtype=np.float64))
            )

        if "Source IP" in grp.columns:
            # Cap unique IP set size only against extreme memory explosions (never happens at 1min)
            if len(self.src_ips) < 50000:
                self.src_ips.update(grp["Source IP"].dropna().astype(str).unique())
        if "Destination IP" in grp.columns:
            if len(self.dst_ips) < 50000:
                self.dst_ips.update(grp["Destination IP"].dropna().astype(str).unique())
        if "Destination Port" in grp.columns:
            dports = pd.to_numeric(grp["Destination Port"], errors="coerce").dropna().astype(int)
            if len(dports):
                vc = dports.value_counts()
                for p, c in vc.items():
                    self.dst_ports[int(p)] += int(c)
                self.well_known_ports += int((dports < 1024).sum())
        if "Protocol" in grp.columns:
            protos = pd.to_numeric(grp["Protocol"], errors="coerce").fillna(-1).astype(int)
            self.tcp_count += int((protos == 6).sum())
            self.udp_count += int((protos == 17).sum())

    def to_row(self, session_name: str, session_idx: int, minute_ts: pd.Timestamp) -> dict[str, Any]:
        c = max(self.count, 1)
        dominant_label = self.label_counts.most_common(1)[0][0] if self.label_counts else "BENIGN"
        # Dominant attack stage if any attack exists, else Benign (keeps minority attack signal visible)
        attack_stages = {k: v for k, v in self.stage_counts.items() if k != "Benign"}
        if attack_stages:
            dominant_stage = max(attack_stages.items(), key=lambda x: x[1])[0]
        else:
            dominant_stage = "Benign"
        dominant_any_stage = self.stage_counts.most_common(1)[0][0] if self.stage_counts else "Benign"

        row: dict[str, Any] = {
            "timestamp": minute_ts.isoformat(),
            "session_id": session_idx,
            "session_name": session_name.replace(".pcap_ISCX.csv", ""),
            "day_index": int(minute_ts.dayofweek),
            "hour_of_day": int(minute_ts.hour),
            "minute_of_hour": int(minute_ts.minute),
            "flow_count": self.count,
            "benign_count": self.benign_count,
            "attack_count": self.attack_count,
            "attack_ratio": round(self.attack_count / c, 6),
            "is_attack_window": int(self.attack_count > 0),
            "dominant_label": dominant_label,
            "dominant_stage": dominant_any_stage,
            "dominant_stage_id": STAGE_ORDER.index(dominant_any_stage),
            "active_attack_stage": dominant_stage,
            "active_attack_stage_id": STAGE_ORDER.index(dominant_stage),
        }

        for stage in STAGE_ORDER:
            row[f"cnt_{stage}"] = int(self.stage_counts.get(stage, 0))

        for _, short in SUM_STATS_COLS:
            vc = self.valid_counts.get(short, 0)
            if vc > 0:
                mean = self.sums[short] / vc
                var = max(self.sumsq[short] / vc - mean * mean, 0.0)
                row[f"{short}_mean"] = round(mean, 4)
                row[f"{short}_std"] = round(float(np.sqrt(var)), 4)
                row[f"{short}_max"] = round(self.maxs.get(short, 0.0), 4)
            else:
                row[f"{short}_mean"] = 0.0
                row[f"{short}_std"] = 0.0
                row[f"{short}_max"] = 0.0

        row["fwd_bwd_pkt_ratio"] = round(self.fwd_pkt_total / (self.bwd_pkt_total + 1.0), 4)
        for _, short in FLAG_COLS:
            row[f"{short}_rate"] = round(self.flag_counts.get(short, 0) / c, 6)

        row["unique_src_ips"] = len(self.src_ips)
        row["unique_dst_ips"] = len(self.dst_ips)
        row["unique_dst_ports"] = len(self.dst_ports)
        row["dst_port_entropy"] = round(shannon_entropy(self.dst_ports), 4)
        row["well_known_port_ratio"] = round(self.well_known_ports / c, 6)
        row["tcp_ratio"] = round(self.tcp_count / c, 6)
        row["udp_ratio"] = round(self.udp_count / c, 6)
        return row


def _add_future_targets(windows_df: pd.DataFrame, horizon: int = FORECAST_HORIZON) -> pd.DataFrame:
    """Attach strictly forward-looking targets (t+1..t+K) without crossing overnight gaps."""
    windows_df = windows_df.copy()
    windows_df["_ts"] = pd.to_datetime(windows_df["timestamp"])
    windows_df.sort_values(["_ts", "session_id"], inplace=True)
    windows_df.reset_index(drop=True, inplace=True)

    # Identify contiguous time blocks (gap > 2 minutes starts a new contiguous block)
    dt_diff = windows_df["_ts"].diff().dt.total_seconds().fillna(60.0)
    block_id = (dt_diff > 120.0).cumsum()
    windows_df["time_block_id"] = block_id.astype(int)

    n = len(windows_df)
    for k in range(1, horizon + 1):
        windows_df[f"y_attack_t{k}"] = np.nan
        windows_df[f"y_ratio_t{k}"] = np.nan
        windows_df[f"y_stage_t{k}"] = np.nan

    any_attack = np.full(n, np.nan)
    has_full = np.zeros(n, dtype=np.int8)

    for _, grp_idx in windows_df.groupby("time_block_id").groups.items():
        idxs = np.asarray(grp_idx, dtype=np.int64)
        m = len(idxs)
        atk = windows_df.loc[idxs, "is_attack_window"].to_numpy(dtype=np.float32)
        rat = windows_df.loc[idxs, "attack_ratio"].to_numpy(dtype=np.float32)
        stg = windows_df.loc[idxs, "active_attack_stage_id"].to_numpy(dtype=np.float32)
        for i in range(m):
            max_k = min(horizon, m - 1 - i)
            if max_k == horizon:
                has_full[idxs[i]] = 1
                any_attack[idxs[i]] = float(np.any(atk[i + 1 : i + 1 + horizon] > 0))
            for k in range(1, max_k + 1):
                windows_df.iat[idxs[i], windows_df.columns.get_loc(f"y_attack_t{k}")] = float(atk[i + k])
                windows_df.iat[idxs[i], windows_df.columns.get_loc(f"y_ratio_t{k}")] = float(rat[i + k])
                windows_df.iat[idxs[i], windows_df.columns.get_loc(f"y_stage_t{k}")] = float(stg[i + k])

    windows_df["y_any_attack_nextK"] = any_attack
    windows_df["has_full_horizon"] = has_full
    windows_df.drop(columns=["_ts"], inplace=True)
    return windows_df


def _subsample_session_flows(
    df_flows: pd.DataFrame,
    max_benign: int = MAX_BENIGN_PER_SESSION,
    max_attack_per_class: int = MAX_DETECTION_SAMPLE_PER_SESSION,
) -> pd.DataFrame:
    """Chronologically spaced subsampling preserving 100% of rare attack classes."""
    parts: list[pd.DataFrame] = []
    for lbl, grp in df_flows.groupby("Label", sort=False):
        cap = max_benign if lbl == "BENIGN" else max_attack_per_class
        if len(grp) <= cap:
            parts.append(grp)
        else:
            # Deterministic evenly spaced indices in chronological order
            sel = np.linspace(0, len(grp) - 1, num=cap, dtype=np.int64)
            parts.append(grp.iloc[sel])
    if not parts:
        return df_flows.iloc[0:0]
    out = pd.concat(parts, ignore_index=True)
    out.sort_values("timestamp_iso", inplace=True)
    return out


def run_cicids_preprocessing(
    zip_path: Path = CICIDS2017_ZIP,
    output_dir: Path = PROCESSED_CICIDS_DIR,
    chunk_size: int = CHUNK_SIZE,
    horizon: int = FORECAST_HORIZON,
    sanitize_negative_artifacts: bool = True,
    deduplicate_windows: bool = False,
) -> dict[str, Any]:
    """Stream-process GeneratedLabelledFlows.zip into clean temporal and flow artifacts.

    Args:
        sanitize_negative_artifacts: Replace impossible negative CICFlowMeter values
            (e.g., Flow Duration < 0, Flow Bytes/s < 0) with NaN while preserving
            legitimate -1 sentinels in Init_Win_bytes_*.
        deduplicate_windows: If True, exclude exact duplicate flows from 1-min window
            aggregates as well as the flow sample (default False preserves exact
            Phase 2 flow-count baseline totals).
    """
    ensure_directories()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists():
        raise FileNotFoundError(f"CIC-IDS2017 archive not found: {zip_path}")

    logger.info("Starting streaming preprocessing of %s", zip_path)
    all_window_rows: list[dict[str, Any]] = []
    session_reports: list[dict[str, Any]] = []
    global_labels: Counter[str] = Counter()
    global_nan: Counter[str] = Counter()
    global_inf: Counter[str] = Counter()
    global_neg: Counter[str] = Counter()
    total_raw_rows = 0
    total_empty_rows = 0
    total_valid_rows = 0
    total_dups = 0
    total_invalid_ts = 0

    flows_out_path = output_dir / "cicids2017_flows_sample.csv"
    if flows_out_path.exists():
        flows_out_path.unlink()
    flows_header_written = False
    sample_row_count = 0
    ml_feature_cols: list[str] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        available = {Path(n).name: n for n in zf.namelist() if n.endswith(".csv")}
        ordered_files = [available[name] for name in CICIDS_SESSION_ORDER if name in available]
        # Append any unexpected CSVs deterministically
        for name, full in sorted(available.items()):
            if full not in ordered_files:
                ordered_files.append(full)

        for sess_idx, zip_entry in enumerate(ordered_files):
            short_name = Path(zip_entry).name
            logger.info("[%d/%d] Streaming %s", sess_idx + 1, len(ordered_files), short_name)

            with zf.open(zip_entry) as raw_hdr:
                header_line = raw_hdr.readline().decode("latin1", errors="replace").rstrip("\r\n")
            raw_cols = header_line.split(",")
            kept_cols, kept_indices = deduplicate_column_names(raw_cols)
            dup_col_count = len(raw_cols) - len(kept_cols)

            non_numeric = {"Flow ID", "Source IP", "Destination IP", "Timestamp", "Label"}
            numeric_cols = [c for c in kept_cols if c not in non_numeric]
            if not ml_feature_cols:
                ml_feature_cols = [c for c in numeric_cols if c != "Source Port"]

            minute_accs: dict[pd.Timestamp, MinuteAccumulator] = {}
            sess_raw = 0
            sess_empty = 0
            sess_valid = 0
            sess_invalid_ts = 0
            sess_dups = 0
            sess_labels: Counter[str] = Counter()
            sess_nan: Counter[str] = Counter()
            sess_inf: Counter[str] = Counter()
            seen_hashes: set[int] = set()
            min_ts: pd.Timestamp | None = None
            max_ts: pd.Timestamp | None = None

            # Reservoir-like per-session buffer for balanced chronological detection sample
            sess_sample_chunks: list[pd.DataFrame] = []

            with zf.open(zip_entry) as raw_stream:
                text_stream = io.TextIOWrapper(raw_stream, encoding="latin1", errors="replace", newline="")
                reader = pd.read_csv(
                    text_stream,
                    header=0,
                    usecols=kept_indices,
                    chunksize=chunk_size,
                    low_memory=False,
                    dtype=str,
                    keep_default_na=False,
                )
                for chunk in reader:
                    chunk.columns = kept_cols
                    sess_raw += len(chunk)

                    # Drop blank/empty trailing rows (notably Thursday Morning WebAttacks)
                    non_empty_mask = chunk["Label"].str.strip() != ""
                    n_empty = int((~non_empty_mask).sum())
                    sess_empty += n_empty
                    if n_empty == len(chunk):
                        continue
                    chunk = chunk.loc[non_empty_mask].copy()

                    # Normalize labels
                    chunk["Label"] = chunk["Label"].map(normalize_label)

                    # Parse timestamps with 12h AM/PM fix
                    ts = parse_cicids_timestamps(chunk["Timestamp"])
                    invalid_ts_mask = ts.isna()
                    n_inv = int(invalid_ts_mask.sum())
                    sess_invalid_ts += n_inv
                    if n_inv:
                        chunk = chunk.loc[~invalid_ts_mask].copy()
                        ts = ts.loc[~invalid_ts_mask]
                    if chunk.empty:
                        continue

                    # Clean numerics & audit negative CICFlowMeter artifacts
                    chunk, c_nan, c_inf = clean_numeric_frame(chunk, numeric_cols)
                    chunk, c_neg = audit_and_sanitize_negative_anomalies(
                        chunk, sanitize_to_nan=sanitize_negative_artifacts
                    )
                    for k, v in c_nan.items():
                        sess_nan[k] += v
                    for k, v in c_inf.items():
                        sess_inf[k] += v
                    for k, v in c_neg.items():
                        global_neg[k] += v

                    # Exact duplicate detection via lightweight 64-bit hash tuple
                    hash_cols = [
                        "Flow ID",
                        "Timestamp",
                        "Flow Duration",
                        "Total Fwd Packets",
                        "Total Backward Packets",
                        "Label",
                    ]
                    present_hash_cols = [c for c in hash_cols if c in chunk.columns]
                    row_hashes = pd.util.hash_pandas_object(
                        chunk[present_hash_cols], index=False
                    ).to_numpy(dtype=np.uint64)
                    dup_mask = np.zeros(len(row_hashes), dtype=bool)
                    for i, h in enumerate(row_hashes):
                        hi = int(h)
                        if hi in seen_hashes:
                            dup_mask[i] = True
                        else:
                            seen_hashes.add(hi)
                    sess_dups += int(dup_mask.sum())

                    sess_valid += len(chunk)
                    sess_labels.update(chunk["Label"].tolist())

                    c_min, c_max = ts.min(), ts.max()
                    if min_ts is None or c_min < min_ts:
                        min_ts = c_min
                    if max_ts is None or c_max > max_ts:
                        max_ts = c_max

                    # Aggregate into 1-minute chronological windows
                    win_src = chunk.loc[~dup_mask] if deduplicate_windows else chunk
                    minute_bins = ts.loc[~dup_mask].dt.floor("min") if deduplicate_windows else ts.dt.floor("min")
                    win_chunk = win_src.copy()
                    win_chunk["_minute"] = minute_bins.values
                    for m_ts, grp in win_chunk.groupby("_minute", sort=False):
                        m_key = pd.Timestamp(m_ts)
                        acc = minute_accs.get(m_key)
                        if acc is None:
                            acc = MinuteAccumulator()
                            minute_accs[m_key] = acc
                        acc.update_from_group(grp)
                    del win_chunk

                    # Keep a deduplicated compact sample chunk for static/flow detection
                    dedup_chunk = chunk.loc[~dup_mask].copy()
                    dedup_chunk["timestamp_iso"] = ts.loc[~dup_mask].dt.strftime("%Y-%m-%dT%H:%M:%S").values
                    dedup_chunk["session_id"] = np.int8(sess_idx)
                    dedup_chunk["stage"] = dedup_chunk["Label"].map(CICIDS_LABEL_TO_STAGE)
                    if dedup_chunk["stage"].isna().any():
                        bad = dedup_chunk.loc[dedup_chunk["stage"].isna(), "Label"].unique().tolist()
                        raise KeyError(f"Unmapped CIC-IDS2017 labels in flow sample: {bad}")
                    dedup_chunk["binary_label"] = (dedup_chunk["Label"] != "BENIGN").astype(np.int8)

                    # Per-chunk capping keeps RAM very low even for 692k-row Wednesday file
                    keep_cols = (
                        ["timestamp_iso", "session_id", "Label", "stage", "binary_label"]
                        + ml_feature_cols
                    )
                    small_chunk = dedup_chunk[keep_cols]
                    # Cap large classes inside each chunk proportionally
                    sub_parts = []
                    for lbl, g in small_chunk.groupby("Label", sort=False):
                        lim = 2000 if lbl == "BENIGN" else 4000
                        if len(g) > lim:
                            sel = np.linspace(0, len(g) - 1, num=lim, dtype=np.int64)
                            sub_parts.append(g.iloc[sel])
                        else:
                            sub_parts.append(g)
                    if sub_parts:
                        sess_sample_chunks.append(pd.concat(sub_parts, ignore_index=True))

                    del chunk, dedup_chunk, small_chunk, row_hashes

            # Finalize session window rows
            for m_ts in sorted(minute_accs.keys()):
                all_window_rows.append(minute_accs[m_ts].to_row(short_name, sess_idx, m_ts))

            # Finalize session detection sample (write straight to disk & free RAM)
            if sess_sample_chunks:
                sess_df = pd.concat(sess_sample_chunks, ignore_index=True)
                sess_df = _subsample_session_flows(sess_df)
                # Impute remaining NaNs in flow sample only later during fit-on-train, keep NaN or fill flag?
                # Save raw cleaned float32 (NaNs preserved so imputer fits ONLY on train split!)
                sess_df.to_csv(
                    flows_out_path,
                    mode="a",
                    index=False,
                    header=not flows_header_written,
                )
                flows_header_written = True
                sample_row_count += len(sess_df)
                del sess_df
            del sess_sample_chunks, minute_accs, seen_hashes
            gc.collect()

            total_raw_rows += sess_raw
            total_empty_rows += sess_empty
            total_valid_rows += sess_valid
            total_invalid_ts += sess_invalid_ts
            total_dups += sess_dups
            global_labels.update(sess_labels)
            global_nan.update(sess_nan)
            global_inf.update(sess_inf)

            session_reports.append(
                {
                    "session_id": sess_idx,
                    "file": short_name,
                    "raw_rows": sess_raw,
                    "empty_rows_dropped": sess_empty,
                    "invalid_timestamp_rows": sess_invalid_ts,
                    "valid_rows": sess_valid,
                    "duplicate_flow_rows": sess_dups,
                    "duplicate_columns_dropped": dup_col_count,
                    "min_timestamp": min_ts.isoformat() if min_ts is not None else None,
                    "max_timestamp": max_ts.isoformat() if max_ts is not None else None,
                    "attack_rows": int(sum(v for k, v in sess_labels.items() if k != "BENIGN")),
                    "benign_rows": int(sess_labels.get("BENIGN", 0)),
                    "labels": dict(sess_labels.most_common()),
                    "nan_counts": dict(sess_nan.most_common(10)),
                    "inf_counts": dict(sess_inf.most_common(10)),
                }
            )
            logger.info(
                "  Done %s: valid=%d, empty=%d, dups=%d, span=%s..%s",
                short_name,
                sess_valid,
                sess_empty,
                sess_dups,
                min_ts,
                max_ts,
            )

    # Build and save 1-minute temporal windows CSV
    windows_df = pd.DataFrame(all_window_rows)
    windows_df = _add_future_targets(windows_df, horizon=horizon)
    windows_out_path = output_dir / "cicids2017_windows_1min.csv"
    windows_df.to_csv(windows_out_path, index=False)

    # Identify constant (zero-variance) columns in window table
    num_win_cols = windows_df.select_dtypes(include=[np.number]).columns.tolist()
    meta_or_target = {
        "session_id",
        "day_index",
        "hour_of_day",
        "minute_of_hour",
        "time_block_id",
        "has_full_horizon",
        "dominant_stage_id",
        "active_attack_stage_id",
        "is_attack_window",
        "attack_count",
        "attack_ratio",
        "benign_count",
        "y_any_attack_nextK",
    } | {c for c in num_win_cols if c.startswith(("y_", "cnt_"))}
    win_feature_cols = [c for c in num_win_cols if c not in meta_or_target]
    constant_win_cols = identify_constant_columns(windows_df, win_feature_cols)

    stage_dist = {s: int(windows_df[f"cnt_{s}"].sum()) for s in STAGE_ORDER}
    window_stage_dist = windows_df["active_attack_stage"].value_counts().to_dict()

    metadata: dict[str, Any] = {
        "schema_version": "2.0.0",
        "dataset": "CIC-IDS2017 (GeneratedLabelledFlows.zip - TrafficLabelling)",
        "source_path": str(zip_path),
        "is_temporal_suitable": True,
        "temporal_resolution": "1min",
        "forecast_horizon_steps": horizon,
        "sanitize_negative_artifacts": bool(sanitize_negative_artifacts),
        "deduplicate_windows": bool(deduplicate_windows),
        "total_raw_rows": total_raw_rows,
        "total_empty_rows_dropped": total_empty_rows,
        "total_invalid_timestamp_rows": total_invalid_ts,
        "total_valid_rows": total_valid_rows,
        "total_duplicate_flow_rows": total_dups,
        "total_benign_flows": int(global_labels.get("BENIGN", 0)),
        "total_attack_flows": int(sum(v for k, v in global_labels.items() if k != "BENIGN")),
        "attack_rate": round(
            sum(v for k, v in global_labels.items() if k != "BENIGN") / max(total_valid_rows, 1),
            6,
        ),
        "global_labels": dict(global_labels.most_common()),
        "global_stage_flow_counts": stage_dist,
        "global_nan_counts": dict(global_nan.most_common()),
        "global_inf_counts": dict(global_inf.most_common()),
        "global_negative_artifact_counts": dict(global_neg.most_common()),
        "window_count": int(len(windows_df)),
        "window_time_blocks": int(windows_df["time_block_id"].nunique()),
        "window_attack_count": int(windows_df["is_attack_window"].sum()),
        "window_benign_count": int((windows_df["is_attack_window"] == 0).sum()),
        "window_full_horizon_count": int(windows_df["has_full_horizon"].sum()),
        "window_active_stage_counts": window_stage_dist,
        "window_feature_columns": win_feature_cols,
        "constant_window_features": constant_win_cols,
        "flow_sample_rows": sample_row_count,
        "flow_ml_feature_columns": ml_feature_cols,
        "rare_class_limitations": RARE_CLASSES_NOTE,
        "temporal_caveats": [
            "Tue-Fri timestamps are minute-level only without seconds; 12h AM/PM marker was missing and deterministically restored (hours 1-5 -> 13-17).",
            "Each day hosts distinct scripted attack scenarios (e.g., PortScan & DDoS occur only on Friday). Cross-day splits evaluate binary attack risk/intensity forecasting; multi-class stage forecasting requires within-session chronological splits.",
            "Heartbleed (n=11), SQL Injection (n=21), and Infiltration (n=36) have insufficient counts for statistically reliable forecasting.",
        ],
        "sessions": session_reports,
        "outputs": {
            "windows_csv": str(windows_out_path),
            "flows_sample_csv": str(flows_out_path),
        },
    }

    meta_path = output_dir / "cicids2017_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info(
        "CIC-IDS2017 preprocessing complete: %d valid flows -> %d 1-min windows, %d sampled flows",
        total_valid_rows,
        len(windows_df),
        sample_row_count,
    )
    return metadata
