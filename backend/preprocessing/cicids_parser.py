"""Parsing utilities for CIC-IDS2017 TrafficLabelling CSV files.

Handles verified dataset quirks:
- Duplicate column name ('Fwd Header Length' appears twice -> drop 2nd copy)
- Windows-1252 en-dash (\\x96) and extra whitespace in attack labels
- Trailing blank rows (288,602 empty rows in Thursday-Morning-WebAttacks)
- 12-hour timestamps without AM/PM marker (hours 1..5 -> PM 13..17; 8..12 -> AM/noon)
- Inf / -Inf / NaN numeric values in Flow Bytes/s and Flow Packets/s
"""
from __future__ import annotations

import re
from typing import Tuple

import numpy as np
import pandas as pd

# Non-feature metadata columns retained for auditing/windowing, excluded from ML features
METADATA_COLUMNS = [
    "Flow ID",
    "Source IP",
    "Source Port",
    "Destination IP",
    "Destination Port",
    "Protocol",
    "Timestamp",
    "Label",
]

# Known always-constant columns in CIC-IDS2017 (dropped if zero variance verified)
CANDIDATE_ID_COLUMNS = ["Flow ID", "Source IP", "Destination IP", "Timestamp"]


def deduplicate_column_names(raw_cols: list[str]) -> Tuple[list[str], list[int]]:
    """Strip whitespace and return unique column names plus indices to keep."""
    seen: set[str] = set()
    kept_names: list[str] = []
    kept_indices: list[int] = []
    for idx, col in enumerate(raw_cols):
        name = col.strip()
        if name not in seen:
            seen.add(name)
            kept_names.append(name)
            kept_indices.append(idx)
    return kept_names, kept_indices


def normalize_label(value: object) -> str:
    """Normalize CIC-IDS2017 label strings (encoding artifacts & whitespace)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "UNKNOWN"
    s = str(value).strip()
    # Replace Windows-1252 en-dash (\x96), Unicode en/em dashes, and mojibake replacement chars
    s = (
        s.replace("\x96", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\ufffd", "-")
    )
    # Collapse repeated spaces around dashes or words
    s = re.sub(r"\s*-\s*", " - ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_cicids_timestamps(series: pd.Series) -> pd.Series:
    """Parse CIC-IDS2017 DD/MM/YYYY H:MM(:SS) timestamps with 12h AM/PM correction.

    Verified across all 8 TrafficLabelling CSVs (July 3-7, 2017):
    - Monday uses DD/MM/YYYY HH:MM:SS (hours 08-12 morning/noon, 01-05 afternoon)
    - Tue-Fri use D/M/YYYY H:MM (hours 8-12 morning/noon, 1-5 afternoon)
    Mapping hours 1..5 -> 13..17 restores true chronological order.
    """
    cleaned = series.astype(str).str.strip()
    dt = pd.to_datetime(cleaned, format="%d/%m/%Y %H:%M:%S", errors="coerce")
    mask_nat = dt.isna()
    if mask_nat.any():
        dt_alt = pd.to_datetime(
            cleaned[mask_nat], format="%d/%m/%Y %H:%M", errors="coerce"
        )
        dt.loc[mask_nat] = dt_alt
    mask_nat2 = dt.isna()
    if mask_nat2.any():
        # Final fallback with dayfirst=True for any edge formatting
        dt.loc[mask_nat2] = pd.to_datetime(
            cleaned[mask_nat2], dayfirst=True, errors="coerce"
        )

    # Fix 12-hour clock lacking AM/PM: hours 1..5 during working-day capture are PM (13..17)
    valid = dt.notna()
    pm_mask = valid & (dt.dt.hour >= 1) & (dt.dt.hour <= 5)
    if pm_mask.any():
        dt.loc[pm_mask] = dt.loc[pm_mask] + pd.Timedelta(hours=12)
    return dt


def shannon_entropy(counts: dict[int, int]) -> float:
    """Compute Shannon entropy (base 2) of a frequency dictionary."""
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    ent = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            ent -= p * np.log2(p)
    return float(ent)


def clean_numeric_frame(
    df: pd.DataFrame, numeric_cols: list[str]
) -> tuple[pd.DataFrame, dict[str, int], dict[str, int]]:
    """Coerce numeric columns to float32, replacing +/-Inf with NaN, and count anomalies."""
    inf_counts: dict[str, int] = {}
    nan_counts: dict[str, int] = {}
    for col in numeric_cols:
        arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
        inf_mask = np.isinf(arr)
        n_inf = int(inf_mask.sum())
        if n_inf:
            inf_counts[col] = n_inf
            arr[inf_mask] = np.nan
        n_nan = int(np.isnan(arr).sum())
        if n_nan:
            nan_counts[col] = n_nan
        # Clip extreme float64 values before downcast to float32 to avoid overflow
        f32_max = np.float64(np.finfo(np.float32).max) * 0.9
        arr = np.clip(arr, -f32_max, f32_max)
        df[col] = arr.astype(np.float32)
    return df, nan_counts, inf_counts
