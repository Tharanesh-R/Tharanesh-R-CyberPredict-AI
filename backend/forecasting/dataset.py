"""Chronological sliding-window sequence dataset for PyTorch Temporal World Models.

Zero-leakage guarantees:
  - Sequences NEVER cross contiguous time_block_id boundaries (no overnight jumps).
  - Preprocessor (median imputer + RobustScaler) is fit ONLY on training timestamps.
  - Within-block splits keep input lookback windows inside their respective split or
    apply strict target-end boundaries so test targets never leak into train sequences.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from backend.app.config import FORECAST_HORIZON, HISTORY_LENGTH, STAGE_ORDER
from backend.models.metrics_utils import make_numeric_pipeline


@dataclass
class SequenceSplit:
    X_train: np.ndarray
    y_atk_train: np.ndarray
    y_rat_train: np.ndarray
    y_stg_train: np.ndarray
    meta_train: list[dict[str, Any]]

    X_val: np.ndarray
    y_atk_val: np.ndarray
    y_rat_val: np.ndarray
    y_stg_val: np.ndarray
    meta_val: list[dict[str, Any]]

    X_test: np.ndarray
    y_atk_test: np.ndarray
    y_rat_test: np.ndarray
    y_stg_test: np.ndarray
    meta_test: list[dict[str, Any]]

    preprocessor: Any
    feature_cols: list[str]
    history_len: int
    horizon: int


class TrafficSequenceDataset(Dataset):
    """PyTorch Dataset wrapping (N, L, F) float32 temporal traffic sequences."""

    def __init__(
        self,
        X: np.ndarray,
        y_atk: np.ndarray,
        y_rat: np.ndarray,
        y_stg: np.ndarray,
    ) -> None:
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y_atk = torch.from_numpy(y_atk.astype(np.float32))
        self.y_rat = torch.from_numpy(y_rat.astype(np.float32))
        self.y_stg = torch.from_numpy(y_stg.astype(np.int64))

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y_atk[idx], self.y_rat[idx], self.y_stg[idx]


def _add_clock_features(
    df: pd.DataFrame,
    feature_cols: list[str],
    include_clock_features: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    df = df.copy()
    if not include_clock_features:
        return df, list(feature_cols)
    hr = df["hour_of_day"].to_numpy(dtype=np.float32)
    mn = df["minute_of_hour"].to_numpy(dtype=np.float32)
    df["sin_time"] = np.sin(2 * np.pi * (hr * 60 + mn) / 1440.0).astype(np.float32)
    df["cos_time"] = np.cos(2 * np.pi * (hr * 60 + mn) / 1440.0).astype(np.float32)
    return df, list(feature_cols) + ["sin_time", "cos_time"]


def _build_sequences_for_block(
    X_scaled: np.ndarray,
    block_df: pd.DataFrame,
    history_len: int,
    horizon: int,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray], list[dict[str, Any]]]:
    """Build causal sliding sequences inside one contiguous day block."""
    xs, ys_atk, ys_rat, ys_stg, metas = [], [], [], [], []
    n = len(block_df)
    atk_cols = [f"y_attack_t{k}" for k in range(1, horizon + 1)]
    rat_cols = [f"y_ratio_t{k}" for k in range(1, horizon + 1)]
    stg_cols = [f"y_stage_t{k}" for k in range(1, horizon + 1)]

    full_mask = (block_df["has_full_horizon"] == 1).to_numpy()
    timestamps = block_df["timestamp"].astype(str).tolist()
    sessions = block_df["session_name"].astype(str).tolist()
    cur_stages = block_df["active_attack_stage"].astype(str).tolist()
    cur_atk = block_df["is_attack_window"].to_numpy(dtype=np.int8)
    cur_ratio = block_df["attack_ratio"].to_numpy(dtype=np.float32)
    day_idx = block_df["day_index"].to_numpy(dtype=np.int8)
    row_idxs = block_df.index.to_numpy()

    atk_mat = block_df[atk_cols].to_numpy(dtype=np.float32)
    rat_mat = block_df[rat_cols].to_numpy(dtype=np.float32)
    stg_mat = block_df[stg_cols].to_numpy(dtype=np.float32)

    for i in range(n):
        if not full_mask[i]:
            continue
        # Left-pad early minutes of a day using the earliest available minute in the same block
        start = i - history_len + 1
        if start >= 0:
            seq = X_scaled[row_idxs[start : i + 1]]
            seq_ts = timestamps[start : i + 1]
        else:
            pad_len = -start
            pad_row = X_scaled[row_idxs[0 : 1]]
            seq = np.concatenate([np.repeat(pad_row, pad_len, axis=0), X_scaled[row_idxs[0 : i + 1]]], axis=0)
            seq_ts = [timestamps[0]] * pad_len + timestamps[0 : i + 1]

        xs.append(seq)
        ys_atk.append(atk_mat[i])
        ys_rat.append(rat_mat[i])
        ys_stg.append(stg_mat[i].astype(np.int64))
        metas.append(
            {
                "row_index": int(row_idxs[i]),
                "timestamp": timestamps[i],
                "session_name": sessions[i],
                "day_index": int(day_idx[i]),
                "current_attack": int(cur_atk[i]),
                "current_ratio": round(float(cur_ratio[i]), 6),
                "current_stage": cur_stages[i],
                "history_timestamps": seq_ts,
                "is_padded": start < 0,
                "pad_steps": int(max(0, -start)),
                "future_timestamps": timestamps[i + 1 : i + 1 + horizon],
                "future_stages": [
                    STAGE_ORDER[int(s)] if 0 <= int(s) < len(STAGE_ORDER) else "Benign"
                    for s in stg_mat[i]
                ],
            }
        )
    return xs, ys_atk, ys_rat, ys_stg, metas


def assert_no_temporal_leakage(split: SequenceSplit) -> None:
    """Verify strict target-window separation across train/val/test metadata."""
    tr_targets = {
        ts for m in split.meta_train for ts in m.get("future_timestamps", [])
    }
    va_targets = {
        ts for m in split.meta_val for ts in m.get("future_timestamps", [])
    }
    te_targets = {
        ts for m in split.meta_test for ts in m.get("future_timestamps", [])
    }
    if tr_targets & va_targets:
        raise AssertionError(f"Train/Val target timestamp overlap detected: {len(tr_targets & va_targets)}")
    if tr_targets & te_targets:
        raise AssertionError(f"Train/Test target timestamp overlap detected: {len(tr_targets & te_targets)}")
    if va_targets & te_targets:
        raise AssertionError(f"Val/Test target timestamp overlap detected: {len(va_targets & te_targets)}")


def build_sequence_split(
    win_df: pd.DataFrame,
    base_feature_cols: list[str],
    protocol: str = "cross_day",
    history_len: int = HISTORY_LENGTH,
    horizon: int = FORECAST_HORIZON,
    include_clock_features: bool = True,
) -> SequenceSplit:
    """Create strictly leak-free train/val/test sequence splits.

    Args:
        protocol: 'cross_day' (Train Mon-Wed, Val Thu, Test Fri)
                  or 'within_block' (60/20/20 purged chronological inside each day block).
        include_clock_features: If False, omit sin_time/cos_time for clock-ablation tests.
    """
    df = win_df.sort_values(["time_block_id", "timestamp"]).reset_index(drop=True)
    df, feat_cols = _add_clock_features(
        df, base_feature_cols, include_clock_features=include_clock_features
    )

    # Identify training rows FIRST so scaler fits ONLY on the exact training rows
    # (aligns within_block fit_mask with has_full_horizon sequence slicing).
    if protocol == "cross_day":
        fit_mask = (df["day_index"] <= 2).to_numpy()
    elif protocol == "within_block":
        fit_mask = np.zeros(len(df), dtype=bool)
        for _, grp in df.groupby("time_block_id"):
            full_idxs = grp.index[grp["has_full_horizon"] == 1].to_numpy()
            if len(full_idxs) < 25:
                continue
            tr_end = int(len(full_idxs) * 0.60)
            fit_mask[full_idxs[:tr_end]] = True
    else:
        raise ValueError(f"Unknown protocol: {protocol!r}")

    if not fit_mask.any():
        raise ValueError(f"No training rows found for protocol={protocol!r}")

    prep = make_numeric_pipeline()
    raw_X = df[feat_cols].to_numpy(dtype=np.float32)
    prep.fit(raw_X[fit_mask])
    X_scaled = np.clip(prep.transform(raw_X).astype(np.float32), -10.0, 10.0)

    tr_data = ([], [], [], [], [])
    va_data = ([], [], [], [], [])
    te_data = ([], [], [], [], [])

    def _extend(bucket, items):
        for b, it in zip(bucket, items):
            b.extend(it)

    for _, grp in df.groupby("time_block_id"):
        xs, ya, yr, ys, ms = _build_sequences_for_block(X_scaled, grp, history_len, horizon)
        if not xs:
            continue
        if protocol == "cross_day":
            d = int(grp["day_index"].iloc[0])
            if d <= 2:
                _extend(tr_data, (xs, ya, yr, ys, ms))
            elif d == 3:
                _extend(va_data, (xs, ya, yr, ys, ms))
            else:
                _extend(te_data, (xs, ya, yr, ys, ms))
        else:
            m = len(xs)
            if m < 25:
                continue
            tr_end = int(m * 0.60)
            va_start = min(tr_end + horizon, m)
            va_end = int(m * 0.80)
            te_start = min(va_end + horizon, m)
            _extend(tr_data, (xs[:tr_end], ya[:tr_end], yr[:tr_end], ys[:tr_end], ms[:tr_end]))
            _extend(
                va_data,
                (xs[va_start:va_end], ya[va_start:va_end], yr[va_start:va_end], ys[va_start:va_end], ms[va_start:va_end]),
            )
            _extend(te_data, (xs[te_start:], ya[te_start:], yr[te_start:], ys[te_start:], ms[te_start:]))

    def _stack(bucket):
        return (
            np.stack(bucket[0], axis=0).astype(np.float32),
            np.stack(bucket[1], axis=0).astype(np.float32),
            np.stack(bucket[2], axis=0).astype(np.float32),
            np.stack(bucket[3], axis=0).astype(np.int64),
            bucket[4],
        )

    X_tr, ya_tr, yr_tr, ys_tr, m_tr = _stack(tr_data)
    X_va, ya_va, yr_va, ys_va, m_va = _stack(va_data)
    X_te, ya_te, yr_te, ys_te, m_te = _stack(te_data)

    split = SequenceSplit(
        X_train=X_tr, y_atk_train=ya_tr, y_rat_train=yr_tr, y_stg_train=ys_tr, meta_train=m_tr,
        X_val=X_va, y_atk_val=ya_va, y_rat_val=yr_va, y_stg_val=ys_va, meta_val=m_va,
        X_test=X_te, y_atk_test=ya_te, y_rat_test=yr_te, y_stg_test=ys_te, meta_test=m_te,
        preprocessor=prep,
        feature_cols=feat_cols,
        history_len=history_len,
        horizon=horizon,
    )
    assert_no_temporal_leakage(split)
    return split
