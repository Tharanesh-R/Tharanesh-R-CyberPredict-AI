"""Dataset-specific preprocessing adapters keeping CIC-IDS2017 and ToN-IoT strictly separated.

Never blindly concatenates incompatible raw schemas from different datasets.
"""
from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd

from backend.app.config import PROCESSED_CICIDS_DIR, PROCESSED_TON_IOT_DIR, TRAINED_MODELS_DIR
from backend.models.registry import compute_schema_hash


class DatasetAdapter:
    """Metadata & compatibility loader for one dataset family."""

    def __init__(self, dataset_id: str) -> None:
        self.dataset_id = dataset_id.lower()
        if self.dataset_id == "cicids2017":
            self.bundle_path = TRAINED_MODELS_DIR / "detection_cicids" / "binary_detector.joblib"
            self.sample_path = PROCESSED_CICIDS_DIR / "cicids2017_flows_sample.csv"
            self.is_temporal_suitable = True
            self.preprocessing_version = "cicids2017-v1.0.0"
        elif self.dataset_id == "ton_iot":
            self.bundle_path = TRAINED_MODELS_DIR / "detection_ton_iot" / "binary_detector.joblib"
            self.sample_path = PROCESSED_TON_IOT_DIR / "ton_iot_clean.csv"
            self.is_temporal_suitable = False
            self.preprocessing_version = "ton_iot-v1.0.0"
        else:
            raise ValueError(f"Unsupported dataset adapter: {dataset_id!r}")

    def describe(self) -> dict[str, Any]:
        if not self.bundle_path.exists():
            return {"dataset_id": self.dataset_id, "available": False}
        bundle = joblib.load(self.bundle_path)
        cols = list(bundle["feature_columns"])
        return {
            "dataset_id": self.dataset_id,
            "available": self.sample_path.exists(),
            "is_temporal_suitable": self.is_temporal_suitable,
            "preprocessing_version": self.preprocessing_version,
            "feature_count": len(cols),
            "feature_schema_hash": compute_schema_hash(cols),
            "sample_path": str(self.sample_path),
        }

    def load_xy_split(
        self,
        *,
        max_rows: int = 12000,
        random_state: int = 42,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], str]:
        """Load clean, leak-free (X_train, y_train, X_holdout, y_holdout, cols, schema_hash)."""
        if not self.bundle_path.exists() or not self.sample_path.exists():
            raise FileNotFoundError(
                f"Dataset or model bundle missing for {self.dataset_id}: {self.sample_path}"
            )
        bundle = joblib.load(self.bundle_path)
        cols = list(bundle["feature_columns"])
        schema_hash = compute_schema_hash(cols)

        df = pd.read_csv(self.sample_path, low_memory=False)
        label_col = "binary_label" if "binary_label" in df.columns else "label"
        if label_col not in df.columns:
            raise ValueError(f"Missing binary label column in {self.sample_path}")

        if self.dataset_id == "cicids2017":
            # Strictly chronological split preserving unseen tail holdout
            n = len(df)
            cut = int(n * 0.80)
            tr_df = df.iloc[:cut]
            ho_df = df.iloc[cut:]
        else:
            # ToN-IoT has no timestamps (block-sorted); stratified random split for static eval ONLY
            rng = np.random.default_rng(random_state)
            idx = rng.permutation(len(df))
            cut = int(len(df) * 0.80)
            tr_df = df.iloc[idx[:cut]]
            ho_df = df.iloc[idx[cut:]]

        if len(tr_df) > max_rows:
            tr_df = tr_df.sample(n=max_rows, random_state=random_state)
        max_ho = max(1000, max_rows // 3)
        if len(ho_df) > max_ho:
            ho_df = ho_df.sample(n=max_ho, random_state=random_state)

        if self.dataset_id == "cicids2017":
            X_tr = np.where(np.isfinite(tr_df[cols].to_numpy(dtype=np.float32)), tr_df[cols].to_numpy(dtype=np.float32), np.nan)
            X_ho = np.where(np.isfinite(ho_df[cols].to_numpy(dtype=np.float32)), ho_df[cols].to_numpy(dtype=np.float32), np.nan)
        else:
            # ToN-IoT preserves DataFrame columns for ColumnTransformer
            X_tr = tr_df[cols].copy()
            X_ho = ho_df[cols].copy()

        y_tr = tr_df[label_col].to_numpy(dtype=np.int64)
        y_ho = ho_df[label_col].to_numpy(dtype=np.int64)
        return X_tr, y_tr, X_ho, y_ho, cols, schema_hash
