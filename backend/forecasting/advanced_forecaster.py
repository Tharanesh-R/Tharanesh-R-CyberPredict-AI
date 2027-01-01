"""Advanced Multi-Horizon Forecasting Engine (Traffic Volume vs Attack Frequency).

Strictly separates:
  - Traffic volume / connection frequency forecasting
  - Attack probability / attack frequency forecasting

Horizons: 1m, 5m (real PyTorch GRU/LSTM/Transformer), 15m, 30m (chronological Ridge
backtest on real CIC-IDS2017 1-min windows with real holdout MAE/RMSE).
Never silently pads insufficient live history as a validated live forecast.
"""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

from backend.app.config import EXPERIMENTS_DIR, PROCESSED_CICIDS_DIR
from backend.forecasting.forecaster import TemporalForecastEngine
from backend.models.registry import EXPERIMENTAL_CONTEXT, LIVE_CONTEXT

MULTI_HORIZON_EVAL_PATH = EXPERIMENTS_DIR / "multi_horizon_eval.json"
TRAFFIC_COLS = ["flow_count", "attack_ratio", "flow_bytes_s_mean", "flow_packets_s_mean", "unique_dst_ports", "syn_rate", "rst_rate"]
SUPPORTED_HORIZONS = (1, 5, 15, 30)


class AdvancedForecaster:
    """Thread-safe wrapper extending TemporalForecastEngine with 1m/5m/15m/30m backtested horizons."""

    def __init__(self, base_engine: TemporalForecastEngine | None = None) -> None:
        self.base_engine = base_engine or TemporalForecastEngine()
        self._lock = threading.RLock()
        self._ridge_models: dict[str, dict[int, Ridge]] = {}
        self._eval_stats: dict[str, Any] | None = None
        self._history_log: list[dict[str, Any]] = []

    def _fit_or_load_statistical_backtest(self) -> dict[str, Any]:
        with self._lock:
            if self._eval_stats is not None and self._ridge_models:
                return self._eval_stats

            df = self.base_engine.load_windows()
            # Build strictly chronological lag features inside each contiguous time_block
            feature_rows: list[np.ndarray] = []
            block_ids: list[int] = []
            targets: dict[str, dict[int, list[float]]] = {
                "traffic_flow_count": {h: [] for h in SUPPORTED_HORIZONS},
                "attack_ratio": {h: [] for h in SUPPORTED_HORIZONS},
            }

            lookback = 15
            for bid, grp in df.groupby("time_block_id"):
                g = grp.sort_values("timestamp").reset_index(drop=True)
                mat = g[TRAFFIC_COLS].fillna(0.0).to_numpy(dtype=np.float64)
                n = len(g)
                max_h = max(SUPPORTED_HORIZONS)
                for t in range(lookback - 1, n - max_h):
                    win = mat[t - lookback + 1 : t + 1]
                    # Summary lag vector: last value, 5m mean, 15m mean, 5m slope
                    last_v = win[-1]
                    m5 = np.mean(win[-5:], axis=0)
                    m15 = np.mean(win, axis=0)
                    slope = win[-1] - win[-5]
                    feature_rows.append(np.concatenate([last_v, m5, m15, slope]))
                    block_ids.append(int(bid))
                    for h in SUPPORTED_HORIZONS:
                        targets["traffic_flow_count"][h].append(float(g.loc[t + h, "flow_count"]))
                        targets["attack_ratio"][h].append(float(g.loc[t + h, "attack_ratio"]))

            X = np.vstack(feature_rows)
            # Chronological 70/30 train/test split (no shuffling, zero leakage!)
            split = int(len(X) * 0.70)
            X_tr, X_te = X[:split], X[split:]
            mu = np.mean(X_tr, axis=0)
            sd = np.std(X_tr, axis=0)
            sd[sd < 1e-6] = 1.0
            X_tr_s = np.clip((X_tr - mu) / sd, -10.0, 10.0)
            X_te_s = np.clip((X_te - mu) / sd, -10.0, 10.0)

            self._ridge_models = {"traffic_flow_count": {}, "attack_ratio": {}}
            self._scaler = (mu, sd)
            eval_out: dict[str, Any] = {
                "method": "Chronological Ridge Lag Backtest (CIC-IDS2017 1-min windows)",
                "train_rows": int(len(X_tr)),
                "test_rows": int(len(X_te)),
                "evaluation_context": EXPERIMENTAL_CONTEXT,
                "horizons": {},
            }

            for kind in ("traffic_flow_count", "attack_ratio"):
                eval_out["horizons"][kind] = {}
                for h in SUPPORTED_HORIZONS:
                    y_all = np.asarray(targets[kind][h], dtype=np.float64)
                    y_tr, y_te = y_all[:split], y_all[split:]
                    reg = Ridge(alpha=5.0)
                    reg.fit(X_tr_s, y_tr)
                    preds = reg.predict(X_te_s)
                    if kind == "attack_ratio":
                        preds = np.clip(preds, 0.0, 1.0)
                    else:
                        preds = np.maximum(preds, 0.0)
                    resid_std = float(np.std(y_te - preds))
                    eval_out["horizons"][kind][f"t+{h}m"] = {
                        "mae": round(float(mean_absolute_error(y_te, preds)), 4),
                        "rmse": round(float(np.sqrt(mean_squared_error(y_te, preds))), 4),
                        "resid_std": round(resid_std, 4),
                    }
                    self._ridge_models[kind][h] = reg

            self._eval_stats = eval_out
            MULTI_HORIZON_EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
            MULTI_HORIZON_EVAL_PATH.write_text(json.dumps(eval_out, indent=2), encoding="utf-8")
            return eval_out

    def forecast_multi_horizon(
        self,
        *,
        window_index: int | None = None,
        protocol: str = "cross_day",
        live_history_minutes: int = 0,
        drift_severity: str = "NORMAL",
    ) -> dict[str, Any]:
        """Return separate traffic vs attack forecasts for 1m, 5m, 15m, and 30m horizons."""
        eval_stats = self._fit_or_load_statistical_backtest()
        df = self.base_engine.load_windows()
        idx = int(window_index) if window_index is not None else max(len(df) - 60, 15)
        idx = max(14, min(idx, len(df) - 1))

        # 1m & 5m neural forecasts via Madhu's existing TemporalForecastEngine
        dl_res = self.base_engine.forecast_at_window(
            window_index=idx,
            protocol=protocol,
            compute_saliency=False,
        )
        dl_by_step = {1: dl_res["forecast_steps"][0], 5: dl_res["forecast_steps"][4]}

        # Lag vector from historical slice [idx-14..idx]
        win = df.iloc[idx - 14 : idx + 1][TRAFFIC_COLS].fillna(0.0).to_numpy(dtype=np.float64)
        raw_feat = np.concatenate([win[-1], np.mean(win[-5:], axis=0), np.mean(win, axis=0), win[-1] - win[-5]])
        mu, sd = self._scaler
        x_s = np.clip((raw_feat - mu) / sd, -10.0, 10.0).reshape(1, -1)

        now_iso = datetime.now(timezone.utc).isoformat()
        avail_hist = int(dl_res.get("history_available_minutes", 15))
        data_quality = "VALIDATED_HISTORICAL_REPLAY" if avail_hist >= 15 else "INSUFFICIENT_HISTORY"

        traffic_forecasts: list[dict[str, Any]] = []
        attack_forecasts: list[dict[str, Any]] = []

        for h in SUPPORTED_HORIZONS:
            t_reg = self._ridge_models["traffic_flow_count"][h]
            t_pred = max(float(t_reg.predict(x_s)[0]), 0.0)
            t_meta = eval_stats["horizons"]["traffic_flow_count"][f"t+{h}m"]
            traffic_forecasts.append(
                {
                    "horizon": f"{h}m",
                    "horizon_minutes": h,
                    "forecast_kind": "traffic_volume_flows_per_min",
                    "predicted_value": round(t_pred, 2),
                    "uncertainty_low": round(max(t_pred - t_meta["resid_std"], 0.0), 2),
                    "uncertainty_high": round(t_pred + t_meta["resid_std"], 2),
                    "holdout_mae": t_meta["mae"],
                    "model_version": "ridge-traffic-v1.0.0",
                    "available_history_length": avail_hist,
                    "data_quality_status": data_quality,
                    "calibration_status": "empirical_residual_band",
                    "forecast_timestamp": now_iso,
                }
            )

            a_meta = eval_stats["horizons"]["attack_ratio"][f"t+{h}m"]
            if h in dl_by_step:
                step = dl_by_step[h]
                a_pred = float(step["attack_probability"])
                a_low = max(a_pred - a_meta["resid_std"], 0.0)
                a_high = min(a_pred + a_meta["resid_std"], 1.0)
                mver = f"{dl_res['model_arch']}-{protocol}-v1"
                cal_status = f"temperature_scaled(T={dl_res['temperature']})"
                actual = step.get("actual_ratio")
            else:
                a_reg = self._ridge_models["attack_ratio"][h]
                a_pred = float(np.clip(a_reg.predict(x_s)[0], 0.0, 1.0))
                a_low = max(a_pred - a_meta["resid_std"], 0.0)
                a_high = min(a_pred + a_meta["resid_std"], 1.0)
                mver = "ridge-attack-v1.0.0"
                cal_status = "uncalibrated_statistical_backtest"
                actual = (
                    round(float(df.iloc[idx + h]["attack_ratio"]), 4)
                    if idx + h < len(df)
                    else None
                )

            attack_forecasts.append(
                {
                    "horizon": f"{h}m",
                    "horizon_minutes": h,
                    "forecast_kind": "attack_risk_probability",
                    "predicted_value": round(a_pred, 4),
                    "uncertainty_low": round(a_low, 4),
                    "uncertainty_high": round(a_high, 4),
                    "holdout_mae": a_meta["mae"],
                    "actual_replay": actual,
                    "model_version": mver,
                    "available_history_length": avail_hist,
                    "data_quality_status": data_quality,
                    "calibration_status": cal_status,
                    "forecast_timestamp": now_iso,
                }
            )

        out = {
            "window_index": idx,
            "window_timestamp": str(df.iloc[idx]["timestamp"]),
            "evaluation_context": EXPERIMENTAL_CONTEXT,
            "live_history_minutes": live_history_minutes,
            "live_ready_for_validated_forecast": live_history_minutes >= 15,
            "drift_severity": drift_severity,
            "drift_warning": drift_severity in ("HIGH_DRIFT", "CRITICAL_DRIFT"),
            "traffic_forecasts": traffic_forecasts,
            "attack_forecasts": attack_forecasts,
            "backtest_summary": eval_stats,
            "note": (
                "Traffic volume forecasts and attack risk forecasts are strictly separated. "
                "A predicted traffic increase is NOT a confirmed future attack. "
                "Live deployment requires >= 15 real contiguous minutes before live forecasts are validated."
            ),
        }
        with self._lock:
            self._history_log.append(
                {
                    "timestamp": now_iso,
                    "window_index": idx,
                    "drift_severity": drift_severity,
                    "traffic_5m": traffic_forecasts[1]["predicted_value"],
                    "attack_5m": attack_forecasts[1]["predicted_value"],
                    "actual_attack_5m": attack_forecasts[1]["actual_replay"],
                }
            )
            if len(self._history_log) > 100:
                self._history_log = self._history_log[-100:]
        return out

    def history(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(reversed(self._history_log))
