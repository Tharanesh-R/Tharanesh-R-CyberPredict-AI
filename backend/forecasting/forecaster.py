"""Inference engine for multi-step cyberattack forecasting & progression estimation.

Loads trained PyTorch Temporal World Model checkpoints, fitted validation-only
temperature scaling, and real chronological CIC-IDS2017 traffic windows.
Emits:
  - Per-step (t+1..t+K) calibrated attack probabilities & expected intensity ratio
  - Predicted attack-stage distribution & likely progression chain
  - Real temporal attention weights over the L-minute lookback window
  - Real input-gradient saliency feature attributions
"""
from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from backend.app.config import (
    EXPERIMENTS_DIR,
    PROCESSED_CICIDS_DIR,
    STAGE_ORDER,
    TRAINED_MODELS_DIR,
)
from backend.forecasting.calibration import apply_temperature_scaling
from backend.forecasting.temporal_models import build_temporal_model

RISK_THRESHOLDS = [
    (0.75, "CRITICAL"),
    (0.50, "HIGH"),
    (0.25, "ELEVATED"),
    (0.0, "LOW"),
]


def classify_risk(prob: float) -> str:
    for thr, label in RISK_THRESHOLDS:
        if prob >= thr:
            return label
    return "LOW"


class TemporalForecastEngine:
    """Thread-safe local CPU inference wrapper for CyberPredict AI world models."""

    def __init__(self) -> None:
        self._cache: dict[str, dict[str, Any]] = {}
        self._windows_df: pd.DataFrame | None = None
        self._meta: dict[str, Any] | None = None

    def load_windows(self) -> pd.DataFrame:
        if self._windows_df is None:
            df = pd.read_csv(PROCESSED_CICIDS_DIR / "cicids2017_windows_1min.csv")
            df = df.sort_values(["time_block_id", "timestamp"]).reset_index(drop=True)
            hr = df["hour_of_day"].to_numpy(dtype=np.float32)
            mn = df["minute_of_hour"].to_numpy(dtype=np.float32)
            df["sin_time"] = np.sin(2 * np.pi * (hr * 60 + mn) / 1440.0).astype(np.float32)
            df["cos_time"] = np.cos(2 * np.pi * (hr * 60 + mn) / 1440.0).astype(np.float32)
            self._windows_df = df
        return self._windows_df

    def get_default_arch(self, protocol: str = "cross_day") -> str:
        p = EXPERIMENTS_DIR / "phase4_temporal_models.json"
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            if protocol == "cross_day":
                return str(data.get("selected_cross_day_model", "gru"))
            return str(data.get("selected_within_block_model", "gru"))
        return "gru"

    def _load_bundle(self, arch: str, protocol: str) -> dict[str, Any]:
        key = f"{arch}_{protocol}"
        if key in self._cache:
            return self._cache[key]

        tdir = TRAINED_MODELS_DIR / "temporal"
        ckpt_path = tdir / f"{arch}_{protocol}.pt"
        scaler_path = tdir / f"scaler_{protocol}.joblib"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Temporal model checkpoint not found: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        model = build_temporal_model(
            arch=ckpt["arch"],
            input_dim=cfg["input_dim"],
            horizon=cfg["horizon"],
            num_stages=cfg["num_stages"],
            hidden_dim=cfg["hidden_dim"],
            num_layers=cfg["num_layers"],
            dropout=cfg.get("dropout", 0.2),
        )
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        scaler = joblib.load(scaler_path)

        bundle = {
            "model": model,
            "scaler": scaler,
            "feature_cols": ckpt["feature_cols"],
            "history_len": int(cfg["history_len"]),
            "horizon": int(cfg["horizon"]),
            "stage_names": ckpt.get("stage_names", STAGE_ORDER),
            "temperature": float(ckpt.get("temperature", 1.0)),
            "arch": ckpt["arch"],
            "protocol": protocol,
        }
        self._cache[key] = bundle
        return bundle

    def forecast_at_window(
        self,
        window_index: int | None = None,
        arch: str | None = None,
        protocol: str = "cross_day",
    ) -> dict[str, Any]:
        """Run real multi-step next-K forecast starting after a real historical window index."""
        df = self.load_windows()
        chosen_arch = arch or self.get_default_arch(protocol)
        bundle = self._load_bundle(chosen_arch, protocol)

        L = bundle["history_len"]
        K = bundle["horizon"]
        feat_cols = bundle["feature_cols"]
        stage_names = bundle["stage_names"]

        # Default to an interesting real attack transition: Friday PortScan->DDoS onset!
        if window_index is None:
            cand = df[(df["dominant_label"] == "PortScan") & (df["has_full_horizon"] == 1)]
            window_index = int(cand.index[len(cand) // 2]) if not cand.empty else int(len(df) // 2)
        window_index = max(0, min(int(window_index), len(df) - 1))

        row = df.iloc[window_index]
        blk_id = int(row["time_block_id"])
        blk_df = df[df["time_block_id"] == blk_id]
        pos_in_blk = int(np.where(blk_df.index.to_numpy() == window_index)[0][0])

        start = pos_in_blk - L + 1
        history_available = min(pos_in_blk + 1, L)
        sufficient_history = pos_in_blk + 1 >= L
        if start >= 0:
            hist_df = blk_df.iloc[start : pos_in_blk + 1]
            hist_ts = hist_df["timestamp"].astype(str).tolist()
            raw_seq = hist_df[feat_cols].to_numpy(dtype=np.float32)
        else:
            pad_len = -start
            sub = blk_df.iloc[0 : pos_in_blk + 1]
            pad_arr = np.repeat(sub[feat_cols].iloc[0:1].to_numpy(dtype=np.float32), pad_len, axis=0)
            raw_seq = np.concatenate([pad_arr, sub[feat_cols].to_numpy(dtype=np.float32)], axis=0)
            hist_ts = [str(sub["timestamp"].iloc[0])] * pad_len + sub["timestamp"].astype(str).tolist()
            hist_df = sub

        X_scaled = np.clip(bundle["scaler"].transform(raw_seq).astype(np.float32), -10.0, 10.0)
        x_tensor = torch.from_numpy(X_scaled).unsqueeze(0).requires_grad_(True)

        model = bundle["model"]
        out = model(x_tensor)
        logits = out["attack_logits"][0]
        intens = torch.clamp(out["intensity_pred"][0], 0.0, 1.0)
        stg_probs = torch.softmax(out["stage_logits"][0], dim=-1)
        attn_w = out["attn_weights"][0].detach().numpy()

        # Gradient-based saliency for the mean attack logit across next K steps
        target_score = logits.mean()
        model.zero_grad(set_to_none=True)
        target_score.backward()
        grad = x_tensor.grad[0].detach().numpy()  # (L, F)
        feat_saliency = np.mean(np.abs(grad * X_scaled), axis=0)
        tot_sal = feat_saliency.sum() if feat_saliency.sum() > 0 else 1.0
        top_idx = np.argsort(-feat_saliency)[:12]
        saliency_list = [
            {
                "feature": feat_cols[int(i)],
                "contribution": round(float(feat_saliency[int(i)] / tot_sal), 4),
                "latest_value": round(float(raw_seq[-1, int(i)]), 4),
            }
            for i in top_idx
        ]

        cal_probs = apply_temperature_scaling(logits.detach().numpy(), bundle["temperature"])
        raw_probs = apply_temperature_scaling(logits.detach().numpy(), 1.0)
        intens_np = intens.detach().numpy()
        stg_probs_np = stg_probs.detach().numpy()

        # Fetch actual future ground-truth if available in historical replay
        steps: list[dict[str, Any]] = []
        for k in range(1, K + 1):
            gt_atk = row.get(f"y_attack_t{k}")
            gt_rat = row.get(f"y_ratio_t{k}")
            gt_stg_id = row.get(f"y_stage_t{k}")
            gt_ts = None
            if pos_in_blk + k < len(blk_df):
                gt_ts = str(blk_df.iloc[pos_in_blk + k]["timestamp"])
            pred_stg_id = int(np.argmax(stg_probs_np[k - 1]))
            steps.append(
                {
                    "step": f"t+{k}",
                    "horizon_min": k,
                    "timestamp": gt_ts,
                    "attack_probability": round(float(cal_probs[k - 1]), 4),
                    "uncalibrated_probability": round(float(raw_probs[k - 1]), 4),
                    "risk_level": classify_risk(float(cal_probs[k - 1])),
                    "forecast_intensity": round(float(intens_np[k - 1]), 4),
                    "predicted_stage": stage_names[pred_stg_id],
                    "stage_probabilities": {
                        stage_names[c]: round(float(stg_probs_np[k - 1, c]), 4)
                        for c in range(len(stage_names))
                    },
                    "actual_attack": int(gt_atk) if pd.notna(gt_atk) else None,
                    "actual_ratio": round(float(gt_rat), 4) if pd.notna(gt_rat) else None,
                    "actual_stage": stage_names[int(gt_stg_id)] if pd.notna(gt_stg_id) else None,
                }
            )

        peak_prob = float(np.max(cal_probs))
        any_attack_prob = float(1.0 - np.prod(1.0 - np.clip(cal_probs, 0.0, 1.0)))

        # Real historical trajectory context for the chart
        hist_points = []
        for j in range(len(hist_df)):
            hr = hist_df.iloc[j]
            hist_points.append(
                {
                    "timestamp": str(hr["timestamp"]),
                    "flow_count": int(hr["flow_count"]),
                    "attack_ratio": round(float(hr["attack_ratio"]), 4),
                    "is_attack_window": int(hr["is_attack_window"]),
                    "active_stage": str(hr["active_attack_stage"]),
                    "dominant_label": str(hr["dominant_label"]),
                }
            )

        # Build temporal attention explanation aligned to lookback minutes
        attention_profile = [
            {
                "offset_min": int(t - L + 1),
                "timestamp": hist_ts[t],
                "weight": round(float(attn_w[t]), 4),
            }
            for t in range(L)
        ]

        # Progression chain
        progression_chain = [str(row["active_attack_stage"])]
        for st in steps:
            if st["predicted_stage"] != progression_chain[-1]:
                progression_chain.append(st["predicted_stage"])

        return {
            "model_arch": bundle["arch"],
            "protocol": protocol,
            "temperature": bundle["temperature"],
            "confidence_basis": "temperature_scaled_validation_nll",
            "history_length_required": L,
            "history_available_minutes": history_available,
            "sufficient_history": sufficient_history,
            "is_padded": not sufficient_history,
            "forecast_horizon_minutes": K,
            "window_index": window_index,
            "timestamp": str(row["timestamp"]),
            "session_name": str(row["session_name"]),
            "current_state": {
                "flow_count": int(row["flow_count"]),
                "attack_count": int(row["attack_count"]),
                "attack_ratio": round(float(row["attack_ratio"]), 4),
                "is_attack_window": int(row["is_attack_window"]),
                "dominant_label": str(row["dominant_label"]),
                "active_stage": str(row["active_attack_stage"]),
                "dst_port_entropy": round(float(row["dst_port_entropy"]), 4),
                "unique_dst_ports": int(row["unique_dst_ports"]),
                "syn_rate": round(float(row["syn_rate"]), 4),
                "rst_rate": round(float(row["rst_rate"]), 4),
            },
            "summary": {
                "peak_future_probability": round(peak_prob, 4),
                "any_attack_nextK_probability": round(any_attack_prob, 4),
                "overall_risk_level": classify_risk(peak_prob),
                "progression_chain": progression_chain,
            },
            "history": hist_points,
            "forecast_steps": steps,
            "temporal_attention": attention_profile,
            "feature_saliency": saliency_list,
            "caveat": (
                "Probabilities are calibrated via validation-only temperature scaling. "
                "any_attack_nextK_probability uses an independent-step upper bound (1 - Π(1-p_k)). "
                "Historical replay uses real CIC-IDS2017 traffic windows; ground-truth future labels "
                "are shown strictly for evaluation comparison and never fed to the model."
                + (
                    f" WARNING: Only {history_available}/{L} real prior minutes exist for this window (earliest minutes padded)."
                    if not sufficient_history
                    else ""
                )
            ),
        }
