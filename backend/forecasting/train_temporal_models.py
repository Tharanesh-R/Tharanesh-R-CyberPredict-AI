"""Train & evaluate PyTorch Temporal World Models (GRU, LSTM, Transformer).

Follows strict chronological zero-leakage evaluation matching Phase 3:
  - Protocol F1 (cross_day): Train Mon-Wed, Val Thu, Test Fri (unseen Bot, PortScan -> DDoS)
  - Protocol F2 (within_block): 60/20/20 purged chronological inside each day block

Also performs Phase 5 validation-only temperature calibration and writes:
  - trained_models/temporal/{arch}_{protocol}.pt (best checkpoint + scaler + metadata)
  - experiments/phase4_temporal_models.json
  - experiments/phase5_calibration_multistep.json
  - reports/phase4_5_temporal_report.md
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from backend.app.config import (
    EXPERIMENTS_DIR,
    FORECAST_HORIZON,
    HISTORY_LENGTH,
    PROCESSED_CICIDS_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    STAGE_ORDER,
    TRAINED_MODELS_DIR,
    ensure_directories,
)
from backend.forecasting.calibration import (
    apply_temperature_scaling,
    fit_per_horizon_temperatures,
    fit_temperature_scaling,
    sigmoid,
)
from backend.forecasting.dataset import (
    SequenceSplit,
    TrafficSequenceDataset,
    build_sequence_split,
)
from backend.forecasting.temporal_models import build_temporal_model
from backend.models.metrics_utils import (
    compute_binary_metrics,
    compute_multiclass_metrics,
    compute_regression_metrics,
    find_optimal_threshold,
)
from backend.models.registry import (
    EXPERIMENTAL_CONTEXT,
    REGISTRY_SCHEMA_VERSION,
    build_model_metadata,
    save_model_metadata,
)

logger = logging.getLogger(__name__)


class BinaryFocalLossWithLogits(nn.Module):
    """Binary focal loss for imbalanced temporal attack forecasting."""

    def __init__(self, alpha: float = 0.65, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
        return (alpha_t * ((1.0 - pt) ** self.gamma) * bce).mean()


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def _predict_all(model: nn.Module, X: np.ndarray, batch_size: int = 128) -> dict[str, np.ndarray]:
    model.eval()
    atk_logits, int_preds, stg_logits, attns = [], [], [], []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i : i + batch_size].astype(np.float32))
        out = model(xb)
        atk_logits.append(out["attack_logits"].numpy())
        int_preds.append(out["intensity_pred"].numpy())
        stg_logits.append(out["stage_logits"].numpy())
        attns.append(out["attn_weights"].numpy())
    return {
        "attack_logits": np.concatenate(atk_logits, axis=0),
        "intensity_pred": np.concatenate(int_preds, axis=0),
        "stage_logits": np.concatenate(stg_logits, axis=0),
        "attn_weights": np.concatenate(attns, axis=0),
    }


def _evaluate_outputs(
    preds: dict[str, np.ndarray],
    y_atk: np.ndarray,
    y_rat: np.ndarray,
    y_stg: np.ndarray,
    temperature: float | list[float] = 1.0,
    horizon: int = FORECAST_HORIZON,
    threshold: float | list[float] = 0.5,
) -> dict[str, Any]:
    probs = apply_temperature_scaling(preds["attack_logits"], temperature)
    intens = np.clip(preds["intensity_pred"], 0.0, 1.0)
    stg_pred = np.argmax(preds["stage_logits"], axis=-1)

    horizons: dict[str, Any] = {}
    stage_horizons: dict[str, Any] = {}
    intensity_mae: dict[str, float] = {}
    intensity_rmse: dict[str, float] = {}

    for k in range(horizon):
        key = f"t+{k + 1}"
        thr_k = float(threshold[k]) if isinstance(threshold, (list, tuple)) else float(threshold)
        horizons[key] = compute_binary_metrics(
            y_atk[:, k], probs[:, k], threshold=thr_k, include_curves=(k == 0)
        )
        reg_m = compute_regression_metrics(y_rat[:, k], intens[:, k])
        intensity_mae[key] = reg_m["mae"]
        intensity_rmse[key] = reg_m["rmse"]
        stage_horizons[key] = compute_multiclass_metrics(
            y_stg[:, k], stg_pred[:, k], STAGE_ORDER
        )

    hs = [horizons[f"t+{k + 1}"] for k in range(horizon)]
    shs = [stage_horizons[f"t+{k + 1}"] for k in range(horizon)]
    # Any-attack-in-next-K derived from calibrated max probability across horizons
    any_true = (y_atk.max(axis=1) > 0).astype(int)
    any_prob = 1.0 - np.prod(1.0 - np.clip(probs, 0.0, 1.0), axis=1)
    any_metrics = compute_binary_metrics(any_true, any_prob, include_curves=True)

    return {
        "horizons": horizons,
        "intensity_mae": intensity_mae,
        "intensity_rmse": intensity_rmse,
        "stage_horizons": stage_horizons,
        "any_attack_nextK": any_metrics,
        "avg_f1": round(float(np.mean([h["f1"] for h in hs])), 6),
        "avg_pr_auc": round(float(np.mean([h["pr_auc"] for h in hs if h["pr_auc"] is not None])), 6),
        "avg_roc_auc": round(float(np.mean([h["roc_auc"] for h in hs if h["roc_auc"] is not None])), 6),
        "avg_brier": round(float(np.mean([h["brier_score"] for h in hs])), 6),
        "avg_ece": round(float(np.mean([h["ece"] for h in hs])), 6),
        "avg_intensity_mae": round(float(np.mean(list(intensity_mae.values()))), 6),
        "avg_stage_macro_f1": round(float(np.mean([s["f1_macro"] for s in shs])), 6),
        "avg_stage_weighted_f1": round(float(np.mean([s["f1_weighted"] for s in shs])), 6),
        "avg_stage_accuracy": round(float(np.mean([s["accuracy"] for s in shs])), 6),
    }


def _train_single_arch(
    arch: str,
    split: SequenceSplit,
    protocol: str,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 6e-4,
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.2,
    seed: int = RANDOM_SEED,
    loss_type: str = "bce",
    per_horizon_temp: bool = False,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    _set_seed(seed)
    input_dim = split.X_train.shape[2]
    model = build_temporal_model(
        arch=arch,
        input_dim=input_dim,
        horizon=split.horizon,
        num_stages=len(STAGE_ORDER),
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    )

    # Mild balanced pos_weight (avoid extreme logit shift hurting calibration)
    pos_rate = float(split.y_atk_train.mean())
    pos_w_val = min(max((1.0 - pos_rate) / max(pos_rate, 1e-4), 1.0), 2.5)
    if loss_type == "focal":
        atk_loss_fn: nn.Module = BinaryFocalLossWithLogits(alpha=0.65, gamma=2.0)
    else:
        atk_loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_w_val, dtype=torch.float32))
    reg_loss = nn.SmoothL1Loss()

    # Mildly weighted stage CE (avoid exploding gradients on rare classes)
    stg_counts = np.bincount(split.y_stg_train.ravel(), minlength=len(STAGE_ORDER)).astype(np.float32)
    stg_w = np.where(stg_counts > 0, np.sqrt(stg_counts.sum() / np.maximum(stg_counts, 1.0)), 0.0)
    if stg_w.sum() > 0:
        stg_w = stg_w / np.mean(stg_w[stg_w > 0])
    stg_w = np.clip(stg_w, 0.25, 3.0)
    ce_loss = nn.CrossEntropyLoss(weight=torch.tensor(stg_w, dtype=torch.float32))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2 if arch == "gru_v2" else 5e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_ds = TrafficSequenceDataset(split.X_train, split.y_atk_train, split.y_rat_train, split.y_stg_train)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    stage_loss_weight = 0.20 if protocol == "cross_day" else 0.5
    best_val_score = -1e9
    best_state = None
    best_epoch = 0
    patience = 12
    no_imp = 0
    history: list[dict[str, float]] = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        for xb, ya, yr, ys in train_loader:
            optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            l_atk = atk_loss_fn(out["attack_logits"], ya)
            l_int = reg_loss(out["intensity_pred"], yr)
            l_stg = ce_loss(out["stage_logits"].reshape(-1, len(STAGE_ORDER)), ys.reshape(-1))
            loss = l_atk + 2.0 * l_int + stage_loss_weight * l_stg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        # Validation check
        val_preds = _predict_all(model, split.X_val)
        val_probs = sigmoid(val_preds["attack_logits"])
        val_pr_aucs = []
        for k in range(split.horizon):
            m = compute_binary_metrics(split.y_atk_val[:, k], val_probs[:, k])
            if m["pr_auc"] is not None:
                val_pr_aucs.append(m["pr_auc"])
        val_pr = float(np.mean(val_pr_aucs)) if val_pr_aucs else 0.0
        val_brier = float(np.mean((val_probs - split.y_atk_val) ** 2))
        sel_score = val_pr - 0.15 * val_brier
        history.append(
            {
                "epoch": ep,
                "train_loss": round(ep_loss / max(n_batches, 1), 5),
                "val_pr_auc": round(val_pr, 5),
                "val_brier": round(val_brier, 5),
            }
        )
        if sel_score > best_val_score + 1e-4:
            best_val_score = sel_score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = ep
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    train_s = round(time.perf_counter() - t0, 2)
    if best_state is not None:
        model.load_state_dict(best_state)

    # Raw validation & test predictions
    val_preds = _predict_all(model, split.X_val)
    test_preds = _predict_all(model, split.X_test)

    # Phase 5: Temperature calibration fitted ONLY on validation split
    scalar_temp = fit_temperature_scaling(val_preds["attack_logits"], split.y_atk_val)
    horizon_temps = fit_per_horizon_temperatures(val_preds["attack_logits"], split.y_atk_val)
    chosen_temp: float | list[float] = horizon_temps if per_horizon_temp else scalar_temp

    # Validation-only threshold selection (never peek at test!)
    val_cal_probs = apply_temperature_scaling(val_preds["attack_logits"], chosen_temp)
    val_opt_thr = find_optimal_threshold(
        split.y_atk_val.ravel(), val_cal_probs.ravel(), metric="f1"
    )["threshold"]

    test_uncal = _evaluate_outputs(test_preds, split.y_atk_test, split.y_rat_test, split.y_stg_test, temperature=1.0)
    test_cal = _evaluate_outputs(test_preds, split.y_atk_test, split.y_rat_test, split.y_stg_test, temperature=chosen_temp)
    test_cal_tuned = _evaluate_outputs(
        test_preds, split.y_atk_test, split.y_rat_test, split.y_stg_test, temperature=chosen_temp, threshold=val_opt_thr
    )
    val_cal = _evaluate_outputs(val_preds, split.y_atk_val, split.y_rat_val, split.y_stg_val, temperature=chosen_temp)

    # Save checkpoint & versioned metadata sidecar (scaler saved once per protocol in main!)
    out_dir = TRAINED_MODELS_DIR / "temporal"
    ckpt_path = out_dir / f"{arch}_{protocol}.pt"
    if save_artifacts:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "schema_version": REGISTRY_SCHEMA_VERSION,
                "arch": arch,
                "protocol": protocol,
                "state_dict": model.state_dict(),
                "config": {
                    "input_dim": input_dim,
                    "hidden_dim": hidden_dim,
                    "num_layers": num_layers,
                    "horizon": split.horizon,
                    "history_len": split.history_len,
                    "num_stages": len(STAGE_ORDER),
                    "dropout": dropout,
                },
                "feature_cols": split.feature_cols,
                "stage_names": STAGE_ORDER,
                "temperature": chosen_temp,
                "scalar_temperature": scalar_temp,
                "per_horizon_temperatures": horizon_temps,
                "decision_threshold": val_opt_thr,
                "best_epoch": best_epoch,
                "seed": seed,
                "loss_type": loss_type,
                "evaluation_context": EXPERIMENTAL_CONTEXT,
            },
            ckpt_path,
        )
        save_model_metadata(
            ckpt_path,
            build_model_metadata(
                model_id=f"temporal_{arch}_{protocol}",
                task="multi_step_attack_forecasting",
                dataset="CIC-IDS2017",
                model_name=f"{arch.upper()}WorldModel",
                artifact_path=ckpt_path,
                feature_columns=split.feature_cols,
                class_names=STAGE_ORDER,
                protocol=protocol,
                is_temporal_suitable=True,
                is_forecasting=True,
                random_seed=seed,
                optimal_threshold=val_opt_thr,
                calibration_method=(
                    "per_horizon_temperature_scaling_val_nll"
                    if per_horizon_temp
                    else "temperature_scaled_validation_nll"
                ),
                temperature=chosen_temp,
                hyperparameters={
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "lr": lr,
                    "hidden_dim": hidden_dim,
                    "num_layers": num_layers,
                    "dropout": dropout,
                    "loss_type": loss_type,
                },
                metrics_summary={
                    "val_avg_pr_auc": val_cal["avg_pr_auc"],
                    "test_avg_pr_auc": test_cal["avg_pr_auc"],
                    "test_avg_roc_auc": test_cal["avg_roc_auc"],
                    "test_avg_brier_raw": test_uncal["avg_brier"],
                    "test_avg_brier_cal": test_cal["avg_brier"],
                    "test_avg_f1_at_0_5": test_cal["avg_f1"],
                    "test_avg_f1_at_val_thr": test_cal_tuned["avg_f1"],
                    "test_avg_stage_macro_f1": test_cal["avg_stage_macro_f1"],
                },
            ),
        )

    n_params = int(sum(p.numel() for p in model.parameters()))
    logger.info(
        "[%s/%s seed=%d] ep=%d/%d (%.1fs, params=%d) | test_pr=%.4f f1@0.5=%.4f f1@val(%.2f)=%.4f brier=%.4f->%.4f stage_mf1=%.4f",
        protocol,
        arch,
        seed,
        best_epoch,
        len(history),
        train_s,
        n_params,
        test_cal["avg_pr_auc"],
        test_cal["avg_f1"],
        val_opt_thr,
        test_cal_tuned["avg_f1"],
        test_uncal["avg_brier"],
        test_cal["avg_brier"],
        test_cal["avg_stage_macro_f1"],
    )

    return {
        "arch": arch,
        "protocol": protocol,
        "seed": seed,
        "loss_type": loss_type,
        "checkpoint": str(ckpt_path),
        "n_params": n_params,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "train_seconds": train_s,
        "temperature": chosen_temp,
        "scalar_temperature": scalar_temp,
        "per_horizon_temperatures": horizon_temps,
        "val_tuned_threshold": val_opt_thr,
        "history": history,
        "val_calibrated": {
            "avg_f1": val_cal["avg_f1"],
            "avg_pr_auc": val_cal["avg_pr_auc"],
            "avg_brier": val_cal["avg_brier"],
            "avg_ece": val_cal["avg_ece"],
        },
        "test_uncalibrated": {
            "avg_f1": test_uncal["avg_f1"],
            "avg_pr_auc": test_uncal["avg_pr_auc"],
            "avg_brier": test_uncal["avg_brier"],
            "avg_ece": test_uncal["avg_ece"],
            "horizons_t1_rel_curve": test_uncal["horizons"]["t+1"].get("reliability_curve", []),
        },
        "test_calibrated": test_cal,
        "test_calibrated_at_val_threshold": {
            "threshold": val_opt_thr,
            "avg_f1": test_cal_tuned["avg_f1"],
        },
    }


def _write_report(payload: dict[str, Any], cal_payload: dict[str, Any]) -> None:
    lines = [
        "# CyberPredict AI — Phase 4 & 5 Temporal World Model Report",
        "",
        f"- **Lookback window (L):** {HISTORY_LENGTH} minutes",
        f"- **Forecast horizon (K):** {FORECAST_HORIZON} minutes",
        f"- **Selected primary architecture (Cross-Day):** `{payload['selected_cross_day_model']}`",
        f"- **Selected primary architecture (Within-Block Stage):** `{payload['selected_within_block_model']}`",
        "",
        "## 1. Protocol F1 — Cross-Day Forecasting (Train Mon–Wed, Val Thu, Test Fri)",
        "",
        "| Architecture | Params | Best Ep | Avg F1 | Avg PR-AUC | Avg ROC-AUC | Brier (Raw→Cal) | ECE (Raw→Cal) | Intensity MAE | T |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arch, r in payload["cross_day"]["models"].items():
        u = r["test_uncalibrated"]
        c = r["test_calibrated"]
        lines.append(
            f"| {arch.upper()} | {r['n_params']:,} | {r['best_epoch']} | {c['avg_f1']:.4f} | {c['avg_pr_auc']:.4f} | {c['avg_roc_auc']:.4f} | {u['avg_brier']:.4f}→{c['avg_brier']:.4f} | {u['avg_ece']:.4f}→{c['avg_ece']:.4f} | {c['avg_intensity_mae']:.4f} | {r['temperature']:.2f} |"
        )

    lines += [
        "",
        "## 2. Protocol F2 — Within-Block Purged Chronological (60/20/20 + 5-min Gap)",
        "",
        "| Architecture | Binary Avg F1 | Binary PR-AUC | Brier (Cal) | Stage Macro-F1 | Stage Weighted-F1 | Stage Acc | Intensity MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arch, r in payload["within_block"]["models"].items():
        c = r["test_calibrated"]
        lines.append(
            f"| {arch.upper()} | {c['avg_f1']:.4f} | {c['avg_pr_auc']:.4f} | {c['avg_brier']:.4f} | {c['avg_stage_macro_f1']:.4f} | {c['avg_stage_weighted_f1']:.4f} | {c['avg_stage_accuracy']:.4f} | {c['avg_intensity_mae']:.4f} |"
        )

    # Horizon breakdown for selected cross-day model
    best_cd = payload["selected_cross_day_model"]
    cd_h = payload["cross_day"]["models"][best_cd]["test_calibrated"]["horizons"]
    lines += [
        "",
        f"## 3. Multi-Step Horizon Breakdown (`{best_cd.upper()}` — Cross-Day Test Friday)",
        "",
        "| Horizon | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC | Brier | Intensity MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    cd_int = payload["cross_day"]["models"][best_cd]["test_calibrated"]["intensity_mae"]
    for hkey, m in cd_h.items():
        lines.append(
            f"| {hkey} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m['brier_score']:.4f} | {cd_int[hkey]:.4f} |"
        )

    (REPORTS_DIR / "phase4_5_temporal_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate PyTorch temporal forecasting models.")
    parser.add_argument("--archs", type=str, default="gru,lstm,transformer", help="Comma-separated list (e.g. gru,gru_v2,lstm,transformer)")
    parser.add_argument("--loss", choices=["bce", "focal"], default="bce")
    parser.add_argument("--no-clock", action="store_true", help="Exclude sin_time/cos_time for clock-ablation evaluation.")
    parser.add_argument("--per-horizon-temp", action="store_true")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--output-suffix", type=str, default="")
    parser.add_argument("--no-save-models", action="store_true")
    args = parser.parse_args()

    ensure_directories()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    t0 = time.perf_counter()

    include_clock = not args.no_clock
    save_artifacts = not args.no_save_models
    meta = json.loads((PROCESSED_CICIDS_DIR / "cicids2017_metadata.json").read_text(encoding="utf-8"))
    base_cols: list[str] = meta["window_feature_columns"]
    win_df = pd.read_csv(PROCESSED_CICIDS_DIR / "cicids2017_windows_1min.csv")

    archs = [a.strip().lower() for a in args.archs.split(",") if a.strip()]
    results: dict[str, Any] = {}
    out_dir = TRAINED_MODELS_DIR / "temporal"

    for protocol in ("cross_day", "within_block"):
        split = build_sequence_split(
            win_df, base_cols, protocol=protocol, include_clock_features=include_clock
        )
        # Save scaler once per protocol (eliminates redundant writes inside arch loop)
        if save_artifacts:
            out_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(split.preprocessor, out_dir / f"scaler_{protocol}.joblib")

        logger.info(
            "Protocol=%s | clock=%s | X_train=%s X_val=%s X_test=%s",
            protocol,
            include_clock,
            split.X_train.shape,
            split.X_val.shape,
            split.X_test.shape,
        )
        proto_models: dict[str, Any] = {}
        for arch in archs:
            proto_models[arch] = _train_single_arch(
                arch,
                split,
                protocol=protocol,
                epochs=args.epochs,
                hidden_dim=args.hidden_dim,
                dropout=args.dropout,
                seed=args.seed,
                loss_type=args.loss,
                per_horizon_temp=args.per_horizon_temp,
                save_artifacts=save_artifacts,
            )
        results[protocol] = {
            "n_train": int(len(split.X_train)),
            "n_val": int(len(split.X_val)),
            "n_test": int(len(split.X_test)),
            "input_features": len(split.feature_cols),
            "include_clock_features": include_clock,
            "train_attack_rate": round(float(split.y_atk_train.mean()), 4),
            "val_attack_rate": round(float(split.y_atk_val.mean()), 4),
            "test_attack_rate": round(float(split.y_atk_test.mean()), 4),
            "models": proto_models,
        }

    # Select winning architectures STRICTLY by validation PR-AUC (zero test peeking!)
    sel_cd = max(
        archs,
        key=lambda a: (
            results["cross_day"]["models"][a]["val_calibrated"]["avg_pr_auc"]
            - 0.15 * results["cross_day"]["models"][a]["val_calibrated"]["avg_brier"]
        ),
    )
    sel_wb = max(
        archs,
        key=lambda a: (
            results["within_block"]["models"][a]["val_calibrated"]["avg_pr_auc"]
            - 0.15 * results["within_block"]["models"][a]["val_calibrated"]["avg_brier"]
        ),
    )

    payload = {
        "phase": 4,
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "is_forecasting": True,
        "evaluation_context": EXPERIMENTAL_CONTEXT,
        "seed": args.seed,
        "loss_type": args.loss,
        "include_clock_features": include_clock,
        "per_horizon_temperature": args.per_horizon_temp,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "history_length": HISTORY_LENGTH,
        "forecast_horizon": FORECAST_HORIZON,
        "selection_rule": "validation avg_pr_auc - 0.15 * avg_brier (strictly no test peeking)",
        "selected_cross_day_model": sel_cd,
        "selected_within_block_model": sel_wb,
        "cross_day": results["cross_day"],
        "within_block": results["within_block"],
    }
    suffix = f"_{args.output_suffix}" if args.output_suffix else ("_no_clock" if args.no_clock else "")
    (EXPERIMENTS_DIR / f"phase4_temporal_models{suffix}.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    # Save Phase 5 calibration & multi-step summary separately for clarity
    cal_payload = {
        "phase": 5,
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "method": (
            "Per-horizon temperature scaling (minimized on validation NLL)"
            if args.per_horizon_temp
            else "Temperature scaling (Platt-style scalar T minimized on validation NLL)"
        ),
        "selected_cross_day_model": sel_cd,
        "selected_within_block_model": sel_wb,
        "cross_day_calibration": {
            a: {
                "temperature": r["temperature"],
                "uncalibrated_brier": r["test_uncalibrated"]["avg_brier"],
                "calibrated_brier": r["test_calibrated"]["avg_brier"],
                "uncalibrated_ece": r["test_uncalibrated"]["avg_ece"],
                "calibrated_ece": r["test_calibrated"]["avg_ece"],
                "reliability_uncal": r["test_uncalibrated"]["horizons_t1_rel_curve"],
                "reliability_cal": r["test_calibrated"]["horizons"]["t+1"].get("reliability_curve", []),
            }
            for a, r in results["cross_day"]["models"].items()
        },
        "within_block_calibration": {
            a: {
                "temperature": r["temperature"],
                "uncalibrated_brier": r["test_uncalibrated"]["avg_brier"],
                "calibrated_brier": r["test_calibrated"]["avg_brier"],
                "uncalibrated_ece": r["test_uncalibrated"]["avg_ece"],
                "calibrated_ece": r["test_calibrated"]["avg_ece"],
                "reliability_uncal": r["test_uncalibrated"]["horizons_t1_rel_curve"],
                "reliability_cal": r["test_calibrated"]["horizons"]["t+1"].get("reliability_curve", []),
            }
            for a, r in results["within_block"]["models"].items()
        },
    }
    (EXPERIMENTS_DIR / f"phase5_calibration_multistep{suffix}.json").write_text(
        json.dumps(cal_payload, indent=2), encoding="utf-8"
    )
    if not suffix:
        _write_report(payload, cal_payload)
    logger.info(
        "Phase 4 & 5 complete in %.1fs | selected cross_day=%s within_block=%s",
        payload["runtime_seconds"],
        sel_cd,
        sel_wb,
    )


if __name__ == "__main__":
    main()
