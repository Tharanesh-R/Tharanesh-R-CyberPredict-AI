"""PyTorch Temporal World Model architectures for multi-step cyberattack forecasting.

All architectures encode a historical traffic sequence (B, L, F) and emit:
  - attack_logits: (B, K) future attack probability logits for t+1..t+K
  - intensity_pred: (B, K) future attack flow ratio in [0, 1]
  - stage_logits: (B, K, C) future attack stage logits for t+1..t+K
  - attn_weights: (B, L) temporal attention distribution over the L lookback minutes
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalAttentionPool(nn.Module):
    """Additive attention pooling over temporal hidden states (B, L, H) -> (B, H), (B, L)."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim // 2)
        self.score = nn.Linear(hidden_dim // 2, 1)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e = torch.tanh(self.proj(h))
        weights = torch.softmax(self.score(e).squeeze(-1), dim=-1)  # (B, L)
        context = torch.bmm(weights.unsqueeze(1), h).squeeze(1)  # (B, H)
        return context, weights


class MultiTaskForecastHeads(nn.Module):
    """Shared projection feeding binary risk, intensity ratio, and stage progression heads."""

    def __init__(self, in_dim: int, horizon: int, num_stages: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.horizon = horizon
        self.num_stages = num_stages
        self.shared = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.attack_head = nn.Linear(in_dim, horizon)
        self.intensity_head = nn.Linear(in_dim, horizon)
        self.stage_head = nn.Linear(in_dim, horizon * num_stages)

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.shared(z)
        return {
            "attack_logits": self.attack_head(h),
            "intensity_pred": torch.sigmoid(self.intensity_head(h)),
            "stage_logits": self.stage_head(h).view(-1, self.horizon, self.num_stages),
        }


class GRUWorldModel(nn.Module):
    """Multi-layer GRU Temporal World Model with additive temporal attention."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        horizon: int = 5,
        num_stages: int = 6,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_norm = nn.LayerNorm(input_dim)
        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.gru = nn.GRU(
            hidden_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn = TemporalAttentionPool(hidden_dim)
        self.heads = MultiTaskForecastHeads(hidden_dim * 2, horizon, num_stages, dropout=dropout)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h_in = F.gelu(self.in_proj(self.in_norm(x)))
        out, _ = self.gru(h_in)
        ctx, attn_w = self.attn(out)
        # Concatenate attention context with most recent minute state
        z = torch.cat([ctx, out[:, -1, :]], dim=-1)
        preds = self.heads(z)
        preds["attn_weights"] = attn_w
        return preds


class LSTMWorldModel(nn.Module):
    """Multi-layer LSTM Temporal World Model with additive temporal attention."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        horizon: int = 5,
        num_stages: int = 6,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_norm = nn.LayerNorm(input_dim)
        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.lstm = nn.LSTM(
            hidden_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn = TemporalAttentionPool(hidden_dim)
        self.heads = MultiTaskForecastHeads(hidden_dim * 2, horizon, num_stages, dropout=dropout)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h_in = F.gelu(self.in_proj(self.in_norm(x)))
        out, _ = self.lstm(h_in)
        ctx, attn_w = self.attn(out)
        z = torch.cat([ctx, out[:, -1, :]], dim=-1)
        preds = self.heads(z)
        preds["attn_weights"] = attn_w
        return preds


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 128) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class TransformerWorldModel(nn.Module):
    """Compact Transformer Temporal Encoder with explicit self-attention extraction."""

    def __init__(
        self,
        input_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        horizon: int = 5,
        num_stages: int = 6,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_norm = nn.LayerNorm(input_dim)
        self.in_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.attn = TemporalAttentionPool(d_model)
        self.heads = MultiTaskForecastHeads(d_model * 2, horizon, num_stages, dropout=dropout)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h_in = self.pos_enc(F.gelu(self.in_proj(self.in_norm(x))))
        out = self.encoder(h_in)
        ctx, attn_w = self.attn(out)
        z = torch.cat([ctx, out[:, -1, :]], dim=-1)
        preds = self.heads(z)
        preds["attn_weights"] = attn_w
        return preds


class GRUWorldModelV2(nn.Module):
    """Regularized GRU Temporal World Model with gated fusion & decoupled forecast heads.

    Designed specifically to mitigate epoch-1 cross-day overfitting observed in
    the original GRU baseline on small multi-day datasets (~1,400 train sequences):
      - Input feature dropout & training-time Gaussian jitter
      - Residual gated fusion of temporal attention context and last hidden state
      - Decoupled attack / intensity / stage heads so noisy stage loss doesn't
        degrade binary attack ranking.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 48,
        num_layers: int = 2,
        horizon: int = 5,
        num_stages: int = 6,
        dropout: float = 0.30,
        input_noise_std: float = 0.05,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.num_stages = num_stages
        self.input_noise_std = float(input_noise_std)

        self.in_norm = nn.LayerNorm(input_dim)
        self.in_drop = nn.Dropout(dropout * 0.5)
        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.gru = nn.GRU(
            hidden_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.attn = TemporalAttentionPool(hidden_dim)

        # Residual gated fusion between attention context and most-recent state
        self.fusion_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )
        self.post_drop = nn.Dropout(dropout)

        # Decoupled heads prevent multi-task gradient interference
        self.attack_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, horizon),
        )
        self.intensity_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, horizon),
        )
        self.stage_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, horizon * num_stages),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.training and self.input_noise_std > 0.0:
            x = x + torch.randn_like(x) * self.input_noise_std
        h_in = F.gelu(self.in_proj(self.in_drop(self.in_norm(x))))
        out, _ = self.gru(h_in)
        out = self.out_norm(out)
        ctx, attn_w = self.attn(out)
        last = out[:, -1, :]
        gate = self.fusion_gate(torch.cat([ctx, last], dim=-1))
        z = self.post_drop(gate * ctx + (1.0 - gate) * last)
        return {
            "attack_logits": self.attack_head(z),
            "intensity_pred": torch.sigmoid(self.intensity_head(z)),
            "stage_logits": self.stage_head(z).view(-1, self.horizon, self.num_stages),
            "attn_weights": attn_w,
        }


def build_temporal_model(
    arch: str,
    input_dim: int,
    horizon: int = 5,
    num_stages: int = 6,
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.2,
    input_noise_std: float = 0.05,
) -> nn.Module:
    """Factory creating GRU, GRU_V2, LSTM, or Transformer temporal world models."""
    key = arch.lower()
    if key == "gru":
        return GRUWorldModel(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            horizon=horizon,
            num_stages=num_stages,
            dropout=dropout,
        )
    if key == "gru_v2":
        return GRUWorldModelV2(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            horizon=horizon,
            num_stages=num_stages,
            dropout=max(dropout, 0.25),
            input_noise_std=input_noise_std,
        )
    if key == "lstm":
        return LSTMWorldModel(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            horizon=horizon,
            num_stages=num_stages,
            dropout=dropout,
        )
    if key == "transformer":
        return TransformerWorldModel(
            input_dim=input_dim,
            d_model=hidden_dim,
            nhead=4,
            num_layers=num_layers,
            horizon=horizon,
            num_stages=num_stages,
            dropout=dropout,
        )
    raise ValueError(f"Unsupported architecture: {arch!r}")
