"""Pydantic request/response schemas for CyberPredict AI REST API."""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class FlowPredictRequest(BaseModel):
    sample_index: Optional[int] = Field(
        default=None, ge=0, description="Optional index into cicids2017_flows_sample.csv"
    )
    features: Optional[dict[str, float]] = Field(
        default=None, description="Optional custom flow feature dictionary"
    )
    dataset: str = Field(default="cicids2017", pattern="^(cicids2017|ton_iot)$")


class ForecastRequest(BaseModel):
    window_index: Optional[int] = Field(default=None, ge=0)
    arch: Optional[str] = Field(default=None, pattern="^(gru|gru_v2|lstm|transformer)$")
    protocol: str = Field(default="cross_day", pattern="^(cross_day|within_block)$")
    compute_saliency: bool = Field(default=True)


class DatasetInspectRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)


class TrainRequest(BaseModel):
    target: str = Field(
        default="verify",
        pattern="^(verify|detection_baselines|forecast_baselines|temporal_models)$",
    )
    confirm_cpu_run: bool = Field(default=False)


class MitreMapRequest(BaseModel):
    stage: str = Field(..., min_length=1)
    probability: float = Field(..., ge=0.0, le=1.0)
    indicators: Optional[dict[str, float]] = None


class StandardMessage(BaseModel):
    status: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ConfidenceSummary(BaseModel):
    attack_probability: float = Field(..., ge=0.0, le=1.0)
    decision_threshold: float = Field(..., ge=0.0, le=1.0)
    predicted_class: str
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    threshold_margin: float = Field(..., ge=0.0, le=1.0)
    predictive_entropy_bits: float = Field(..., ge=0.0, le=1.0)
    confidence_band: str
    is_ood: bool = False
    calibration_method: str = "uncalibrated"
    temperature: Optional[float] = None
    evaluation_context: str = "experimental_offline_benchmark"
