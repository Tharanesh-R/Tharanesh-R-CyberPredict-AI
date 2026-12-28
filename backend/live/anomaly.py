"""Architecture interface for future Isolation Forest unknown-activity detection.

IMPORTANT:
No Isolation Forest model is trained, integrated, or active yet. This module
deliberately returns `NOT_IMPLEMENTED` / `implemented=False` and NEVER emits
fabricated anomaly scores or labels unknown traffic as malicious/normal.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseUnknownAnomalyDetector(ABC):
    """Contract for future unsupervised unknown-activity detectors."""

    @abstractmethod
    def status(self) -> dict[str, Any]:
        """Return honest training and integration readiness metadata."""

    @abstractmethod
    def score_batch(self, feature_vectors: list[dict[str, float]]) -> list[dict[str, Any]]:
        """Score compatible flow vectors once a validated model is trained."""


class IsolationForestAnomalyStub(BaseUnknownAnomalyDetector):
    """Placeholder implementation until an Isolation Forest model is trained & validated."""

    MODEL_NAME = "IsolationForest"

    def status(self) -> dict[str, Any]:
        return {
            "model": self.MODEL_NAME,
            "implemented": False,
            "trained": False,
            "active": False,
            "status": "NOT_IMPLEMENTED",
            "expected_input": "Exact validated CIC-IDS2017 compatible flow feature vector (72 live + 6 zero-constant)",
            "description": (
                "Architecture prepared for future unsupervised Isolation Forest unknown-activity "
                "detection. Not yet trained, integrated into live scoring, or evaluated — "
                "no anomaly scores are produced."
            ),
        }

    def score_batch(self, feature_vectors: list[dict[str, float]]) -> list[dict[str, Any]]:
        return [
            {
                "model": self.MODEL_NAME,
                "status": "NOT_IMPLEMENTED",
                "anomaly_score": None,
                "is_anomaly": None,
                "note": "Isolation Forest model is not trained or active yet.",
            }
            for _ in feature_vectors
        ]
