"""SHAP Explanation Stability Monitor (wraps existing cached explainer without duplication)."""
from __future__ import annotations

import collections
import threading
from typing import Any

import numpy as np


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    keys = sorted(set(a) | set(b))
    if not keys:
        return 1.0
    va = np.array([a.get(k, 0.0) for k in keys], dtype=np.float64)
    vb = np.array([b.get(k, 0.0) for k in keys], dtype=np.float64)
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def _jaccard_topk(a: dict[str, float], b: dict[str, float], k: int = 5) -> float:
    ta = {x for x, _ in sorted(a.items(), key=lambda kv: abs(kv[1]), reverse=True)[:k]}
    tb = {x for x, _ in sorted(b.items(), key=lambda kv: abs(kv[1]), reverse=True)[:k]}
    union = ta | tb
    return float(len(ta & tb) / len(union)) if union else 1.0


class ExplanationStabilityMonitor:
    """Tracks consistency of SHAP feature attributions across comparable events or versions."""

    def __init__(self, maxlen: int = 100) -> None:
        self._lock = threading.RLock()
        self._history: collections.deque[dict[str, Any]] = collections.deque(maxlen=maxlen)

    def record(self, category: str, model_version: str, contributions: dict[str, float]) -> None:
        with self._lock:
            self._history.append(
                {"category": category, "model_version": model_version, "contrib": dict(contributions)}
            )

    def summary(self) -> dict[str, Any]:
        with self._lock:
            by_cat: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
            for item in self._history:
                by_cat[item["category"]].append(item)

            per_category: dict[str, Any] = {}
            all_cos: list[float] = []
            for cat, items in by_cat.items():
                if len(items) < 2:
                    continue
                cos_vals = []
                jac_vals = []
                for i in range(1, len(items)):
                    cos_vals.append(_cosine(items[i - 1]["contrib"], items[i]["contrib"]))
                    jac_vals.append(_jaccard_topk(items[i - 1]["contrib"], items[i]["contrib"]))
                mean_c = float(np.mean(cos_vals))
                all_cos.append(mean_c)
                per_category[cat] = {
                    "samples": len(items),
                    "mean_cosine_similarity": round(mean_c, 4),
                    "mean_top5_jaccard": round(float(np.mean(jac_vals)), 4),
                    "status": "STABLE" if mean_c >= 0.70 else ("SHIFTING" if mean_c >= 0.40 else "UNSTABLE"),
                }

            return {
                "total_explanations_tracked": len(self._history),
                "overall_mean_cosine": round(float(np.mean(all_cos)), 4) if all_cos else None,
                "categories": per_category,
                "note": "SHAP attributions describe model behavior only — they do not prove real-world causality.",
            }
