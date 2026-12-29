# CyberPredict AI — ML Interface Contracts (Madhu ↔ Tharanesh ↔ Akil)

**Schema Version:** `2.0.0`  
**Owner (ML Detection & Forecasting):** Madhu (`madhu` branch)

This document defines the stable, backward-compatible contracts between the ML modules, Tharanesh's live packet-capture/flow layer (`backend/live/*`), and Akil's FastAPI/SHAP integration layer (`backend/api/*`, `backend/explainability/*`).

---

## 1. Strict Capability Separation

| Capability | Module | Input | Output | Datasets Allowed |
|---|---|---|---|---|
| **Current-Flow Intrusion Detection** | `backend/live/detector.py` & `POST /api/detect` | Single 78-feature CIC-IDS2017 flow (or ToN-IoT static dict) | `ATTACK` / `BENIGN` + stage probs + OOD flag + confidence summary | CIC-IDS2017, ToN-IoT (static only) |
| **Temporal Attack Forecasting** | `backend/forecasting/forecaster.py` & `GET /api/forecast` | Chronological `(L=15, F)` 1-min traffic behavior sequence (no labels) | `t+1..t+5` attack probabilities, intensity ratio, stage probs, attention | **CIC-IDS2017 only** (never ToN-IoT) |
| **Explainability (SHAP / Saliency)** | `backend/explainability/explainer.py` & `POST /api/explainability/flow` | Single flow dict or cached artifact | Top-K SHAP contributions, base value, `shap_sum`, method tag | CIC-IDS2017, ToN-IoT |
| **Model Registry & Versioning** | `backend/models/registry.py` & `GET /api/models/registry` | Local `trained_models/` directory | SHA-256 checksums, feature schema hashes, calibration & provenance metadata | All local artifacts |

---

## 2. Interface with Tharanesh (`backend/live/*`)

**No duplicate packet capture:** All packet sniffing, flow assembly, and rule-based alerting stay strictly inside `backend/live/*`.

### 2.1 Flow Detection Contract (Existing — Preserved)
- Required schema: exact **78 CIC-IDS2017 features** (`72` live-extracted + `6` zero-constant bulk columns).
- Schema validator helper available in `backend/models/registry.py`:
  ```python
  missing, extra = validate_feature_vector_schema(feature_dict, expected_columns)
  ```
- Unclassifiable flows (`<2` packets, ICMP) must remain `UNCLASSIFIED` and never be coerced to `NORMAL`.
- Use `summarize_prediction_confidence(...)` when enriching live API payloads with entropy, threshold margin, and `confidence_band` (`HIGH`, `MODERATE`, `LOW`, `UNCERTAIN`, `LOW_OOD`).

### 2.2 Live Sequence Forecasting Contract (New — Additive)
When live telemetry accumulates real 1-minute aggregated windows (never padded silently as "ready"), call:
```python
engine.forecast_from_sequence(
    raw_sequence=window_matrix,      # shape (T, F), float32, matching bundle["feature_cols"]
    timestamps=window_timestamps,    # optional ISO timestamp strings
    arch="gru",                      # "gru" | "gru_v2" | "lstm" | "transformer"
    protocol="cross_day",            # "cross_day" | "within_block"
    compute_saliency=False,          # False enables torch.inference_mode() fast path
)
```
Returns:
- `sufficient_history` (`bool`) and `is_padded` (`bool`)
- `history_available_minutes` vs `history_length_required` (`15`)
- `forecast_steps` (`t+1..t+5`) with calibrated probability, uncalibrated probability, intensity, stage probs, and `confidence_summary`
- `temporal_attention` (`15` weights summing to `1.0`)
- `evaluation_context`: `"live_uncalibrated_lab_estimate"`

---

## 3. Interface with Akil (`backend/api/*` & SHAP)

All existing JSON response keys are preserved; new fields are strictly **additive**:

### 3.1 `POST /api/detect`
Additional fields:
- `schema_version`: `"2.0.0"`
- `evaluation_context`: `"experimental_offline_benchmark"`
- `decision_threshold`: `float` (defaults to `0.5` for legacy models; uses val-tuned threshold when stored)
- `confidence_summary`:
  ```json
  {
    "attack_probability": 0.9421,
    "decision_threshold": 0.5,
    "predicted_class": "ATTACK",
    "confidence_score": 0.9421,
    "threshold_margin": 0.4421,
    "predictive_entropy_bits": 0.3192,
    "confidence_band": "HIGH",
    "is_ood": false,
    "calibration_method": "uncalibrated",
    "temperature": null,
    "evaluation_context": "experimental_offline_benchmark"
  }
  ```

### 3.2 `GET /api/forecast`
- New optional query parameter: `compute_saliency=false` (skips PyTorch backward pass for lower API latency; default `true` keeps existing behavior).
- New accepted `arch` value: `gru_v2` (once trained on dataset host).
- Additional response fields: `schema_version`, `evaluation_context`, `decision_threshold`, `model_metadata` (`checkpoint_sha256`, `feature_count`, `best_epoch`), and `confidence_summary` on `summary` and every entry of `forecast_steps`.

### 3.3 `POST /api/explainability/flow`
- Now supports `dataset: "cicids2017" | "ton_iot"`.
- Uses **cached** detector bundles and `shap.TreeExplainer` instances (thread-safe).
- Additional fields: `schema_version`, `dataset`, `shap_method`, `evaluation_context`, `decision_threshold`, `shap_sum`, `confidence_summary`.
- When `TreeExplainer` fails or `shap` is unavailable, honestly sets `shap_method` to `"Fallback (...)"` instead of fabricating SHAP attribution labels.

### 3.4 `GET /api/models/registry` (New)
Returns fast, zero-ML-import metadata for all local artifacts under `trained_models/`:
- `registry_schema_version`, `evaluation_context`, `total_models`
- `detection_models[]` and `forecasting_models[]` (each with `artifact_sha256`, `artifact_size_bytes`, `is_temporal_suitable`, `is_forecasting`, `feature_count`, `has_sidecar_metadata`)
- Explicit `disclaimer` separating offline academic benchmarks from live real-world SOC performance.

---

## 4. Experimental vs. Real-World Performance Distinction

Every ML endpoint and metadata manifest explicitly distinguishes:
- **`experimental_offline_benchmark`**: Metrics computed on held-out CIC-IDS2017 or ToN-IoT splits (e.g., static 70/15/15 or chronological weekday splits).
- **`live_uncalibrated_lab_estimate`**: Predictions scored on live LAN/Wi-Fi traffic captured in controlled lab testing. CIC-IDS2017 (2017 lab traffic) does not generalize blindly to modern encrypted TLS 1.3 / QUIC traffic.
