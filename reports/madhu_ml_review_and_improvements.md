# CyberPredict AI — ML Architecture Review & Improvements Report (`madhu` branch)

## 1. Scope & Honesty Statement

This review audited all existing ML preprocessing, detection, temporal forecasting, calibration, explainability, and API serving modules **without rebuilding the project**, **without modifying frontend components**, **without duplicating Tharanesh's live capture code**, and **without overwriting trained models or fabricating metrics**.

> [!IMPORTANT]
> **Environment Note:** Raw datasets (`GeneratedLabelledFlows.zip`, `train_test_network.csv`) and `datasets/processed/` are gitignored and not present in this local Windows workspace. Therefore, existing artifacts in `trained_models/`, `experiments/`, and `reports/` were **inspected read-only and preserved intact**. No new benchmark scores are reported here until the updated scripts are re-run on the host containing the datasets.

---

## 2. Existing Architecture & Verified Audit Findings

### 2.1 Existing Artifacts Preserved (Read-Only Verified)
- `trained_models/detection_cicids/`: `binary_detector.joblib` (556.2 KB, `HistGradientBoosting`), `stage_detector.joblib` (1,587.5 KB, `XGBoost`), `shap_background.npy` (122.0 KB).
- `trained_models/detection_ton_iot/`: `binary_detector.joblib` (527.1 KB, `HistGradientBoosting`), `type_detector.joblib` (3,442.6 KB, `XGBoost`).
- `trained_models/forecast_baselines/`: `xgb_lag_forecaster.joblib` (1,678.8 KB).
- `trained_models/temporal/`: 6 PyTorch `.pt` checkpoints (`gru`, `lstm`, `transformer` × `cross_day`, `within_block`) + 2 scalers.

### 2.2 Concrete Bugs & Weaknesses Discovered

| # | Location | Severity | Finding | Status |
|---|---|---|---|---|
| 1 | `backend/models/train_forecast_baselines.py` | **High** | `LAG_CORE_FEATURES` referenced `"flow_pkts_s_mean"` while `cicids_pipeline.py` outputs `"flow_packets_s_mean"` — silently skipping **7 lag/rolling features**. | **Fixed** |
| 2 | `backend/models/train_detection_baselines.py` | **High** | `_feature_importance_summary()` returned `[]` (empty!) for both CIC-IDS2017 and ToN-IoT best binary detectors because `HistGradientBoostingClassifier` has neither `feature_importances_` nor `coef_`. | **Fixed** (added val `permutation_importance`) |
| 3 | `backend/models/train_forecast_baselines.py` | **High** | Calling `_eval_binary_horizons()` twice overwrote `xgb_lag_forecaster.joblib` (Protocol F1 `cross_day` silently replaced by Protocol F2 `within_block`). | **Fixed** (protocol-specific files + metadata) |
| 4 | `backend/models/train_detection_baselines.py` | **Medium** | `HistGradientBoostingClassifier` omitted `class_weight="balanced"`, and multiclass `XGBClassifier` omitted sample weights. | **Fixed** |
| 5 | `backend/models/train_detection_baselines.py` & `train_temporal_models.py` | **High** | Fixed threshold `0.5` caused `val_f1 = 0.0000` on unseen-day binary detection and `test_f1 = 0.0000` (`GRU within_block`) / `0.0056` (`LSTM cross_day`). | **Fixed** (val-only threshold tuning; both `@0.5` and `@val` reported) |
| 6 | `backend/forecasting/train_temporal_models.py` | **High** | Existing JSON shows all 3 architectures stopped at **`best_epoch = 1/13`** on `cross_day`, and `GRU within_block` hit temperature `T = 6.72` due to prior-rate shift (`24.5%` val → `6.7%` test). | **Addressed** (`GRUWorldModelV2`, focal loss option, per-horizon T, clock ablation CLI) |
| 7 | `backend/explainability/explainer.py` | **High** | `sin_time` carried **33.5%** of XGBoost `t+1` forecasting SHAP share (scripted lab schedule shortcut). Also `explain_single_flow_vector()` reloaded joblib & rebuilt `TreeExplainer` on **every request**. | **Fixed** (caching + `--no-clock` ablation) |
| 8 | `backend/api/routes.py` | **Medium** | `POST /api/detect` (`dataset="ton_iot"`) reloaded `joblib.load()` on every request. | **Fixed** (`_get_ton_iot_detector()` cache) |
| 9 | `backend/forecasting/forecaster.py` | **Medium** | Ran `backward()` saliency pass on every call and lacked thread lock around cache loading. | **Fixed** (`RLock`, `compute_saliency=False` fast path, `warm_up()`, `forecast_from_sequence()`) |
| 10 | `backend/forecasting/dataset.py` | **Low** | Minor `within_block` boundary mismatch: `fit_mask` sliced `len(idxs) * 0.60` of all rows instead of `has_full_horizon == 1` rows. | **Fixed** + added `assert_no_temporal_leakage()` |
| 11 | `backend/preprocessing/ton_iot_pipeline.py` | **Medium** | Missing/zero `duration` was silently turned into `bytes_per_sec = 0.0` / `pkts_per_sec = 0.0`, biasing missing vs. zero-rate distributions. | **Fixed** (preserves `NaN` + adds `duration_missing` & port/volume features) |
| 12 | `backend/preprocessing/cicids_pipeline.py` | **Medium** | Negative CICFlowMeter overflow artifacts (`Flow Duration < 0`, `Flow Bytes/s < 0`) were not audited/sanitized, and constant window features were not listed in metadata. | **Fixed** (preserves legitimate `-1` `Init_Win_bytes_*` sentinels) |
| 13 | `backend/preprocessing/run_preprocessing.py` | **Low** | Top-level `import resource` crashes on Windows. | **Fixed** (cross-platform fallback) |

---

## 3. Summary of Key Improvements Added

1. **Model Versioning & Metadata Registry (`backend/models/registry.py`):** SHA-256 checksums, feature schema hashing, sidecar `.metadata.json` writers, zero-ML-import `inspect_existing_models()` powering `GET /api/models/registry`, schema validation helper, and explicit `evaluation_context` tags.
2. **Metrics, Imbalance & Thresholding (`backend/models/metrics_utils.py`):** Added `balanced_accuracy`, `mcc`, `specificity`, `fpr`, `fnr`, `log_loss`, compact ROC curves, `per_class` breakdown, validation-only `find_optimal_threshold()` (`f1`/`f2`/`youden`/`balanced_accuracy`), `build_sample_weights()`, and optional `VarianceThreshold` / `signed_log1p` pipeline stages.
3. **Preprocessing Hardening (`backend/preprocessing/*`):** Negative-artifact auditing/sanitization (preserving TCP `-1` window sentinel), content-hash duplicate helper, constant-column auditing, optional `deduplicate_windows` flag, ToN-IoT `duration_missing` + semantic port/volume features while strictly keeping `is_temporal_suitable = False`.
4. **GRU Forecasting & Calibration (`backend/forecasting/*`):**
   - Existing `GRUWorldModel`, `LSTMWorldModel`, `TransformerWorldModel` remain **100% state-dict compatible** with all 6 saved checkpoints.
   - New regularized **`GRUWorldModelV2`** (`gru_v2`): input feature dropout & Gaussian jitter, residual gated fusion, decoupled attack/intensity/stage heads.
   - Added **per-horizon temperature scaling**, **Platt scaling**, **prior-odds shift diagnostic**, **focal loss option**, **clock-ablation CLI (`--no-clock`)**, **multi-seed CLI (`--seed`)**, and **`assert_no_temporal_leakage()`**.
   - Added thread-safe caching, `torch.inference_mode()` fast path (`compute_saliency=False`), and `forecast_from_sequence()` for live integration.
5. **Explainability & FastAPI (`backend/explainability/explainer.py`, `backend/api/routes.py`, `backend/api/schemas.py`):**
   - Cached `TreeExplainer` + model bundles (thread-safe).
   - Added `compute_permutation_feature_importance()`.
   - Added `GET /api/models/registry` and `compute_saliency` param on `GET /api/forecast`.
   - Enriched `/api/detect`, `/api/forecast`, and `/api/explainability/flow` with `confidence_summary` and `evaluation_context` (additive only — zero breaking changes).

---

## 4. Reproducible Commands (Run on Dataset Host)

```bash
# 1. Re-run Phase 2 preprocessing (optional — to populate new metadata fields)
python -m backend.preprocessing.run_preprocessing

# 2. Run improved detection baselines WITHOUT overwriting current artifacts (comparison run)
python -m backend.models.train_detection_baselines --imbalance-strategy balanced --output-suffix v2 --no-save-models

# 3. Run detection baselines with signed log1p transform comparison
python -m backend.models.train_detection_baselines --signed-log-transform --output-suffix v2_log1p --no-save-models

# 4. Run improved lagged forecasting baselines (fixes flow_packets_s_mean + protocol-separate saves)
python -m backend.models.train_forecast_baselines --output-suffix v2

# 5. Clock-ablation test (measures true behavioral signal without sin_time/cos_time shortcut)
python -m backend.models.train_forecast_baselines --no-clock --no-save-models

# 6. Train & compare GRU vs regularized GRU_V2 (with per-horizon temperature calibration)
python -m backend.forecasting.train_temporal_models --archs gru,gru_v2,lstm,transformer --per-horizon-temp --output-suffix v2

# 7. Clock-ablated GRU_V2 experiment
python -m backend.forecasting.train_temporal_models --archs gru,gru_v2 --no-clock --per-horizon-temp --output-suffix v2_no_clock

# 8. Regenerate SHAP explainability artifacts (uses cross_day bundle cleanly)
python -m backend.explainability.explainer
```

---

## 5. Experimental vs. Real-World Performance Note

All existing benchmark numbers in `experiments/*.json` and `reports/phase10_research_evaluation_report.md` come strictly from **offline academic datasets** (`CIC-IDS2017`, `ToN-IoT`). Static stratified scores (`F1 ≈ 0.998`) significantly overestimate operational generalization; unseen-day holdouts (`F1 ≈ 0.44–0.61` at `@0.5`), cross-dataset shift (`CIC → ToN-IoT` `F1 = 0.4581`), and cross-day forecasting (`GRU PR-AUC = 0.5995`, raw `Brier = 0.2672`) better reflect real deployment difficulty. Always validate models on target-environment traffic before relying on them in production.
