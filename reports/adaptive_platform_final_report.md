# CyberPredict AI — Adaptive Network Defence & Autonomous Learning Platform Report

**Branch:** `tharanesh` (base `47a6a1a`, **not pushed or merged**)  
**Date:** 2027-01-01  
**Host:** Kali Linux, 16 vCPUs, CPU-only (`torch 2.14.1+cpu`), 3.5 GiB RAM

---

## 1. Completed Phases & Modules

| Phase | Module(s) | Status |
|---|---|---|
| **Phase 1: Audit & Gap Analysis** | `reports/adaptive_platform_gap_analysis.md` | Complete |
| **Phase 2: Advanced Live Monitoring & Storage** | `backend/live/{interfaces,flow_tracker,monitor,rules,detector}.py`, `backend/storage/database.py`, `backend/security/auth.py` | Complete |
| **Phase 3: Multi-Layer & Unknown Attack Detection** | `backend/live/unknown_detector.py`, `backend/intelligence/correlator.py`, `trained_models/anomaly/isolation_forest_cicids.joblib` | Complete & Trained |
| **Phase 4: Attack Frequency Intelligence** | `backend/intelligence/attack_intelligence.py` | Complete |
| **Phase 5: Concept Drift Detection** | `backend/drift/drift_detector.py` (Page-Hinkley, ADWIN-style windowing, KS-test, PSI, JS-divergence) | Complete |
| **Phase 6: Advanced Forecasting (`1m/5m/15m/30m`)** | `backend/forecasting/advanced_forecaster.py`, `experiments/multi_horizon_eval.json` | Complete & Backtested |
| **Phase 7: Automated Data Collection** | `backend/learning/data_collector.py`, `backend/learning/dataset_adapters.py` | Complete |
| **Phase 8: Autonomous Candidate Training** | `backend/learning/pipeline.py` (background worker, anti-poisoning, full metric suite) | Complete & Verified |
| **Phase 9: Registry, Atomic Promotion & Rollback** | `backend/learning/registry_store.py` (SQLite lifecycle + `os.replace()` pointer + SHA-256 tamper guard) | Complete & Tested |
| **Phase 10: Advanced React Dashboard** | `frontend/src/pages/AdaptiveDefencePage.tsx`, `frontend/src/App.tsx`, `frontend/src/services/api.ts`, `frontend/src/pages/LiveMonitorPage.tsx` (fixed threshold key check) | Complete & Built |
| **Phase 11: SHAP Stability, APIs & Testing** | `backend/explainability/stability.py`, `backend/api/platform_routes.py`, `backend/main.py`, `tests/test_adaptive_platform.py`, `tests/test_tharanesh_ids_upgrade.py` | Complete |

---

## 2. Actual Benchmark & Verification Results (Zero Fabricated Metrics)

### A. Unknown Attack Detector (`IsolationForest+ZDistance`, Benign-Only CIC-IDS2017)
- Trained on **5,000** benign flows (`2.95s` CPU); val benign FPR target **`2.0%`** (threshold `2.8987`); tested on **2,000** held-out benign + **2,000** attack flows.
- **ROC-AUC:** `0.6217` · **PR-AUC:** `0.5816` · **Precision:** `0.6777` · **Recall:** `0.2260` · **F1:** `0.3390` · **FPR:** `0.1075` · **Specificity:** `0.8925`
- **Stage recall (honest unsupervised baseline):** `DoS_DDoS = 0.3719`, `Bot_Infiltration = 0.0426`, `Reconnaissance / BruteForce / WebAttack = 0.0000` (confirming why deterministic rules + supervised models remain essential alongside anomaly detection).

### B. Multi-Horizon Chronological Ridge Backtest (`CIC-IDS2017`, `1,563` train / `671` test windows)
- **Traffic Volume (`flows/min`):** `t+1m` MAE `872.21` | `t+5m` MAE `1,220.91` | `t+15m` MAE `1,720.11` | `t+30m` MAE `1,440.75`
- **Attack Ratio (`0..1`):** `t+1m` MAE `0.0324` | `t+5m` MAE `0.0690` | `t+15m` MAE `0.1026` | `t+30m` MAE `0.0930`

### C. Autonomous Candidate Training & Gate Verification (`JOB-47D61ACB`)
- Incumbent (`binary_detector.joblib`, full split) on tail holdout (`n=1,333`): `F1=0.9981`, `Recall=1.0000`, `Precision=0.9963`, `FPR=0.0056`, `Brier=0.0016`, `ECE=0.0017`.
- Chronological 4,000-row candidate: `F1=0.8481`, `Recall=0.7419`, `Precision=0.9900`, `Brier=0.1576`, `ECE=0.1616`.
- **Decision:** Automatically **`REJECTED`** (`promoted: false`, production model untouched) — 8 mandatory gates caught the recall/F1/calibration regression cleanly.

### D. Automated Test & Build Results
- **Backend pytest (`.venv/bin/python -m pytest -q tests/`):** **`61 passed, 1 warning`** (`59.43s`, `0` failures).
  - Pre-existing pandas `FutureWarning` in `backend/preprocessing/ton_iot_pipeline.py:111`.
- **Frontend Vitest (`npm test`):** **`19 passed`** (`3` test files).
- **Frontend build (`tsc -b && vite build`):** **`0` errors** (`dist/assets/index-CMIc0WG9.js`).

---

## 3. Exact Commands

```bash
cd "/home/chozhan/Desktop/New Folder/CyberPredict-AI"

# Optional API key for remote/privileged management endpoints
export CYBERPREDICT_API_KEY="change-me-local-secret"
# Optional IP anonymization in SQLite persistence
export CYBERPREDICT_ANONYMIZE_IPS="false"

# Start backend + built React dashboard (DO NOT use sudo)
.venv/bin/python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000

# Retrain Layer 3 benign-only IsolationForest unknown detector
.venv/bin/python -m backend.live.unknown_detector

# Run all tests & frontend build
.venv/bin/python -m pytest -q tests/
cd frontend && npm test && npm run build
```

---

## 4. Known Limitations & Pending Tasks
- **Live 15m/30m forecasting:** Requires accumulating 15–30 real contiguous minutes of live monitoring windows; currently falls back transparently to historical replay without silent padding.
- **Unsupervised anomaly recall:** Benign-only `IsolationForest` flags volumetric `DoS_DDoS` outliers well but misses stealthy scans/brute-force; combine with Rules + Supervised models.
- **Wi-Fi visibility:** Standard managed-mode Wi-Fi captures host-bound and broadcast/multicast traffic only (not other clients' unicast frames).
- **Team Git integration:** Changes currently reside on `tharanesh` (uncommitted, not pushed or merged). Coordinate ownership splits when merging into `main`.
- **No external trusted threat-intel feed connected:** Label verification uses authorized manual/API provenance (`analyst_verified`, `trusted_feed`, `authorized_lab_ground_truth`).
- **Low-RAM constraint:** Candidate training uses bounded subsamples (`n_jobs=1`) to fit safely inside 3.5 GiB total RAM.
