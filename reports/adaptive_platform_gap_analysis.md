# CyberPredict AI — Phase 1 Architecture & Gap Analysis Report

**Branch:** `tharanesh` (base commit `47a6a1a`, preserving uncommitted IDS upgrades)  
**Host Environment:** Kali Linux, 16 vCPUs, CPU-only (`torch 2.14.1+cpu`), **3.5 GiB total RAM (~507 MiB available)**, 239 GiB free disk, TShark `4.6.10`, non-root `dumpcap` (`cap_net_admin,cap_net_raw=eip`).

## 1. Existing Capabilities (Verified in Code)
- **Live Capture & Flow Assembly (`backend/live/*`):** Non-root TShark metadata capture (`-B 2`, bounded stderr drain, option-injection guard), O(1) `OrderedDict` LRU `FlowTracker` (3,500 flow cap, 72 live + 6 zero-constant CIC-IDS2017 features), TCP state machine (`SYN`/`SYN+ACK`/`RST`), dynamic DNS resolver check, `ICMP_BURST` rule, `capture_health`, WebSocket stream (`WS /api/live/ws`).
- **Supervised ML Detection (`backend/models/*`, `trained_models/`):** Preserved `HistGradientBoosting` (binary) and `XGBoost` (stage/type) models for CIC-IDS2017 and ToN-IoT (static only). Shared `backend/models/registry.py` (v2.0.0) provides SHA-256 checksums, schema hashes, entropy, and `confidence_summary`.
- **Temporal Forecasting (`backend/forecasting/*`):** Trained PyTorch GRU/LSTM/Transformer checkpoints (`L=15m → K=5m`) with validation temperature scaling and `forecast_from_sequence()`.
- **Explainability & MITRE (`backend/explainability/*`, `backend/mitre/*`):** Cached SHAP `TreeExplainer`, gradient saliency, and evidence-grounded offline MITRE ATT&CK knowledge base.
- **Frontend (`frontend/src/*`):** React 18 + TypeScript + Vite + Recharts SOC dashboard with `LiveDataContext`, typed API client, `ErrorBoundary`, `AlertDetailDrawer`, MITRE matrix, SHAP diverging chart, and Vitest suite (`19/19` passing).

## 2. Missing Capabilities & Gaps Identified
| Area | Gap in Current Codebase | Resolution |
|---|---|---|
| **Persistence** | All live flows, alerts, logs, and config live in RAM only and vanish on restart. | Add SQLite WAL store (`backend/storage/database.py`) with indexes, retention pruning, IP anonymization, and online backup. |
| **Unknown Attack Detection** | `backend/live/anomaly.py` is an unimplemented stub (`NOT_IMPLEMENTED`). | Train & validate `IsolationForest` + diagonal z-distance ensemble on real CIC-IDS2017 benign flows (`backend/live/unknown_detector.py`); emit `NORMAL`/`KNOWN_ATTACK`/`UNKNOWN_SUSPICIOUS`/`UNCLASSIFIED`/`INSUFFICIENT_DATA`. |
| **Threat Correlation** | Alerts group only by simple rule key; no cross-layer pattern/cluster correlation across rules + AI + unknown anomalies. | Add `backend/intelligence/correlator.py` with behavioral signatures, time-window grouping, and deduplicated `pattern_id`. |
| **Attack Frequency Intelligence** | No multi-window (`realtime`, `1m`, `5m`, `15m`, `1h`, `24h`, custom) trend/comparison engine or confirmed-vs-suspected-vs-unknown split. | Add `backend/intelligence/attack_intelligence.py` backed by SQLite events & aggregates. |
| **Concept Drift Detection** | Only static per-flow background `|z|` OOD flag; no streaming drift detectors (`river` not installed). | Add pure NumPy/SciPy `backend/drift/drift_detector.py` (Page-Hinkley, ADWIN-style adaptive windowing, KS-test, PSI, JS-divergence, 5 drift severities). |
| **Multi-Horizon Forecasting** | Supports `t+1..t+5m` attack forecasts; lacks separate traffic vs attack forecasting and `15m`/`30m` backtested horizons. | Add `backend/forecasting/advanced_forecaster.py` preserving existing PyTorch models, honestly distinguishing calibrated short-horizon DL from validated statistical longer horizons. |
| **Automated Data Collection & Poisoning Guards** | No separate continuous-learning sample store, provenance tracking, anonymization, or anti-poisoning verification workflow. | Add `backend/learning/data_collector.py` enforcing `UNLABELLED` default for live predictions and explicit trusted provenance before supervised training. |
| **Autonomous Training, Atomic Deployment & Rollback** | `POST /api/models/train` returns manual CLI commands only; no lifecycle DB, acceptance gates, atomic pointer swap, or rollback. | Add `backend/learning/dataset_adapters.py`, `backend/learning/registry_store.py`, and `backend/learning/pipeline.py` (background worker, full metric suite, atomic `os.replace()` pointer, SHA-256 verification, rollback). |
| **SHAP Stability** | No tracking of explanation drift/stability across flows or model versions. | Add `backend/explainability/stability.py` (cosine similarity + top-K Jaccard). |
| **API Auth & Audit Trail** | Mutating endpoints lack optional API-key auth and persistent audit logging. | Add `backend/security/auth.py` (`CYBERPREDICT_API_KEY` HMAC check + SQLite `audit_logs`). |
| **Dashboard Coverage** | Missing Unknown Detection, Attack Intelligence, Autonomous Learning Centre, Model Intelligence, Predictive Multi-Horizon, and Persistent Event History views; `LiveMonitorPage.tsx` also fails 1 pytest key check. | Extend Akil's typed SOC frontend cleanly and restore the missing threshold summary keys. |

## 3. Technical Limitations & Compatibility Notes
- **Low RAM (507 MiB available):** All background training runs on bounded subsamples (`n_jobs=1`), sequential single job lock, and lightweight sklearn models for candidate retraining so live monitoring never OOMs.
- **No raw packet payload storage:** Only flow headers, extracted features, and metadata persist by default.
- **Dataset schemas:** CIC-IDS2017 (`78` features) and ToN-IoT (`static only`, no timestamps) are kept strictly separated through dataset adapters.
- **Existing working APIs & tests preserved:** All `/api/*` and `/api/live/*` routes remain backward-compatible. Original datasets (`datasets/original/*`) and existing `trained_models/*` artifacts are never overwritten.
- **Git constraint:** Working solely on `tharanesh` without pushing or merging.
- **Pre-existing minor issues noted:** Pandas `FutureWarning` in `ton_iot_pipeline.py:111`; `LiveMonitorPage.tsx` missing 5 config key labels (fixed in Phase 10).

## 4. Phased Implementation Sequence
1. Phase 1: Architecture & gap analysis (this report)
2. Phase 2–3: SQLite WAL store, auth/audit core, trained `IsolationForest` unknown detector, threat correlator
3. Phase 4–6: Attack frequency intelligence, drift monitoring (Page-Hinkley/ADWIN/KS/PSI/JS), advanced traffic vs attack forecaster (`1m/5m/15m/30m`)
4. Phase 7–9: Continuous-learning data collector, dataset adapters, SQLite model lifecycle registry, autonomous candidate training/validation/atomic promotion/rollback
5. Phase 10–11: SHAP stability, `platform_routes.py` API wiring, live monitor integration, React dashboard sections, comprehensive tests, real benchmarks & final report.
