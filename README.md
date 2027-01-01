# CyberPredict AI — SIH26153

A research-grade, offline-capable AI-powered **cyberattack forecasting platform** built with PyTorch, Scikit-learn, XGBoost, SHAP, FastAPI, React, TypeScript, and Recharts.

Unlike static intrusion detection systems (IDS), **CyberPredict AI strictly separates**:
1. **Current-flow intrusion detection** (classifying an observed network flow),
2. **Future attack probability forecasting** (`P(attack at t+1 … t+5)` minutes ahead from behavioral traffic sequences only), and
3. **Multi-step attack progression forecasting** (estimating likely upcoming attack stages with calibrated uncertainty, SHAP/attention explanations, and evidence-grounded MITRE ATT&CK mappings).

---

## Verified Local Datasets Used

Original archives in the parent directory remain **untouched and read-only** (symlinked under `datasets/original/`).

| Dataset | Role | Records | Timestamps |
|---|---|---:|---|
| **CIC-IDS2017 (`GeneratedLabelledFlows.zip`)** | Primary temporal forecasting & attack detection | **2,830,743** valid flows → **2,454** 1-min windows | Yes (Mon–Fri, Jul 3–7, 2017; 12h AM/PM fixed) |
| **ToN-IoT Network (`train_test_network.csv`)** | Static detection & cross-dataset evaluation **ONLY** | **190,474** deduplicated flows (from 211,043) | **No** (block-sorted, 9 label transitions) |

---

## Key Verified Results

### A. Static vs Unseen-Day Flow Detection (CIC-IDS2017)
- **Static 70/15/15 (Binary):** `HistGradientBoosting` **F1 = 0.9986**, `XGBoost` **F1 = 0.9983**, `RandomForest` **F1 = 0.9974**, `LogisticRegression` **F1 = 0.8256**.
- **Unseen-Day Chronological Holdout (Train Mon–Thu, Test Fri PM PortScan+DDoS):** `XGBoost` **PR-AUC = 0.8435, F1 = 0.4433**; `RandomForest` **PR-AUC = 0.8180, F1 = 0.4428**; `LogisticRegression` **PR-AUC = 0.7941, F1 = 0.6109**.
- **ToN-IoT Static Detection:** `HistGradientBoosting` binary **F1 = 0.9988**; `XGBoost` 10-class macro-F1 **0.9647** (Acc **0.9881**).
- **Cross-Dataset Zero-Shot Shift:** `CIC-IDS2017 → ToN-IoT` **F1 = 0.4581** (ROC-AUC **0.8642**, PR-AUC **0.9571**); `ToN-IoT → CIC-IDS2017` **F1 = 0.7366** (ROC-AUC **0.7340**).

### B. Chronological Future Attack Forecasting (`L=15m → K=5m`, Protocol F1: Train Mon–Wed → Val Thu → Test Fri)
All ML/DL models receive **ONLY behavioral traffic features** (no oracle labels).

| Model | Avg PR-AUC | Avg ROC-AUC | Avg Brier (Raw) | Avg Brier (Val-Cal.) | Avg F1 (@0.5) |
|---|---:|---:|---:|---:|---:|
| *Persistence `y_t` (oracle reference)* | *0.7570* | *0.8424* | *0.1553* | — | *0.8237* |
| LogisticRegression (lagged) | 0.4704 | 0.5113 | 0.3728 | — | 0.2991 |
| RandomForest (lagged) | 0.5099 | 0.4973 | 0.3665 | — | 0.0187 |
| HistGradientBoosting (lagged) | 0.4786 | 0.4581 | 0.4046 | — | 0.0796 |
| XGBoost (lagged) | 0.4770 | 0.4306 | 0.3850 | — | 0.1415 |
| **GRU World Model (PyTorch, Selected)** | **0.5995** | **0.5904** | **0.2672** | 0.2948 | 0.1711 |
| LSTM World Model (PyTorch) | 0.5268 | 0.5575 | 0.2892 | 0.3071 | 0.0056 |
| Transformer Encoder (PyTorch) | 0.5341 | 0.5799 | **0.2583** | 0.3015 | 0.0359 |

*(See [phase10_research_evaluation_report.md](reports/phase10_research_evaluation_report.md) for full analysis, Protocol F2 stage results, calibration shift findings, and dataset caveats.)*

---

## Quick Start & Live Monitoring (Kali Linux)

All models, processed datasets, SHAP artifacts, MITRE knowledge base, and the built React frontend (`frontend/dist`) are stored locally — **no internet connection is required to run the platform**.

### 1. Prerequisites & Permissions (Kali Linux)

```bash
# Install TShark (already present on Kali Linux by default)
sudo apt update && sudo apt install -y tshark

# Allow non-root packet metadata capture via dumpcap capabilities
sudo usermod -aG wireshark "$USER"
sudo dpkg-reconfigure wireshark-common   # choose "Yes" if prompted
# Log out & back in (or run `newgrp wireshark`) so group membership applies
```

Verify capture permissions:
```bash
id | grep wireshark && getcap /usr/bin/dumpcap
```

### 2. Start Backend & Dashboard (Single-Port Offline Mode)

> **Do NOT use `sudo` to start the backend.** `torch 2.14.1+cpu` is installed in your user site-packages (`~/.local/lib/python3.14/site-packages`), so `sudo` hides it and causes `ModuleNotFoundError: No module named 'torch'`. Non-root packet capture works via `wireshark` group + `dumpcap` capabilities.

```bash
cd "/home/chozhan/Desktop/New Folder/CyberPredict-AI"
./scripts/start_offline.sh
# Or directly (bind LAN):
.venv/bin/python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Open **`http://127.0.0.1:8000`** in any browser:
- Interactive API docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/api/health`
- Live interfaces: `http://127.0.0.1:8000/api/live/interfaces`
- Live alerts (`RULE_BASED`): `http://127.0.0.1:8000/api/live/alerts`

### 3. Optional Frontend Dev Server (Separate Terminal)

```bash
cd "/home/chozhan/Desktop/New Folder/CyberPredict-AI/frontend"
npm install && npm run dev
```

### 4. Dashboard Navigation (Clean Light Theme — 6 Pages)

- **Overview:** Monitoring status, interface & target IP, total packets, active flows, rule-based alerts, AI attack predictions, live network activity chart, and recent alerts.
- **Live Monitoring:** Start / Stop / Reset controls, ]interface selector, target IP display, Wi-Fi visibility notice, live packet & bandwidth charts, rule-based alerts, and captured flow table (AI Unavailable flows are never counted as Normal).
- **Traffic Analysis:** Live flow table with extracted CICFlowMeter-compatible feature inspection (`72` live + `6` zero-constant bulk features = `78`) plus historical CIC-IDS2017 window charts.
- **Attack Detection:** Strictly separated **Rule-Based Alerts** (with evidence & MITRE ATT&CK context) and **AI Flow Predictions** (CIC-IDS2017), plus Dataset Classifier, MITRE ATT&CK KB, Model Benchmarks, SHAP Explainability, and the honest **Unknown Activity Detection (Isolation Forest — `NOT_IMPLEMENTED`)** roadmap status.
- **Forecasting:** PyTorch **GRU World Model** (`15-min` historical context → `t+1..t+5m` probabilistic risk forecast), live readiness indicator, and Attack Progression Timeline.
- **Settings:** Editable safe lab configuration (interface, target IP, RFC1918/loopback-only authorized lab IPs), editable rule-based thresholds, system health, event logs, and dataset management.

### 5. Environment Variables (`.env.example`)

- `CYBERPREDICT_HOST` (`127.0.0.1` default; pass `0.0.0.0` to expose on local lab LAN)
- `CYBERPREDICT_PORT` (`8000` default)
- `CYBERPREDICT_DEFAULT_INTERFACE` (`wlan0` default)
- `CYBERPREDICT_AUTHORIZED_LAB_IPS` (`127.0.0.1,10.1.140.21,10.153.251.176,192.168.42.1` default — private RFC1918 / loopback IPs only)

### 6. Live Android (Termux) → Kali Controlled Lab Workflow

Target environment: **Kali laptop `wlan0`** (currently `10.1.140.21` on campus Wi-Fi, or `10.153.251.176` on hotspot, or `192.168.42.1` on `wlan0_ap`) and **Android phone running Termux** on the same private Wi-Fi network.

> **Wi-Fi Packet Visibility Limitation:** In standard managed (non-monitor) mode or when AP client isolation is enabled, TShark captures traffic addressed to/from this Kali host plus broadcast/multicast frames — not unicast traffic between other Wi-Fi devices.

1. Start CyberPredict AI (non-root):
   ```bash
   cd "/home/chozhan/Desktop/New Folder/CyberPredict-AI"
   .venv/bin/python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
   ```
2. Open **`http://127.0.0.1:8000`**, go to **Live Monitoring**, select **`wlan0`**, and click **Start Monitoring**.
3. In another Kali terminal, start the harmless JSON HTTP test target on port `8080`:
   ```bash
   python3 scripts/start_test_target.py --bind 0.0.0.0 --port 8080
   ```
4. Copy `scripts/termux_traffic_generator.py` to **Android Termux** (enforces private RFC1918 allowlist strictly: `127.0.0.1`, `10.1.140.21`, `10.153.251.176`, `192.168.42.1`) and run any of the **6 controlled lab scenarios**:
   ```bash
   pkg install -y python
   # Interactive menu (all 6 scenarios + clean quit)
   python termux_traffic_generator.py --target 10.1.140.21

   # Or direct CLI modes (replace target IP if on hotspot 10.153.251.176 or AP 192.168.42.1):
   python termux_traffic_generator.py --mode normal    --target 10.1.140.21
   python termux_traffic_generator.py --mode connect   --target 10.1.140.21
   python termux_traffic_generator.py --mode portscan  --target 10.1.140.21 --ports 8080,8081,8082,8083,8084,8085,8086,8087
   python termux_traffic_generator.py --mode burst     --target 10.1.140.21 --port 8080 --count 14 --rate 4
   python termux_traffic_generator.py --mode volume    --target 10.1.140.21 --port 8080
   python termux_traffic_generator.py --mode synthetic --target 10.1.140.21
   ```
   Press `Ctrl+C` anytime to stop cleanly.
   - **`normal`:** 6 gentle HTTP GET requests → updates traffic charts with **0 rule-based alerts**.
   - **`connect`:** 3 clean TCP handshakes to `:8080` → confirms capture & handshake tracking.
   - **`portscan`:** 8 predefined ports (`8080..8087`) → triggers **`TCP_PORT_SCAN`** (`RULE_BASED`, `ACTIVE`).
   - **`burst`:** 14 bounded TCP connections (`4 conn/s`, hard max `30`) → triggers **`REPEATED_TCP_ATTEMPTS`** (`RULE_BASED`, `ACTIVE`).
   - **`volume`:** Staged bounded HTTP responses (`256 B` → `16 KB` max) to test traffic volume variation.
   - **`synthetic`:** Clearly labelled synthetic mixed pattern (3 HTTP + 6-port probe) for anomaly evaluation.
   - When traffic stops, rolling metrics decay naturally and expired alerts shift from **`ACTIVE`** to **`RESOLVED`** / **`HISTORICAL`**.
5. Within 1–2 seconds, verify on the dashboard:
   - **Rule-Based Alerts** shows `RULE_BASED`, `TCP_PORT_SCAN`, `source_ip = <your Android LAN IP>`, `destination_ip = <your Kali IP>`, `distinct_dst_ports = 8`.
   - **Live Monitoring** & **Traffic Analysis** show real captured packets, TCP states, and extracted flow features.
   - **AI Classification** stays strictly separate (CIC-IDS2017 model only; 1-packet probes show **AI Unavailable**).
   - **Unknown Activity Detection (Isolation Forest)** is explicitly shown as `NOT_IMPLEMENTED` (architecture stub prepared in `backend/live/anomaly.py`, not yet trained).

### 7. Metric Formulas (Zero Double-Counting)

All unique flows are tracked by canonical 5-tuple (`src_ip:src_port->dst_ip:dst_port/proto`):
- **Suspicious Activity Rate (%)** = `unique(Rule-flagged ∪ AI-attack flows) / unique(Classified flows) × 100`
- **AI Attack Ratio (%)** = `unique(AI-predicted attack flows) / unique(AI-classified TCP/UDP flows) × 100`
- **Rule-Based Suspicious Flow Count** = number of unique flows flagged by the rule engine (`TCP_PORT_SCAN`, `REPEATED_TCP_ATTEMPTS`, `FAILED_CONNECTION_BURST`, `HIGH_CONNECTION_FREQUENCY`)
- **Unclassified / AI Unsupported Flows** (`<2` packets or non-TCP/UDP protocols like ICMP) are displayed explicitly and **never** counted as Normal.
- **Why Rule-Based & AI Ratios Can Differ:** During a real multi-port TCP scan (e.g., `10.153.251.235 → 10.153.251.176`), 1-packet SYN probes cannot be scored by the 78-feature CIC-IDS2017 flow model (`AI unavailable`), and 2-packet `SYN+RST` probes are often scored `NORMAL` by the 2017 lab model (`AI Attack Ratio = 0%`). Meanwhile, the `RULE_BASED` engine accurately flags all scan probe flows (`TCP_PORT_SCAN`), causing **Rule-Based Alert Categories** to populate while **AI-Predicted Attack Categories** honestly stays empty.

### 8. Automated Testing

No `PYTHONPATH` override is needed (`pyproject.toml` configures `pythonpath = ["."]`):
```bash
.venv/bin/python -m pytest -q
# or
pytest -q
```

### 9. Troubleshooting

- **`Address already in use` on port 8000:** stop any existing server with `pkill -f "uvicorn backend.main:app"` or launch on another port (`uvicorn backend.main:app --port 8001`).
- **No packets captured / permission error:** verify `groups` includes `wireshark` and `getcap /usr/bin/dumpcap` shows `cap_net_admin,cap_net_raw=eip`.
- **Android cannot reach `10.153.251.176`:** confirm both devices share the same Wi-Fi (AP client isolation disabled) and confirm Kali's current IP with `ip -brief addr show wlan0`.

### Suggested Offline Dataset Demo Flow
1. **Overview Dashboard:** Review real CIC-IDS2017 traffic totals (2.83M flows, 2,454 1-min windows), attack distribution, and live GRU forecast preview.
2. **Future Attack Forecasting:** Click **"Friday PortScan → DDoS Lead-In"** to run real PyTorch multi-step inference (`t+1..t+5`) with temporal attention weights.
3. **Attack Progression:** Switch between Tuesday Brute Force, Wednesday DoS Hulk, Friday Bot, PortScan, and DDoS to inspect stage transition probabilities.
4. **AI Model Performance:** Compare static detection vs unseen-day holdout vs cross-day forecasting baselines vs PyTorch temporal models and reliability calibration curves.
5. **Explainable AI:** Inspect real global/local SHAP TreeExplainer values and PyTorch input-gradient saliency.
6. **MITRE ATT&CK Mapping:** Browse offline technique mappings with required indicators and honest evidence limitations.

---

## Reproducing the Pipeline (CLI)

Designed for low-RAM CPU-only hosts (**3.5 GiB RAM**, peak preprocessing RSS **540.7 MiB**):

```bash
# Phase 2: Streaming preprocessing
PYTHONPATH=. .venv/bin/python -m backend.preprocessing.run_preprocessing

# Phase 3: Detection & lagged forecasting baselines
PYTHONPATH=. .venv/bin/python -m backend.models.train_detection_baselines
PYTHONPATH=. .venv/bin/python -m backend.models.train_forecast_baselines

# Phase 4 & 5: PyTorch Temporal World Models + calibration
PYTHONPATH=. .venv/bin/python -m backend.forecasting.train_temporal_models

# Phase 6: SHAP explainability artifacts
PYTHONPATH=. .venv/bin/python -m backend.explainability.explainer

# Phase 9: Automated verification suite
PYTHONPATH=. .venv/bin/python -m pytest -v tests/

# Rebuild React frontend
cd frontend && npm run build
```

---

## Project Structure

```text
CyberPredict-AI/
├── backend/
│   ├── api/            # FastAPI routes & Pydantic schemas
│   ├── app/            # Central config & attack-stage taxonomy
│   ├── explainability/ # SHAP TreeExplainer & attribution pipeline
│   ├── forecasting/    # Sequence dataset, GRU/LSTM/Transformer, calibration, inference
│   ├── mitre/          # Offline MITRE ATT&CK JSON KB & evidence-grounded mapper
│   ├── models/         # Metrics utilities, detection & lagged forecasting baselines
│   ├── preprocessing/  # Streaming CIC-IDS2017, static ToN-IoT, optional Scapy PCAP extractor
│   └── main.py         # FastAPI entry point serving API + built React SPA
├── frontend/           # React + TypeScript + Vite + Recharts (10-page dashboard)
├── datasets/
│   ├── original/       # Read-only symlinks to original archives
│   ├── processed/      # Clean temporal windows, flow sample, deduplicated ToN-IoT
│   └── uploads/        # Safe upload dropzone (<50 MB)
├── trained_models/     # Saved joblib detectors & 6 PyTorch .pt checkpoints
├── experiments/        # Exact JSON metrics for Phases 3–6
├── reports/            # Markdown phase & final research evaluation reports
├── scripts/            # Offline launcher (start_offline.sh)
└── tests/              # Pytest suite covering preprocessing, models, and all APIs
```
