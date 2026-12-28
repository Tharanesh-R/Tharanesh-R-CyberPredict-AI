# CyberPredict AI (SIH26153) — Final Research Evaluation Report

## 1. Executive Summary

CyberPredict AI implements a reproducible, CPU-compatible, offline-capable network cyberattack forecasting platform evaluated strictly without data leakage or synthetic metric inflation. Across **2,830,743 valid CIC-IDS2017 flows** (streamed at **540.7 MiB peak RSS** on a 3.5 GiB RAM host) and **190,474 deduplicated ToN-IoT static flows**, we demonstrate:

1. **Detection vs. Generalization Gap:** Static stratified detection achieves **F1 = 0.9986** (`HistGradientBoosting`), whereas **chronological unseen-day detection** (Train Mon–Thu, Test Fri PM PortScan+DDoS) drops sharply to **F1 = 0.44–0.61** (PR-AUC `0.79–0.84`).
2. **Temporal World Models Outperform Tabular Lag Baselines on Cross-Day Forecasting:** Under strict **Protocol F1** (Train Mon–Wed, Val Thu, Test Fri; behavioral features only, no oracle labels), the validation-selected **PyTorch GRU World Model** achieves **Avg PR-AUC = 0.5995** and **raw Brier = 0.2672**, outperforming Logistic Regression (`0.4704`), XGBoost (`0.4770`), HistGradientBoosting (`0.4786`), and Random Forest (`0.5099`) on both ranking and probability accuracy.
3. **Prior-Rate Shift Affects Probability Calibration:** Under both cross-day (`14.5%` train → `20.0%` val → `44.1%` test attack rate) and within-block (`25.4%` train → `25.3%` val → `6.1%` test) chronological splits, scalar temperature scaling fit solely on validation data cannot compensate for class-prior shift (`GRU` cross-day Brier: `0.2672 → 0.2948`; `within_block`: `0.0580 → 0.0916`). Reporting both raw and calibrated Brier/ECE exposes this real operational challenge honestly.
4. **Cross-Dataset Domain Shift Is Real:** Zero-shot transfer from `CIC-IDS2017 → ToN-IoT` retains strong ranking (**ROC-AUC = 0.8642, PR-AUC = 0.9571**) but suffers severe threshold shift (**F1 = 0.4581**, Recall `0.2972`).

---

## 2. Experimental Design & Leakage Prevention

- **Timestamp Integrity:** Corrected CIC-IDS2017's missing 12h AM/PM marker (hours `1–5` → `13–17`), dropped duplicate `Fwd Header Length`, stripped `288,602` empty trailing rows from Thursday Morning, and normalized Windows-1252 `\x96` bytes.
- **No Cross-Gap Leakage:** Future targets (`t+1 … t+5`) and lookback sequences (`L=15 min`) are strictly scoped within contiguous `time_block_id` weekday sessions.
- **Preprocessor Isolation:** Median imputers and `RobustScaler` pipelines are fit strictly on training splits only.
- **ToN-IoT Separation:** Explicitly excluded from all temporal experiments due to absence of timestamps and contiguous block-sorted label ordering (only 9 transitions in 211,043 rows).

---

## 3. Comprehensive Model Comparison

### 3.1 Flow Detection (Static vs Unseen-Day Chronological vs ToN-IoT Static)

| Benchmark | Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| CIC-IDS2017 Static (70/15/15) | LogisticRegression | 0.8182 | 0.8446 | 0.8074 | 0.8256 | 0.9213 | 0.9240 |
| CIC-IDS2017 Static (70/15/15) | RandomForest | 0.9973 | 0.9973 | 0.9975 | 0.9974 | 0.9998 | 0.9998 |
| CIC-IDS2017 Static (70/15/15) | **HistGradientBoosting** | **0.9985** | 0.9977 | **0.9995** | **0.9986** | **0.9999** | **0.9999** |
| CIC-IDS2017 Static (70/15/15) | XGBoost | 0.9982 | 0.9975 | 0.9990 | 0.9983 | 0.9999 | 0.9999 |
| CIC-IDS2017 Unseen-Day (Fri PM) | LogisticRegression | 0.6317 | 0.9180 | 0.4577 | 0.6109 | 0.5934 | 0.7941 |
| CIC-IDS2017 Unseen-Day (Fri PM) | RandomForest | 0.5471 | 0.9927 | 0.2849 | 0.4428 | 0.6848 | 0.8180 |
| CIC-IDS2017 Unseen-Day (Fri PM) | HistGradientBoosting | 0.5462 | 0.9982 | 0.2819 | 0.4397 | 0.6508 | 0.8045 |
| CIC-IDS2017 Unseen-Day (Fri PM) | XGBoost | 0.5480 | 0.9979 | 0.2850 | 0.4433 | 0.7098 | **0.8435** |
| ToN-IoT Static (Binary) | HistGradientBoosting | — | — | — | **0.9988** | — | **1.0000** |
| ToN-IoT Static (10-class) | XGBoost | **0.9881** | — | — | macro **0.9647** | — | — |

### 3.2 Future Attack Forecasting — Protocol F1 (Cross-Day: Train Mon–Wed → Val Thu → Test Fri)

| Model | Type | Avg PR-AUC | Avg ROC-AUC | Raw Brier | Cal. Brier | Avg F1 (@0.5) | Intensity MAE |
|---|---|---:|---:|---:|---:|---:|---:|
| Persistence `y_t` | Oracle Ref. | *0.7570* | *0.8424* | *0.1553* | — | *0.8237* | *0.0484* |
| LogisticRegression | Tabular Lag | 0.4704 | 0.5113 | 0.3728 | — | 0.2991 | 0.0837 |
| RandomForest | Tabular Lag | 0.5099 | 0.4973 | 0.3665 | — | 0.0187 | 0.0638 |
| HistGradientBoosting | Tabular Lag | 0.4786 | 0.4581 | 0.4046 | — | 0.0796 | 0.0638 |
| XGBoost | Tabular Lag | 0.4770 | 0.4306 | 0.3850 | — | 0.1415 | 0.0622 |
| **GRU World Model** | **PyTorch** | **0.5995** | **0.5904** | **0.2672** | 0.2948 | 0.1711 | 0.1560 |
| LSTM World Model | PyTorch | 0.5268 | 0.5575 | 0.2892 | 0.3071 | 0.0056 | 0.1089 |
| Transformer Encoder | PyTorch | 0.5341 | 0.5799 | **0.2583** | 0.3015 | 0.0359 | 0.1458 |

### 3.3 Multi-Step Horizon Stability (`GRU` — Cross-Day Test Friday)

| Horizon | PR-AUC | ROC-AUC | Precision | Recall | F1 (@0.5) | Cal. Brier |
|---|---:|---:|---:|---:|---:|---:|
| `t+1` | 0.6054 | 0.5986 | 1.0000 | 0.1185 | 0.2119 | 0.2920 |
| `t+2` | 0.5997 | 0.5899 | 1.0000 | 0.0284 | 0.0553 | 0.2990 |
| `t+3` | 0.5974 | 0.5831 | 0.9500 | 0.0900 | 0.1645 | 0.3021 |
| `t+4` | 0.6005 | 0.5889 | 0.7049 | 0.2038 | 0.3162 | 0.2942 |
| `t+5` | 0.5945 | 0.5913 | 1.0000 | 0.0569 | 0.1076 | 0.2865 |

### 3.4 Protocol F2 — Within-Block Purged Chronological (60/20/20 + 5-min Gap)

- `RandomForest` lagged baseline achieved **Binary PR-AUC = 0.6704** (Stage Macro-F1 `0.2907`, Weighted-F1 `0.9102`).
- `GRU` achieved **Binary PR-AUC = 0.4335**, **Raw Brier = 0.0580**, **Stage Macro-F1 = 0.2810**, **Stage Acc = 0.9382**.
- `Transformer` (validation-selected) achieved **Binary F1 = 0.2596**, **Binary PR-AUC = 0.3531**, **Raw Brier = 0.0564**.
- Note: The final 20% of each weekday block contains only `6.1%` attack windows (vs `25.4%` train / `25.3%` val), creating severe class-prior shift and low F1 at a fixed `0.5` probability threshold.

---

## 4. Explainability & MITRE ATT&CK Findings

- **Flow Detection (SHAP TreeExplainer, `HistGradientBoosting`):** Top drivers are `Destination Port` (`18.69%`), `Protocol` (`12.35%`), `Bwd Packet Length Min` (`10.46%`), `Bwd Packet Length Std` (`6.98%`), and `Init_Win_bytes_backward` (`6.07%`).
- **Next-Minute Forecasting (SHAP TreeExplainer, `XGBoost` `t+1`):** Top behavioral drivers beyond clock phase (`sin_time`) are 15-minute rolling statistics: `pkt_len_mean_rmean15` (`7.78%`), `ack_rate_rmean15` (`7.19%`), `rst_rate_rmean15` (`3.24%`), `fin_rate_rmean15` (`2.89%`), `flow_count_rmean15` (`2.84%`), and `unique_dst_ports_rmean5` (`2.04%`).
- **MITRE ATT&CK Integration:** Offline JSON KB (`21` mappings across Enterprise v15 subset) enforces a strict evidence threshold (`prob ≥ 0.20` and non-Benign stage) and cites exact observed indicators plus data limitations.

---

## 5. Honest Limitations & Future Work

1. **Dataset Size & Scripted Scenarios:** CIC-IDS2017 covers only 5 days (`2,454` minute-level windows), with each day hosting distinct non-repeating attack families. Real SOC deployments require months of continuous, multi-campaign telemetry.
2. **Time-of-Day Shortcut Risk:** High SHAP attribution on `sin_time` in the lag forecaster shows that scripted lab attack schedules create clock-phase correlation; future work should evaluate pure clock-ablated forecasting models.
3. **Ultra-Rare Classes:** `Heartbleed` (`n=11`), `Web Attack - Sql Injection` (`n=21`), and `Infiltration` (`n=36`) cannot support statistically reliable forecasting.
4. **Threshold & Prior-Shift Calibration:** Adaptive threshold selection (e.g., optimizing F2/Youden on rolling drift windows) and Bayesian prior-odds recalibration should replace fixed `0.5` cutoffs in production.
5. **No PCAP Data in Initial Workspace:** While `backend/preprocessing/pcap_extractor.py` is implemented with Scapy, live PCAP ingestion was not benchmarked against real captures.
