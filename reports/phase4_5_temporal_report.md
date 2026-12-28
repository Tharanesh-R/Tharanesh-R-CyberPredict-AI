# CyberPredict AI — Phase 4 & 5 Temporal World Model Report

- **Lookback window (L):** 15 minutes
- **Forecast horizon (K):** 5 minutes
- **Selected primary architecture (Cross-Day):** `gru`
- **Selected primary architecture (Within-Block Stage):** `transformer`

## 1. Protocol F1 — Cross-Day Forecasting (Train Mon–Wed, Val Thu, Test Fri)

| Architecture | Params | Best Ep | Avg F1 | Avg PR-AUC | Avg ROC-AUC | Brier (Raw→Cal) | ECE (Raw→Cal) | Intensity MAE | T |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GRU | 78,315 | 1 | 0.1711 | 0.5995 | 0.5904 | 0.2672→0.2948 | 0.1761→0.2453 | 0.1560 | 0.68 |
| LSTM | 94,955 | 1 | 0.0056 | 0.5268 | 0.5575 | 0.2892→0.3071 | 0.2177→0.2577 | 0.1089 | 0.83 |
| TRANSFORMER | 95,339 | 1 | 0.0359 | 0.5341 | 0.5799 | 0.2583→0.3015 | 0.1282→0.2433 | 0.1458 | 0.54 |

## 2. Protocol F2 — Within-Block Purged Chronological (60/20/20 + 5-min Gap)

| Architecture | Binary Avg F1 | Binary PR-AUC | Brier (Cal) | Stage Macro-F1 | Stage Weighted-F1 | Stage Acc | Intensity MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| GRU | 0.0000 | 0.4335 | 0.0916 | 0.2810 | 0.9100 | 0.9382 | 0.0375 |
| LSTM | 0.2374 | 0.1550 | 0.1296 | 0.2745 | 0.9100 | 0.9378 | 0.0683 |
| TRANSFORMER | 0.2596 | 0.3531 | 0.0913 | 0.2218 | 0.9061 | 0.9197 | 0.0595 |

## 3. Multi-Step Horizon Breakdown (`GRU` — Cross-Day Test Friday)

| Horizon | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC | Brier | Intensity MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| t+1 | 0.6117 | 1.0000 | 0.1185 | 0.2119 | 0.6054 | 0.5986 | 0.2920 | 0.1613 |
| t+2 | 0.5720 | 1.0000 | 0.0284 | 0.0553 | 0.5997 | 0.5899 | 0.2990 | 0.1667 |
| t+3 | 0.5971 | 0.9500 | 0.0900 | 0.1645 | 0.5974 | 0.5831 | 0.3021 | 0.1619 |
| t+4 | 0.6117 | 0.7049 | 0.2038 | 0.3162 | 0.6005 | 0.5889 | 0.2942 | 0.1117 |
| t+5 | 0.5846 | 1.0000 | 0.0569 | 0.1076 | 0.5945 | 0.5913 | 0.2865 | 0.1786 |
