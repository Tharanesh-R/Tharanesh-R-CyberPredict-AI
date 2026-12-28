# CyberPredict AI — Phase 6 Explainability Report

- **Detection Model:** `HistGradientBoosting` (SHAP TreeExplainer, n=300 real flows)
- **Forecasting Model:** SHAP TreeExplainer (XGBoost t+1 lag forecaster)

## Top 10 Global Flow Detection Features (Mean |SHAP|)

| Rank | Feature | Mean |SHAP| | Relative Share |
|---:|---|---:|---:|
| 1 | `Destination Port` | 2.30092 | 18.69% |
| 2 | `Protocol` | 1.52098 | 12.35% |
| 3 | `Bwd Packet Length Min` | 1.28776 | 10.46% |
| 4 | `Bwd Packet Length Std` | 0.85964 | 6.98% |
| 5 | `Init_Win_bytes_backward` | 0.74710 | 6.07% |
| 6 | `Init_Win_bytes_forward` | 0.56882 | 4.62% |
| 7 | `Bwd Packet Length Mean` | 0.46675 | 3.79% |
| 8 | `min_seg_size_forward` | 0.32821 | 2.67% |
| 9 | `Min Packet Length` | 0.31796 | 2.58% |
| 10 | `Packet Length Mean` | 0.30113 | 2.45% |

## Top 10 Global Next-Minute (t+1) Forecasting Features (Mean |SHAP|)

| Rank | Lag Feature | Mean |SHAP| | Relative Share |
|---:|---|---:|---:|
| 1 | `sin_time` | 2.47157 | 33.50% |
| 2 | `pkt_len_mean_rmean15` | 0.57425 | 7.78% |
| 3 | `ack_rate_rmean15` | 0.53064 | 7.19% |
| 4 | `rst_rate_rmean15` | 0.23915 | 3.24% |
| 5 | `fin_rate_rmean15` | 0.21349 | 2.89% |
| 6 | `flow_count_rmean15` | 0.20950 | 2.84% |
| 7 | `flow_bytes_s_mean_rmean15` | 0.18333 | 2.48% |
| 8 | `cos_time` | 0.17183 | 2.33% |
| 9 | `psh_rate_rmean15` | 0.16299 | 2.21% |
| 10 | `unique_dst_ports_rmean5` | 0.15019 | 2.04% |
