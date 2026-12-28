# CyberPredict AI — Phase 3 Baseline Models Report

All metrics below are computed directly on held-out test splits. Detection metrics and temporal forecasting metrics are strictly separated.

## 1. Flow-Level Detection Baselines — CIC-IDS2017 (Static 70/15/15)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| LogisticRegression | 0.8182 | 0.8446 | 0.8074 | 0.8256 | 0.9213 | 0.9240 | 0.1158 |
| RandomForest | 0.9973 | 0.9973 | 0.9975 | 0.9974 | 0.9998 | 0.9998 | 0.0034 |
| HistGradientBoosting | 0.9985 | 0.9977 | 0.9995 | 0.9986 | 0.9999 | 0.9999 | 0.0014 |
| XGBoost | 0.9982 | 0.9975 | 0.9990 | 0.9983 | 0.9999 | 0.9999 | 0.0017 |

## 2. Unseen-Day Chronological Detection — CIC-IDS2017 (Train Mon–Thu, Test Fri PM PortScan+DDoS)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| LogisticRegression | 0.6317 | 0.9180 | 0.4577 | 0.6109 | 0.5934 | 0.7941 |
| RandomForest | 0.5471 | 0.9927 | 0.2849 | 0.4428 | 0.6848 | 0.8180 |
| HistGradientBoosting | 0.5462 | 0.9982 | 0.2819 | 0.4397 | 0.6508 | 0.8045 |
| XGBoost | 0.5480 | 0.9979 | 0.2850 | 0.4433 | 0.7098 | 0.8435 |

## 3. Static Detection Only — ToN-IoT Network (NO Temporal Forecasting)

| Model | Binary F1 | Binary PR-AUC | Multi-class Macro-F1 (10 classes) | Multi-class Acc |
|---|---:|---:|---:|---:|
| LogisticRegression | 0.9580 | 0.9953 | 0.6482 | 0.6984 |
| RandomForest | 0.9979 | 1.0000 | 0.9515 | 0.9837 |
| HistGradientBoosting | 0.9988 | 1.0000 | 0.9614 | 0.9875 |
| XGBoost | 0.9981 | 1.0000 | 0.9647 | 0.9881 |

## 4. Cross-Dataset Domain Shift (Zero-Shot Transfer)

| Direction | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| CIC-IDS2017 → ToN-IoT | 0.4528 | 0.9988 | 0.2972 | 0.4581 | 0.8642 | 0.9571 |
| ToN-IoT → CIC-IDS2017 | 0.6315 | 0.5947 | 0.9675 | 0.7366 | 0.7340 | 0.7533 |

## 5. Forecasting Baselines — Protocol F1: Cross-Day (Train Mon–Wed, Val Thu, Test Fri)

Traffic-only lagged features (no oracle labels) predicting `t+1 … t+5` minutes ahead:

| Model | Avg F1 | Avg PR-AUC | Avg ROC-AUC | Avg Brier | Avg Intensity MAE |
|---|---:|---:|---:|---:|---:|
| Persistence_y_t | 0.8237 | 0.7570 | 0.8424 | 0.1553 | 0.0484 |
| LogisticRegression | 0.2991 | 0.4704 | 0.5113 | 0.3728 | 0.0837 |
| RandomForest | 0.0187 | 0.5099 | 0.4973 | 0.3665 | 0.0638 |
| HistGradientBoosting | 0.0796 | 0.4786 | 0.4581 | 0.4046 | 0.0638 |
| XGBoost | 0.1415 | 0.4770 | 0.4306 | 0.3850 | 0.0622 |

## 6. Forecasting Baselines — Protocol F2: Within-Block Purged Chronological (60/20/20)

| Model | Binary Avg F1 | Binary Avg PR-AUC | Binary Avg Brier | Stage Avg Macro-F1 | Stage Avg Weighted-F1 |
|---|---:|---:|---:|---:|---:|
| Persistence_y_t | 0.6979 | 0.5063 | 0.0384 | 0.5749 | 0.9641 |
| LogisticRegression | 0.2756 | 0.1712 | 0.1092 | N/A | N/A |
| RandomForest | 0.0375 | 0.6704 | 0.0618 | 0.2907 | 0.9102 |
| HistGradientBoosting | 0.0000 | 0.3918 | 0.0547 | 0.2907 | 0.9102 |
| XGBoost | 0.0000 | 0.5659 | 0.0488 | N/A | N/A |
