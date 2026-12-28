# CyberPredict AI — Phase 2 Dataset Inventory & Preprocessing Report

- **Processing runtime:** 148.4 s
- **Peak RSS memory:** 540.7 MiB (system total: 3.5 GiB)
- **Original datasets modified:** No (read-only streaming from original paths)

## 1. Primary Temporal Dataset — CIC-IDS2017 (`GeneratedLabelledFlows.zip`)

| Metric | Value |
|---|---:|
| Total raw rows scanned | 3,119,345 |
| Empty trailing rows dropped | 288,602 |
| Invalid timestamp rows dropped | 0 |
| Valid flow rows processed | 2,830,743 |
| Duplicate flow rows identified | 7,383 |
| Benign flows | 2,273,097 |
| Attack flows | 557,646 (19.70%) |
| 1-minute temporal windows created | 2,454 |
| Contiguous time blocks | 5 |
| Attack windows (>=1 attack flow) | 520 |
| Benign-only windows | 1,934 |
| Windows with full next-K (K=5) targets | 2,429 |
| Flow detection sample rows | 182,295 |

### Session Breakdown

| ID | Session CSV | Valid Rows | Attack Rows | Time Span (12h fixed) | Empty Dropped | Dups |
|---:|---|---:|---:|---|---:|---:|
| 0 | `Monday-WorkingHours.pcap_ISCX.csv` | 529,918 | 0 | 2017-07-03T08:55:58 → 2017-07-03T17:01:34 | 0 | 2,224 |
| 1 | `Tuesday-WorkingHours.pcap_ISCX.csv` | 445,909 | 13,835 | 2017-07-04T08:53:00 → 2017-07-04T17:00:00 | 0 | 1,091 |
| 2 | `Wednesday-workingHours.pcap_ISCX.csv` | 692,703 | 252,672 | 2017-07-05T08:42:00 → 2017-07-05T17:10:00 | 0 | 1,734 |
| 3 | `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` | 170,366 | 2,180 | 2017-07-06T08:59:00 → 2017-07-06T12:59:00 | 288,602 | 288 |
| 4 | `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv` | 288,602 | 36 | 2017-07-06T13:00:00 → 2017-07-06T17:04:00 | 0 | 1,227 |
| 5 | `Friday-WorkingHours-Morning.pcap_ISCX.csv` | 191,033 | 1,966 | 2017-07-07T08:59:00 → 2017-07-07T12:59:00 | 0 | 393 |
| 6 | `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` | 286,467 | 158,930 | 2017-07-07T13:00:00 → 2017-07-07T15:29:00 | 0 | 346 |
| 7 | `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | 225,745 | 128,027 | 2017-07-07T15:30:00 → 2017-07-07T17:02:00 | 0 | 80 |

### Global Attack Label Distribution (CIC-IDS2017)

| Label | Count |
|---|---:|
| `BENIGN` | 2,273,097 |
| `DoS Hulk` | 231,073 |
| `PortScan` | 158,930 |
| `DDoS` | 128,027 |
| `DoS GoldenEye` | 10,293 |
| `FTP - Patator` | 7,938 |
| `SSH - Patator` | 5,897 |
| `DoS slowloris` | 5,796 |
| `DoS Slowhttptest` | 5,499 |
| `Bot` | 1,966 |
| `Web Attack - Brute Force` | 1,507 |
| `Web Attack - XSS` | 652 |
| `Infiltration` | 36 |
| `Web Attack - Sql Injection` | 21 |
| `Heartbleed` | 11 |

### Temporal Window Active Stage Distribution

| Active Attack Stage | Windows |
|---|---:|
| `Benign` | 1,934 |
| `Bot_Infiltration` | 191 |
| `BruteForce` | 127 |
| `DoS_DDoS` | 96 |
| `WebAttack` | 79 |
| `Reconnaissance` | 27 |

### Data Quality Anomalies Handled
- **NaN counts (numeric):** `{'Flow Bytes/s': 2867, 'Flow Packets/s': 2867}`
- **Inf counts (replaced with NaN):** `{'Flow Packets/s': 2867, 'Flow Bytes/s': 1509}`
- **Duplicate column removed:** `Fwd Header Length` (2nd occurrence dropped).
- **Encoding normalized:** Windows-1252 `\x96` en-dash replaced with ASCII ` - `.

### Temporal Caveats & Limitations
- Tue-Fri timestamps are minute-level only without seconds; 12h AM/PM marker was missing and deterministically restored (hours 1-5 -> 13-17).
- Each day hosts distinct scripted attack scenarios (e.g., PortScan & DDoS occur only on Friday). Cross-day splits evaluate binary attack risk/intensity forecasting; multi-class stage forecasting requires within-session chronological splits.
- Heartbleed (n=11), SQL Injection (n=21), and Infiltration (n=36) have insufficient counts for statistically reliable forecasting.

## 2. Secondary Static Dataset — ToN-IoT Network (`train_test_network.csv`)

> **WARNING — NOT FOR TEMPORAL FORECASTING:** No timestamp column exists. Only 9 label transitions occur across 211,043 rows (strictly block-sorted by attack category). Permitted ONLY for static detection, explainability, MITRE mapping, and cross-dataset evaluation.

| Metric | Value |
|---|---:|
| Raw rows | 211,043 |
| Exact duplicates removed | 20,569 |
| Clean deduplicated rows | 190,474 |
| Numeric ML features | 23 |
| Categorical ML features | 15 |

### Attack Category Distribution (Deduplicated ToN-IoT)

| Type | Count |
|---|---:|
| `normal` | 42,040 |
| `scanning` | 20,000 |
| `ddos` | 19,993 |
| `injection` | 19,964 |
| `password` | 19,861 |
| `dos` | 18,992 |
| `backdoor` | 18,711 |
| `xss` | 15,137 |
| `ransomware` | 14,735 |
| `mitm` | 1,041 |

## 3. Rare Class Limitations

- **`Heartbleed`:** Only 11 flows in CIC-IDS2017; insufficient for reliable forecasting.
- **`Web Attack - Sql Injection`:** Only 21 flows in CIC-IDS2017; insufficient for reliable forecasting.
- **`Infiltration`:** Only 36 flows in CIC-IDS2017; insufficient for reliable forecasting.
- **`mitm`:** Only 1,043 flows in ToN-IoT; static detection only (no timestamps).
