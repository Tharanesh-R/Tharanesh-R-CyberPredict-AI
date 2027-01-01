# Live Network Monitoring & Intrusion Detection (`tharanesh` Branch)

**Owner:** Tharanesh (`backend/live/*`, `backend/api/live_routes.py`)  
**Schema Compatibility:** ML Contract `v2.0.0` (`docs/ML_INTERFACE_CONTRACTS.md`) & Frontend `frontend/src/types/api.ts`

---

## Architecture

```text
Authorized Interface (wlan0 / eth0 / lo)
   │  tshark -i <validated_iface> -B 2 -l -n -Q -T fields (metadata headers only; no payloads)
   │  ├─ stdout -> _parse_tshark_line() -> malformed line counter
   │  └─ stderr -> bounded daemon drain thread (prevents 64 KB pipe deadlock)
   ▼
FlowTracker (OrderedDict O(1) LRU eviction + O(1) flow_id secondary index, capped 3,500 flows)
   ├──► SuspiciousActivityRuleEngine (`RULE_BASED`, separate from AI models)
   │      • TCP_PORT_SCAN, REPEATED_TCP_ATTEMPTS, HIGH_CONNECTION_FREQUENCY
   │      • FAILED_CONNECTION_BURST (true SYN -> RST without SYN+ACK only)
   │      • SUSPICIOUS_SYN_PATTERN, ABNORMAL_TRAFFIC_VOLUME, ICMP_BURST
   │      • Deduplication, ACTIVE -> RESOLVED -> HISTORICAL lifecycle, idle state pruning
   │      • Every alert includes: source_ip, destination_ip, protocol, timestamp,
   │        threat_category / detection_category, severity, detection_reason, evidence
   └──► LiveFlowDetector (reuses Madhu's backend/models/registry.py contract)
          • validate_feature_vector_schema() (exact 78 CIC-IDS2017 cols)
          • summarize_prediction_confidence() (entropy, margin, confidence_band)
          • compute_file_sha256() / compute_schema_hash()
          • Tags every prediction with evaluation_context = "live_uncalibrated_lab_estimate"
          • Unclassifiable flows (<2 pkts / non-TCP/UDP) stay UNSUPPORTED (never Normal)
   ▼
FastAPI (`backend/api/live_routes.py`) + WebSocket (`WS /api/live/ws`, 1 Hz)
```

---

## Key Improvements on `tharanesh`

1. **TShark Capture Stability & Security**
   - `validate_interface_name()` enforces `^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,63}$` to block option injection (e.g. `-i -X`).
   - Added `-B 2` (2 MiB kernel capture buffer) for low-RAM hosts.
   - Dedicated bounded `stderr` drain thread prevents pipe deadlocks during multi-hour captures and classifies `Permission denied`, `No such device`, and `Network is down` errors cleanly.
   - `start()` fails fast with actionable error messages if an interface is `DOWN` or capture permissions are missing.
   - `capture_health` in `/api/live/status` and `/api/live/health` tracks `malformed_lines_skipped`, `evicted_flows`, `inference_errors`, `capture_exit_code`, `model_loaded`, and `stderr_tail`.

2. **Capture Permission Diagnostics (`backend/live/interfaces.py`)**
   - `check_capture_backend()` inspects `tshark`, `dumpcap`, `wireshark` group membership, and `getcap` (`cap_net_admin`, `cap_net_raw`).
   - Never runs Python as `sudo`; surfaces exact remediation steps if non-root capture is unavailable.

3. **Performance & Memory Optimizations (`backend/live/flow_tracker.py`, `rules.py`, `monitor.py`)**
   - Replaced O(N) `min()` eviction in `FlowTracker` with **O(1)** `collections.OrderedDict` LRU eviction.
   - Added **O(1)** `_by_flow_id` lookup so `_apply_rule_flags_locked()` no longer rebuilds a full flow dictionary on every alert batch.
   - Added periodic idle handshake-state pruning in `SuspiciousActivityRuleEngine.prune()`.

4. **Enhanced Rule-Based IDS (`backend/live/rules.py`)**
   - Every alert explicitly includes `protocol` (`TCP`, `ICMP`, `ICMPv6`, or `ANY`) and `threat_category` (additive alongside `detection_category`).
   - Added conservative `ICMP_BURST` / `ICMP_HOST_SWEEP` rule (`icmp_burst_threshold=40` default, configurable via `PUT /api/live/rules`).
   - `_refresh_pair_alerts()` keeps `TCP_PORT_SCAN`, `HIGH_CONNECTION_FREQUENCY`, and `FAILED_CONNECTION_BURST` outcome counters current as trailing `SYN+ACK`/`RST` packets arrive.

5. **Shared ML Contract Reuse (`backend/live/detector.py`)**
   - Reuses Madhu's `backend/models/registry.py` utilities directly (zero ML code duplication, zero modification to trained models).
   - Thread-safe inference via `RLock`, plus additive `schema_version`, `evaluation_context`, `decision_threshold`, `confidence_summary`, `binary_model_sha256`, and `feature_schema_hash`.

6. **Validated FastAPI Live API (`backend/api/live_routes.py`)**
   - New: `GET /api/live/health`.
   - Enhanced: `GET /api/live/alerts` supports optional `active_only`, `severity`, `category`, `limit` (`1..200`) filters.
   - Validated: `GET /api/live/logs?limit=` (`1..250`), safe interface name regex on `POST /api/live/start` and `PUT /api/live/config`, and defaulted `icmp_burst_threshold` on `RuleConfigInput` (backward compatible with existing 16-field frontend payloads).

---

## Kali Linux Permissions & Run Commands

Ensure non-root capture is enabled (do **not** launch Uvicorn with `sudo`):

```bash
sudo apt install -y tshark
sudo usermod -aG wireshark "$USER"
sudo dpkg-reconfigure wireshark-common   # select "Yes"
id | grep wireshark && getcap /usr/bin/dumpcap
```

Start the backend & dashboard:

```bash
cd "/home/chozhan/Desktop/New Folder/CyberPredict-AI"
.venv/bin/python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Run the live monitoring & IDS tests:

```bash
.venv/bin/python -m pytest -v tests/test_tharanesh_ids_upgrade.py tests/test_live_monitor.py tests/test_master_upgrade.py tests/test_lab_update.py
```

Key endpoints:
- `GET /api/live/health` — capture tool, permissions, buffer & inference health
- `GET /api/live/interfaces` — active interfaces + IPs + `capture_backend`
- `GET /api/live/status` — full live snapshot (`observed`, `rule_detection`, `ai_classification`, `capture_health`)
- `GET /api/live/alerts?active_only=true&severity=HIGH&limit=50` — filtered `RULE_BASED` alerts
- `GET/PUT /api/live/rules` — inspect/update validated rule thresholds
- `GET/PUT /api/live/config` — inspect/update safe RFC1918/loopback-only lab config
- `POST /api/live/start`, `POST /api/live/stop`, `POST /api/live/reset`
- `WS /api/live/ws` — 1 Hz real-time stream
