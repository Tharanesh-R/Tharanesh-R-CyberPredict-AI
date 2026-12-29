"""Run Phase 2 preprocessing for CIC-IDS2017 (temporal) and ToN-IoT (static).

Generates clean processed datasets plus markdown and JSON dataset inventory reports.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

try:
    import resource  # Linux/macOS only
except ImportError:  # pragma: no cover - Windows fallback
    resource = None  # type: ignore[assignment]

from backend.app.config import REPORTS_DIR, ensure_directories
from backend.preprocessing.cicids_pipeline import run_cicids_preprocessing
from backend.preprocessing.ton_iot_pipeline import run_ton_iot_preprocessing

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _peak_rss_mb() -> float:
    """Return peak resident set size in MiB (cross-platform with Linux getrusage)."""
    if resource is not None:
        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(rss_kb / 1024.0, 2)
    try:
        import tracemalloc

        _, peak = tracemalloc.get_traced_memory()
        return round(peak / (1024.0 * 1024.0), 2)
    except Exception:
        return 0.0


def _write_markdown_report(cicids_meta: dict, ton_meta: dict, runtime_s: float, peak_mb: float) -> Path:
    lines = [
        "# CyberPredict AI — Phase 2 Dataset Inventory & Preprocessing Report",
        "",
        f"- **Processing runtime:** {runtime_s:.1f} s",
        f"- **Peak RSS memory:** {peak_mb:.1f} MiB (system total: 3.5 GiB)",
        "- **Original datasets modified:** No (read-only streaming from original paths)",
        "",
        "## 1. Primary Temporal Dataset — CIC-IDS2017 (`GeneratedLabelledFlows.zip`)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Total raw rows scanned | {cicids_meta['total_raw_rows']:,} |",
        f"| Empty trailing rows dropped | {cicids_meta['total_empty_rows_dropped']:,} |",
        f"| Invalid timestamp rows dropped | {cicids_meta['total_invalid_timestamp_rows']:,} |",
        f"| Valid flow rows processed | {cicids_meta['total_valid_rows']:,} |",
        f"| Duplicate flow rows identified | {cicids_meta['total_duplicate_flow_rows']:,} |",
        f"| Benign flows | {cicids_meta['total_benign_flows']:,} |",
        f"| Attack flows | {cicids_meta['total_attack_flows']:,} ({cicids_meta['attack_rate'] * 100:.2f}%) |",
        f"| 1-minute temporal windows created | {cicids_meta['window_count']:,} |",
        f"| Contiguous time blocks | {cicids_meta['window_time_blocks']} |",
        f"| Attack windows (>=1 attack flow) | {cicids_meta['window_attack_count']:,} |",
        f"| Benign-only windows | {cicids_meta['window_benign_count']:,} |",
        f"| Windows with full next-K (K={cicids_meta['forecast_horizon_steps']}) targets | {cicids_meta['window_full_horizon_count']:,} |",
        f"| Flow detection sample rows | {cicids_meta['flow_sample_rows']:,} |",
        "",
        "### Session Breakdown",
        "",
        "| ID | Session CSV | Valid Rows | Attack Rows | Time Span (12h fixed) | Empty Dropped | Dups |",
        "|---:|---|---:|---:|---|---:|---:|",
    ]
    for s in cicids_meta["sessions"]:
        span = f"{s['min_timestamp']} → {s['max_timestamp']}"
        lines.append(
            f"| {s['session_id']} | `{s['file']}` | {s['valid_rows']:,} | {s['attack_rows']:,} | {span} | {s['empty_rows_dropped']:,} | {s['duplicate_flow_rows']:,} |"
        )

    lines += [
        "",
        "### Global Attack Label Distribution (CIC-IDS2017)",
        "",
        "| Label | Count |",
        "|---|---:|",
    ]
    for lbl, cnt in cicids_meta["global_labels"].items():
        lines.append(f"| `{lbl}` | {cnt:,} |")

    lines += [
        "",
        "### Temporal Window Active Stage Distribution",
        "",
        "| Active Attack Stage | Windows |",
        "|---|---:|",
    ]
    for st, cnt in cicids_meta["window_active_stage_counts"].items():
        lines.append(f"| `{st}` | {cnt:,} |")

    lines += [
        "",
        "### Data Quality Anomalies Handled",
        f"- **NaN counts (numeric):** `{cicids_meta['global_nan_counts']}`",
        f"- **Inf counts (replaced with NaN):** `{cicids_meta['global_inf_counts']}`",
        "- **Duplicate column removed:** `Fwd Header Length` (2nd occurrence dropped).",
        "- **Encoding normalized:** Windows-1252 `\\x96` en-dash replaced with ASCII ` - `.",
        "",
        "### Temporal Caveats & Limitations",
    ]
    for caveat in cicids_meta["temporal_caveats"]:
        lines.append(f"- {caveat}")

    lines += [
        "",
        "## 2. Secondary Static Dataset — ToN-IoT Network (`train_test_network.csv`)",
        "",
        "> **WARNING — NOT FOR TEMPORAL FORECASTING:** " + ton_meta["ordering_warning"],
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Raw rows | {ton_meta['raw_rows']:,} |",
        f"| Exact duplicates removed | {ton_meta['duplicates_removed']:,} |",
        f"| Clean deduplicated rows | {ton_meta['clean_rows']:,} |",
        f"| Numeric ML features | {len(ton_meta['numeric_feature_columns'])} |",
        f"| Categorical ML features | {len(ton_meta['categorical_feature_columns'])} |",
        "",
        "### Attack Category Distribution (Deduplicated ToN-IoT)",
        "",
        "| Type | Count |",
        "|---|---:|",
    ]
    for t, c in ton_meta["attack_type_counts"].items():
        lines.append(f"| `{t}` | {c:,} |")

    lines += [
        "",
        "## 3. Rare Class Limitations",
        "",
    ]
    for k, v in cicids_meta["rare_class_limitations"].items():
        lines.append(f"- **`{k}`:** {v}")

    report_path = REPORTS_DIR / "phase2_dataset_inventory.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def main() -> None:
    ensure_directories()
    t0 = time.perf_counter()

    cicids_meta = run_cicids_preprocessing()
    ton_meta = run_ton_iot_preprocessing()

    runtime_s = time.perf_counter() - t0
    peak_mb = _peak_rss_mb()

    summary = {
        "phase": 2,
        "runtime_seconds": round(runtime_s, 2),
        "peak_rss_mb": peak_mb,
        "cicids2017": cicids_meta,
        "ton_iot": ton_meta,
    }
    summary_path = REPORTS_DIR / "phase2_preprocessing_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    md_path = _write_markdown_report(cicids_meta, ton_meta, runtime_s, peak_mb)
    logger.info("Phase 2 complete in %.1fs | peak RSS: %.1f MiB", runtime_s, peak_mb)
    logger.info("Report written to %s", md_path)


if __name__ == "__main__":
    main()
