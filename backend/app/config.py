"""Central configuration for CyberPredict AI (SIH26153).

All paths are derived relative to the project root so the application
works cleanly offline without hard-coded user directories.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent

# Original dataset locations (read-only references — NEVER modified or deleted)
DATASETS_DIR = PROJECT_ROOT / "datasets"
ORIGINAL_DATASETS_DIR = DATASETS_DIR / "original"
PROCESSED_DATASETS_DIR = DATASETS_DIR / "processed"
PROCESSED_CICIDS_DIR = PROCESSED_DATASETS_DIR / "cicids2017"
PROCESSED_TON_IOT_DIR = PROCESSED_DATASETS_DIR / "ton_iot"

CICIDS2017_ZIP = Path(
    os.getenv("CICIDS2017_ZIP", str(WORKSPACE_ROOT / "GeneratedLabelledFlows.zip"))
)
TON_IOT_CSV = Path(
    os.getenv("TON_IOT_CSV", str(WORKSPACE_ROOT / "train_test_network.csv"))
)

TRAINED_MODELS_DIR = PROJECT_ROOT / "trained_models"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Resource-conscious defaults (3.5 GiB RAM, CPU-only)
CHUNK_SIZE = int(os.getenv("CYBERPREDICT_CHUNK_SIZE", "50000"))
MAX_DETECTION_SAMPLE_PER_SESSION = int(
    os.getenv("CYBERPREDICT_MAX_SAMPLE_PER_SESSION", "25000")
)
MAX_BENIGN_PER_SESSION = int(
    os.getenv("CYBERPREDICT_MAX_BENIGN_PER_SESSION", "12000")
)
WINDOW_FREQ = os.getenv("CYBERPREDICT_WINDOW_FREQ", "1min")
HISTORY_LENGTH = int(os.getenv("CYBERPREDICT_HISTORY_LEN", "15"))
FORECAST_HORIZON = int(os.getenv("CYBERPREDICT_FORECAST_HORIZON", "5"))
RANDOM_SEED = int(os.getenv("CYBERPREDICT_SEED", "42"))

# Safe authorized lab monitoring defaults (private RFC1918 / loopback only)
DEFAULT_MONITOR_INTERFACE = os.getenv("CYBERPREDICT_DEFAULT_INTERFACE", "wlan0").strip() or "wlan0"
_RAW_LAB_IPS = os.getenv(
    "CYBERPREDICT_AUTHORIZED_LAB_IPS",
    "127.0.0.1,10.1.140.21,10.153.251.176,192.168.42.1",
)
DEFAULT_AUTHORIZED_LAB_IPS = [
    ip.strip() for ip in _RAW_LAB_IPS.split(",") if ip.strip()
]

# Attack stage taxonomy for multi-step progression forecasting
STAGE_ORDER = [
    "Benign",
    "Reconnaissance",
    "BruteForce",
    "DoS_DDoS",
    "WebAttack",
    "Bot_Infiltration",
]

CICIDS_LABEL_TO_STAGE = {
    "BENIGN": "Benign",
    "PortScan": "Reconnaissance",
    "FTP - Patator": "BruteForce",
    "SSH - Patator": "BruteForce",
    "FTP-Patator": "BruteForce",
    "SSH-Patator": "BruteForce",
    "DoS Hulk": "DoS_DDoS",
    "DoS GoldenEye": "DoS_DDoS",
    "DoS slowloris": "DoS_DDoS",
    "DoS Slowhttptest": "DoS_DDoS",
    "DDoS": "DoS_DDoS",
    "Heartbleed": "WebAttack",  # Vulnerability exploit (n=11; flagged rare)
    "Web Attack - Brute Force": "WebAttack",
    "Web Attack - XSS": "WebAttack",
    "Web Attack - Sql Injection": "WebAttack",
    "Bot": "Bot_Infiltration",
    "Infiltration": "Bot_Infiltration",
}

RARE_CLASSES_NOTE = {
    "Heartbleed": "Only 11 flows in CIC-IDS2017; insufficient for reliable forecasting.",
    "Web Attack - Sql Injection": "Only 21 flows in CIC-IDS2017; insufficient for reliable forecasting.",
    "Infiltration": "Only 36 flows in CIC-IDS2017; insufficient for reliable forecasting.",
    "mitm": "Only 1,043 flows in ToN-IoT; static detection only (no timestamps).",
}

# Chronological CIC-IDS2017 session order (July 3–7, 2017)
CICIDS_SESSION_ORDER = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]


def ensure_directories() -> None:
    """Create required output directories if missing."""
    for d in (
        PROCESSED_CICIDS_DIR,
        PROCESSED_TON_IOT_DIR,
        TRAINED_MODELS_DIR,
        EXPERIMENTS_DIR,
        REPORTS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
