#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "$(id -u)" -eq 0 ]; then
  echo "ERROR: Do not run CyberPredict AI with sudo." >&2
  echo "  - Running under sudo changes HOME to /root and hides user-installed PyTorch (~/.local/lib/python*/site-packages)." >&2
  echo "  - Root is NOT required for live capture: add your user to the 'wireshark' group so dumpcap capabilities handle TShark." >&2
  echo "Run as your normal user instead:" >&2
  echo "  ./scripts/start_offline.sh" >&2
  exit 1
fi

HOST="${CYBERPREDICT_HOST:-127.0.0.1}"
PORT="${CYBERPREDICT_PORT:-8000}"

.venv/bin/python -c "import torch; from backend.main import app" >/dev/null
echo "Starting CyberPredict AI (Offline Single-Port Server) on http://${HOST}:${PORT}"
exec .venv/bin/python -m uvicorn backend.main:app --host "${HOST}" --port "${PORT}"
