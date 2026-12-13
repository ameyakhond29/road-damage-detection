#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
VENV="${RDD_DEMO_VENV:-/tmp/rdd_demo_venv}"
if [[ ! -x "$VENV/bin/streamlit" ]]; then
  echo "Missing demo venv at $VENV"
  echo "Create: python3 -m venv /tmp/rdd_demo_venv && /tmp/rdd_demo_venv/bin/pip install streamlit ultralytics pandas pillow pyyaml"
  exit 1
fi
cd "$ROOT"
exec "$VENV/bin/streamlit" run dashboard/app.py
