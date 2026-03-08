#!/usr/bin/env bash
set -euo pipefail

APP_ROOT="/home/site/wwwroot"
APP_FILE="$APP_ROOT/app.py"
VENV_PY="$APP_ROOT/antenv/bin/python"
PORT_VALUE="${PORT:-8000}"
LOG_FILE="/home/LogFiles/custom_startup.log"

{
  echo "===== startup $(date -u +%Y-%m-%dT%H:%M:%SZ) ====="
  echo "PWD=$(pwd)"
  echo "APP_ROOT=$APP_ROOT"
  echo "PORT=$PORT_VALUE"
  ls -la "$APP_ROOT" | head -n 60
} >> "$LOG_FILE" 2>&1

if [ ! -x "$VENV_PY" ]; then
  echo "ERROR: missing venv python at $VENV_PY" >> "$LOG_FILE" 2>&1
  exit 1
fi

if [ ! -f "$APP_FILE" ]; then
  echo "ERROR: missing app file at $APP_FILE" >> "$LOG_FILE" 2>&1
  exit 1
fi

exec "$VENV_PY" -m streamlit run "$APP_FILE" --server.port "$PORT_VALUE" --server.address 0.0.0.0
