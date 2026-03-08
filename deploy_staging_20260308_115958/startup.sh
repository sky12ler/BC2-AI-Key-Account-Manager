#!/usr/bin/env bash
set -euo pipefail

APP_ROOT="/home/site/wwwroot"
APP_FILE="$APP_ROOT/app.py"
VENV_PY="$APP_ROOT/antenv/bin/python"
PORT_VALUE="${PORT:-8000}"

echo "STARTUP_MARKER: entering startup.sh"
echo "STARTUP_MARKER: PWD=$(pwd) APP_ROOT=$APP_ROOT PORT=$PORT_VALUE"
ls -la "$APP_ROOT" | head -n 40

if [ ! -x "$VENV_PY" ]; then
  echo "STARTUP_MARKER_ERROR: missing venv python at $VENV_PY"
  exit 1
fi

if [ ! -f "$APP_FILE" ]; then
  echo "STARTUP_MARKER_ERROR: missing app file at $APP_FILE"
  exit 1
fi

echo "STARTUP_MARKER: launching streamlit"
exec "$VENV_PY" -m streamlit run "$APP_FILE" --server.port "$PORT_VALUE" --server.address 0.0.0.0