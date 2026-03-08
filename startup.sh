#!/usr/bin/env bash
set -euo pipefail

APP_ROOT="/home/site/wwwroot"
APP_FILE="$APP_ROOT/app.py"
PORT_VALUE="${PORT:-8000}"
LOG_FILE="/home/LogFiles/streamlit_app.log"
FAIL_FILE="/home/LogFiles/streamlit_fail.log"

if [ -f "$APP_ROOT/antenv/bin/activate" ]; then
  . "$APP_ROOT/antenv/bin/activate"
fi

streamlit run "$APP_FILE" --server.port "$PORT_VALUE" --server.address 0.0.0.0 --server.headless true --browser.gatherUsageStats false > "$LOG_FILE" 2>&1 || {
  ec=$?
  echo "STREAMLIT_FAILED_EXIT=$ec" > "$FAIL_FILE"
  echo "--- streamlit_app.log tail ---" >> "$FAIL_FILE"
  tail -n 200 "$LOG_FILE" >> "$FAIL_FILE" || true
  python -m http.server "$PORT_VALUE" --bind 0.0.0.0
}