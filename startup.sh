#!/usr/bin/env bash
set -eu

APP_ROOT="${APP_PATH:-$(pwd)}"
APP_FILE="$APP_ROOT/app.py"
REQ_FILE="$APP_ROOT/requirements.txt"
PORT_VALUE="${PORT:-8000}"

echo "[startup] app root: $APP_ROOT"
echo "[startup] app file: $APP_FILE"
echo "[startup] req file: $REQ_FILE"
echo "[startup] port: $PORT_VALUE"

if [ ! -f "$APP_FILE" ]; then
  echo "[startup] ERROR: app.py not found at $APP_FILE"
  ls -la "$APP_ROOT" || true
  exit 1
# Resolve actual app root in both regular and Oryx compressed startup modes.
if [ -n "${APP_PATH:-}" ] && [ -f "${APP_PATH}/app.py" ]; then
  APP_ROOT="$APP_PATH"
elif [ -f "$(pwd)/app.py" ]; then
  APP_ROOT="$(pwd)"
elif [ -f "/home/site/wwwroot/app.py" ]; then
  APP_ROOT="/home/site/wwwroot"
else
  APP_FILE_CANDIDATE="$(find /tmp -maxdepth 3 -type f -name app.py 2>/dev/null | head -n 1 || true)"
  if [ -n "$APP_FILE_CANDIDATE" ]; then
    APP_ROOT="$(dirname "$APP_FILE_CANDIDATE")"
  else
    echo "[startup] ERROR: Could not find app.py in APP_PATH, pwd, /home/site/wwwroot, or /tmp."
    echo "[startup] pwd: $(pwd)"
    ls -la /home/site/wwwroot || true
    exit 1
  fi
fi

if [ ! -f "$REQ_FILE" ]; then
  echo "[startup] ERROR: requirements.txt not found at $REQ_FILE"
  ls -la "$APP_ROOT" || true
  exit 1
fi
APP_FILE="$APP_ROOT/app.py"

if [ -x "$APP_ROOT/antenv/bin/python" ]; then
  PY_BIN="$APP_ROOT/antenv/bin/python"
else
  PY_BIN="python"
fi

echo "[startup] app root: $APP_ROOT"
echo "[startup] app file: $APP_FILE"
echo "[startup] python bin: $PY_BIN"
echo "[startup] port: $PORT_VALUE"
echo "[startup] python version:"
"$PY_BIN" -V
