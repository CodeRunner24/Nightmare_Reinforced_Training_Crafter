#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT_DIR="$PWD"
UV_BIN="$ROOT_DIR/.tools/uv"
UI_ENV="$HOME/.venvs/nightmare-dashboard"
if [ ! -x "$UI_ENV/bin/python" ]; then
  "$UV_BIN" venv --python "$ROOT_DIR/.venv-wsl/bin/python" "$UI_ENV"
fi
"$UV_BIN" pip install --python "$UI_ENV/bin/python" -r dashboard/requirements.txt
cd dashboard
"$UI_ENV/bin/reflex" init --name nightmare --template blank
