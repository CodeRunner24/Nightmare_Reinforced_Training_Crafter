#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
export REFLEX_TELEMETRY_ENABLED=false
export NIGHTMARE_ALLOW_RUNS="${NIGHTMARE_ALLOW_RUNS:-0}"
exec "$HOME/.venvs/nightmare-dashboard/bin/reflex" run --env prod --frontend-port 3050 --backend-port 8050 --backend-host 0.0.0.0
