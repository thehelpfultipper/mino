#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

APP_URL="http://localhost:8000"
HEALTH_URL="${APP_URL}/health"

require_docker() {
  if ! command -v docker >/dev/null 2>&1; then
    echo "Error: Docker is not installed. Install Docker Desktop, then try again."
    exit 1
  fi
  if ! docker info >/dev/null 2>&1; then
    echo "Error: Docker is not running. Start Docker Desktop, then try again."
    exit 1
  fi
  if ! docker compose version >/dev/null 2>&1; then
    echo "Error: docker compose is not available. Update Docker Desktop, then try again."
    exit 1
  fi
}

wait_for_api() {
  echo "Waiting for Mino to be ready…"
  local i=0
  while [[ $i -lt 90 ]]; do
    if curl -sf "$HEALTH_URL" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
    i=$((i + 1))
  done
  echo "Error: Mino did not become ready in time. Check logs with: docker compose logs api"
  exit 1
}

open_browser() {
  if [[ "$OSTYPE" == darwin* ]]; then
    open "$APP_URL"
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$APP_URL"
  else
    echo "Open ${APP_URL} in your browser."
  fi
}

require_docker

if [[ ! -f .mino-installed ]]; then
  bash "$ROOT/scripts/install.sh"
fi

echo "Starting Mino…"
docker compose up -d --wait

wait_for_api
open_browser
echo "Mino is running at ${APP_URL}"
