#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

load_env() {
  if [[ -f .env ]]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
  fi
  EMBED_MODEL="${EMBED_MODEL:-nomic-embed-text}"
  CHAT_MODEL="${CHAT_MODEL:-gemma4}"
}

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

show_config_banner() {
  cat <<EOF

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Mino first-time setup
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Using models:
    Chat:  ${CHAT_MODEL}
    Embed: ${EMBED_MODEL}

  To use different models, STOP NOW (Ctrl+C),
  copy .env.example → .env, edit it, then re-run.

  Press Enter to continue (downloads several GB)…
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EOF
  read -r _
}

wait_for_ollama() {
  echo "Waiting for Ollama to start…"
  local i=0
  while [[ $i -lt 60 ]]; do
    if docker compose exec -T ollama ollama list >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
    i=$((i + 1))
  done
  echo "Error: Ollama did not become ready in time."
  exit 1
}

require_docker
load_env
show_config_banner

mkdir -p documents

echo "Building Mino containers…"
docker compose build

echo "Starting Ollama…"
docker compose up -d ollama
wait_for_ollama

echo "Downloading embed model (${EMBED_MODEL})…"
docker compose exec -T ollama ollama pull "$EMBED_MODEL"

echo "Downloading chat model (${CHAT_MODEL})…"
docker compose exec -T ollama ollama pull "$CHAT_MODEL"

touch .mino-installed
echo ""
echo "Install complete. Run ./scripts/launch.sh to start Mino."
