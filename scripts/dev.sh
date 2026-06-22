#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
API_HOST="${API_HOST:-0.0.0.0}"
API_PORT="${API_PORT:-8000}"
WEB_HOST="${WEB_HOST:-0.0.0.0}"
WEB_PORT="${WEB_PORT:-5173}"
API_BASE_URL="${VITE_API_BASE_URL:-http://localhost:${API_PORT}}"

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: uv is not installed or not in PATH." >&2
  exit 1
fi

if ! command -v npm >/dev/null 2>&1; then
  echo "Error: npm is not installed or not in PATH." >&2
  exit 1
fi

cleanup() {
  local exit_code="$?"
  trap - EXIT INT TERM

  if [[ -n "${API_PID:-}" ]]; then
    kill "$API_PID" >/dev/null 2>&1 || true
  fi
  if [[ -n "${WEB_PID:-}" ]]; then
    kill "$WEB_PID" >/dev/null 2>&1 || true
  fi

  wait >/dev/null 2>&1 || true
  exit "$exit_code"
}

trap cleanup EXIT INT TERM

echo "[dev] Starting API on ${API_HOST}:${API_PORT}"
(
  cd "$ROOT_DIR"
  uv run uvicorn apps.api.main:app --reload --host "$API_HOST" --port "$API_PORT"
) &
API_PID=$!

echo "[dev] Starting Web on ${WEB_HOST}:${WEB_PORT} (API=${API_BASE_URL})"
(
  cd "$ROOT_DIR/apps/web"
  VITE_API_BASE_URL="$API_BASE_URL" npm run dev -- --host "$WEB_HOST" --port "$WEB_PORT"
) &
WEB_PID=$!

wait -n "$API_PID" "$WEB_PID"
