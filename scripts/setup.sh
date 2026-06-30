#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$ROOT_DIR/.venv"
PYTHON_BIN="$VENV_DIR/bin/python"

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: uv is not installed or not in PATH." >&2
  exit 1
fi

if ! command -v npm >/dev/null 2>&1; then
  echo "Error: npm is not installed or not in PATH." >&2
  exit 1
fi

echo "[setup] Creating/updating virtual environment with uv..."
uv venv "$VENV_DIR"

echo "[setup] Installing backend dependencies..."
uv pip install --python "$PYTHON_BIN" -r "$ROOT_DIR/apps/api/requirements.txt"

echo "[setup] Installing frontend dependencies..."
cd "$ROOT_DIR/apps/web"
npm install

echo "[setup] Done."
