# MNIST CNN Dashboard (React + shadcn/Tailwind + FastAPI)

This repository now includes a full web dashboard rebuild of the previous Gradio interface.

## Project Layout
- `apps/api`: FastAPI backend exposing training/evaluate/predict/checkpoint endpoints
- `apps/web`: React + Tailwind + shadcn-style frontend
- Existing model/training logic is reused from root modules (`train_mnist.py`, `model_io.py`, `cnn/*`).

## Quick Start (Single Command, uv-based Python env)
From repository root:

```bash
./scripts/setup.sh
./scripts/dev.sh
```

This starts:
- API on `http://localhost:8000`
- Web app on `http://localhost:5173`

## Alternative (Makefile)

```bash
make setup
make dev
```

## Manual Split Commands
If you still want separate terminals:

```bash
uv run --python .venv/bin/python uvicorn apps.api.main:app --reload --host 0.0.0.0 --port 8000
cd apps/web && npm run dev
```

Set custom host/ports for the one-command launcher:

```bash
API_PORT=8001 WEB_PORT=5174 ./scripts/dev.sh
```

## Implemented Dashboard Features
1. Train model with live updates, progress, pause/resume, stop/save, checkpoints, early-stop
2. Evaluate saved checkpoints with per-class metrics
3. Draw and predict digits with a custom canvas
4. Browse checkpoints and apply path globally across dashboard features

## Notes
- Training streaming uses Server-Sent Events (`/api/train/events`).
- Checkpoint files are expected under `checkpoints/*.json` (excluding `_session.json`).
