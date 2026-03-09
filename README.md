# MNIST CNN Dashboard (React + shadcn/Tailwind + FastAPI)

Full web dashboard for training, evaluating, and using a from-scratch CNN on MNIST — built with React, Tailwind, shadcn-style components, and a FastAPI backend.

## Project Layout

```
apps/api/          FastAPI backend (training, evaluate, predict, checkpoints)
apps/web/          React + Tailwind + shadcn-style frontend
cnn/               CNN implementation (pure Python & Numba/CUDA variants)
scripts/           Shell helpers (setup, dev — Linux/macOS)
train_mnist.py     Standalone training script
model_io.py        Model serialisation helpers
```

## Prerequisites

- **Python 3.10+** with [uv](https://github.com/astral-sh/uv) installed
- **Node.js 18+** with npm

## Quick Start

### Windows (PowerShell or any terminal)

From the repository root:

```bash
npm install        # installs root deps + apps/web deps automatically
npm run dev        # starts API (port 8000) and Web (port 5173) concurrently
```

### Linux / macOS (Bash)

```bash
./scripts/setup.sh   # creates venv + installs Python & npm dependencies
./scripts/dev.sh     # starts API + Web concurrently
```

Or with Make:

```bash
make setup
make dev
```

Once running:
- **API** → http://localhost:8000
- **Web UI** → http://localhost:5173

### Available npm scripts

| Command | Description |
|---|---|
| `npm run dev` | Start both API + Web concurrently |
| `npm run dev:api` | Start API server only |
| `npm run dev:web` | Start Web frontend only |
| `npm run build:web` | Production build of the frontend |

### Custom host/ports (Bash only)

```bash
API_PORT=8001 WEB_PORT=5174 ./scripts/dev.sh
```

## Dashboard Features

1. **Training** — Configure hyperparameters, stream live progress via SSE, pause/resume, stop & save, periodic checkpoints, early stopping
2. **Evaluation** — Evaluate saved checkpoints with overall and per-class accuracy metrics
3. **Drawing** — Draw digits on a responsive canvas and get real-time predictions with top-K scores
4. **Checkpoints** — Browse saved checkpoints and apply a model path globally across all features

### Settings Persistence

All training form settings (backend, epochs, learning rate, limits, etc.) and the active model path are saved to **localStorage**. Your configuration is automatically restored when you reload the page or restart the server — no need to re-enter values each time.

## Notes

- Training streaming uses **Server-Sent Events** (`GET /api/train/events`).
- Checkpoint files are expected under `checkpoints/*.json` (excluding `_session.json`).
- See [`ARCHITECTURE.md`](ARCHITECTURE.md) for detailed design documentation.
