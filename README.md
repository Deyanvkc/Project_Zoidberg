# MNIST CNN Dashboard (React + shadcn/Tailwind + FastAPI)

Full web dashboard for training, evaluating, and using a from-scratch CNN on MNIST — built with React, Tailwind, shadcn-style components, and a FastAPI backend.

## Project Layout

```
apps/api/          FastAPI backend (training, evaluate, predict, checkpoints)
apps/web/          React + Tailwind + shadcn-style frontend
cnn/               CNN implementation (pure Python & Numba/CUDA variants)
data/mnist/        MNIST binary dataset files
checkpoints/       Saved model weights and session state (JSON)
scripts/           Shell helpers (setup, dev — Linux/macOS)
train_mnist.py     Standalone training script
model_io.py        Model serialisation helpers
```

## Prerequisites

- **Python 3.10+** with [uv](https://github.com/astral-sh/uv) installed
- **Node.js 18+** with npm

## Quick Start

### 1 — Install dependencies

```bash
# Python venv + packages
uv sync

# Frontend packages
npm install          # also installs root concurrently helper
cd apps/web && npm install
```

### 2 — Run (single command from root)

```bash
npm run dev
```

This starts both services concurrently with colour-coded output:

| Service | URL |
|---|---|
| FastAPI backend | http://localhost:8000 |
| React frontend | http://localhost:5173 |

### Available npm scripts (root)

| Command | Description |
|---|---|
| `npm run dev` | Start **both** API + Web concurrently |
| `npm run dev:api` | Start API server only |
| `npm run dev:web` | Start Web frontend only |

### Linux / macOS alternative (Bash / Make)

```bash
./scripts/setup.sh   # creates venv + installs all dependencies
make dev             # starts API + Web via dev.sh
```

## Dashboard Features

### Training
- Configure backend (`python` CPU or `numba` CUDA), epochs, learning rate, LR decay, train/test sample limits, seed, checkpoint interval, early stopping patience
- Stream live progress via **Server-Sent Events**: step loss, running mean loss, probe accuracy
- Pause, resume, and stop & save at any time
- **Training Curves** chart with two views:
  - **Epochs** — per-epoch mean loss (left axis) and test accuracy (right axis, 0–100 % in 10 % steps)
  - **Steps** — intra-epoch step loss + probe accuracy for any completed epoch or the live current epoch, with configurable step-averaging interval
- Epoch Losses and Epoch Accuracies lists auto-scroll to the latest entry
- Live Logs panel auto-scrolls while new lines arrive; stops when you scroll up

### Evaluation
- Evaluate any saved checkpoint against the test set
- Overall accuracy + per-class breakdown table

### Drawing / Prediction
- Responsive freehand canvas
- Real-time prediction after each stroke: top predicted digit + full top-K probability bar chart

### Checkpoints
- Browse all saved checkpoints (`checkpoints/*.json`)
- Select a checkpoint to use it globally across Evaluate, Predict, and Training resume

### Settings Persistence
All training form settings (backend, epochs, learning rate, limits, seed, etc.) and the active model path are saved to **localStorage** and restored automatically on page reload.

## Backend

```
GET  /api/health
GET  /api/train/state
POST /api/train/start
POST /api/train/pause
POST /api/train/stop
GET  /api/train/events     (SSE stream)
POST /api/evaluate
POST /api/predict
GET  /api/checkpoints
```

The SSE state payload includes `epoch_losses`, `epoch_accuracies`, `step_losses`, `step_accuracies`, `current_step_losses`, and `current_step_accuracies` so the frontend can render both historical and live-intra-epoch charts without any extra polling.

## CUDA / Numba backend

The **numba** backend requires CUDA toolkit **≤ 12.x** (Numba 0.64 does not support CUDA 13+). If you have CUDA 13, use the default **python** backend — it runs on CPU via NumPy with no additional setup.

## Notes

- See [`ARCHITECTURE.md`](ARCHITECTURE.md) for detailed design documentation.
- Checkpoint files are saved as `<path>.json` (weights) and `<path>_session.json` (training session state).
