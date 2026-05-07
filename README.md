# Zoidberg 2.0 — Détection de pneumonie sur radiographies thoraciques

Comparaison **from-scratch** de trois algorithmes de classification (Régression Logistique, MLP, CNN) sur le dataset Chest X-Ray Pneumonia, avec tableau de bord web pour piloter l'entraînement, l'évaluation et la prédiction.

> ⚠️ **État actuel** : le CNN tourne pour l'instant sur **MNIST** (28×28, 10 classes) en validation rapide. Le portage sur `chest_Xray` est l'EPIC 1 (chemin critique). La régression logistique et le MLP, eux, sont déjà branchés sur `chest_Xray` (résultats 73 % et 82 % d'accuracy).

## Documentation projet

| Fichier | Rôle |
|---|---|
| [`RECAP.md`](./RECAP.md) | Récapitulatif technique complet — architecture, formules, choix de design |
| [`DONE.md`](./DONE.md) | Inventaire de tout ce qui est implémenté |
| [`TODO.md`](./TODO.md) | Checklist de ce qui reste à faire, classé par criticité |
| [`ROADMAP.md`](./ROADMAP.md) | Plan d'exécution étape par étape (fichiers, code, estimations) |
| [`EXECUTION_PLAN.md`](./EXECUTION_PLAN.md) | Plan structuré par EPICs, depuis l'unification jusqu'à la soutenance |
| [`ARCHITECTURE.md`](./ARCHITECTURE.md) | Design du dashboard (rebuild Gradio → React/FastAPI) |
| [`docs/`](./docs/) | DATASET.md, ALGORITHMS.md, ADRs |

## Structure du dépôt (cible EPIC 0)

```
zoidberg-2.0/
├── src/                              # cœur du code réutilisable
│   ├── dataset/                      # loader, augmentation, balancing, splits
│   ├── models/                       # baseline, mlp, cnn, hierarchical
│   ├── _legacy/                      # math_utils, model_manager (à fusionner)
│   ├── metrics.py                    # accuracy, recall, F1, ROC-AUC (EPIC 6)
│   ├── cross_validation.py           # K-Fold stratifié (EPIC 6)
│   ├── persistence.py                # save/load unifié (EPIC 2/3)
│   └── viz.py                        # plots (EPIC 6/9)
├── apps/
│   ├── api/                          # FastAPI backend
│   └── web/                          # React frontend
├── notebooks/                        # 9 notebooks (EPIC 1, 2, 4, 6, 7, 9)
├── scripts/                          # CLI wrappers (download, train, compare, report)
├── tests/                            # pytest stubs
├── docs/                             # DATASET, ALGORITHMS, decisions/ (ADRs)
├── data/                             # gitignored (chest_Xray, mnist)
├── checkpoints/                      # modèles entraînés (format unifié à venir)
├── cnn/                              # legacy — couches CNN (Python + Numba) à migrer dans src/models/cnn/
├── conception/                       # legacy — scripts d'entraînement (utilisent src/)
├── train_mnist.py                    # legacy — entrée CNN sur MNIST
└── model_io.py                       # legacy — sérialisation CNN à fusionner avec src/persistence.py
```

## Convention de branches

Tout nouveau travail part de `integration/unified` et y revient via Pull Request.

| Préfixe | Usage | Exemple |
|---|---|---|
| `feat/` | Nouvelle fonctionnalité | `feat/eda-notebook` |
| `fix/` | Correction de bug | `fix/mlp-relu-divergence` |
| `chore/` | Hygiène, refactor non-fonctionnel | `chore/restructure-src` |
| `docs/` | Documentation pure | `docs/algorithms-md` |
| `experiment/` | Expérimentation jetable | `experiment/pca-100-components` |

Règle d'or : **une branche = un EPIC ou une sous-tâche d'EPIC.** Pas de branches qui vivent 3 semaines.

Les branches `archive/*` (tags) conservent l'historique des branches obsolètes pré-unification (`main`, `mlp_and_baseline`, `baseline/training_pneumonia`, `mlp/training_pneumonia`, `cnn/architecture_setup`, `cnn/numba`, `cnn/training_pneumonia`).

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
