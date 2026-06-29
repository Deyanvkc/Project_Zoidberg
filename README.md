# Zoidberg 2.0 — Détection de pneumonie sur radiographies thoraciques

Comparaison **from-scratch** de plusieurs algorithmes de classification (Régression Logistique, MLP, CNN, classifieur hiérarchique) sur le dataset Chest X-Ray Pneumonia, avec tableau de bord web pour piloter l'entraînement, l'évaluation et la prédiction.

## Documentation projet

| Fichier | Rôle |
|---|---|
| [`docs/INSTALL.md`](./docs/INSTALL.md) | **Installation pas-à-pas** (Windows / Linux / macOS) |
| [`docs/USAGE.md`](./docs/USAGE.md) | **Comment lancer / entraîner / évaluer** — guide pratique |
| [`docs/CONTRIBUTING.md`](./docs/CONTRIBUTING.md) | Convention de branches et workflow de PR |
| [`docs/ALGORITHMS.md`](./docs/ALGORITHMS.md) | Vue pédagogique des algorithmes (math + intuition) |
| [`docs/DATASET.md`](./docs/DATASET.md) | Description du dataset (volumes, déséquilibre, splits) |
| [`docs/DATA_AUGMENTATION.md`](./docs/DATA_AUGMENTATION.md) | Variation des données + catalogue d'augmentations (issue #43) |
| [`docs/METRICS.md`](./docs/METRICS.md) | Métriques & justification du ROC-AUC (issue #26) |
| [`docs/PERFORMANCE.md`](./docs/PERFORMANCE.md) | Backends d'entraînement (python / numpy / batché / GPU) — jusqu'à ~130 000× |
| [`docs/REPORT.html`](./docs/REPORT.html) | **Rapport technique autoportant** (généré, issue #23) |
| [`docs/presentation/slides.md`](./docs/presentation/slides.md) | Deck de soutenance → `slides.pptx` via pandoc (issue #25) |
| [`ARCHITECTURE.md`](./ARCHITECTURE.md) | Design du dashboard (rebuild Gradio → React/FastAPI) |
| [`docs/decisions/`](./docs/decisions/) | Architecture Decision Records (ADRs) |

## Quickstart en 5 minutes

Les commandes Python dépendent du shell. Voir [`docs/INSTALL.md`](./docs/INSTALL.md)
pour les variantes complètes Windows / Linux / macOS.

### Linux / macOS

```bash
git clone https://github.com/EpitechMscProPromo2027/T-DEV-810-NCY_2.git
cd T-DEV-810-NCY_2
git checkout develop

python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r apps/api/requirements.txt
npm install
cd apps/web && npm install && cd ../..

.venv/bin/kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p data --unzip
npm run dev
```

### Windows PowerShell

```powershell
git clone https://github.com/EpitechMscProPromo2027/T-DEV-810-NCY_2.git
cd T-DEV-810-NCY_2
git checkout develop

py -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\pip install -r apps\api\requirements.txt
npm install
cd apps/web; npm install; cd ../..

.venv\Scripts\kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p data --unzip
npm run dev
```

Dashboard : http://localhost:5173. API : http://localhost:8000.
Pour les commandes du quotidien (entraîner, évaluer, comparer), voir [`docs/USAGE.md`](./docs/USAGE.md).

## Structure du dépôt

```
zoidberg-2.0/
├── src/                              # cœur du code réutilisable
│   ├── dataset/                      # loader, augmentation, balancing, splits
│   ├── models/                       # baseline, mlp, cnn, hierarchical, som
│   ├── _legacy/                      # math_utils, model_manager (à fusionner)
│   ├── metrics.py                    # accuracy, recall, F1, ROC-AUC
│   ├── cross_validation.py           # K-Fold stratifié
│   ├── persistence.py                # save/load unifié
│   └── viz.py                        # plots
├── apps/
│   ├── api/                          # FastAPI backend
│   └── web/                          # React frontend
├── notebooks/                        # 12 notebooks pédagogiques (01–12)
├── scripts/                          # CLI wrappers (download, train, compare, report, benchmark)
├── tests/                            # pytest
├── docs/                             # DATASET, METRICS, REPRODUCIBILITY, ALGORITHMS, decisions/ (ADRs)
├── data/                             # gitignored (chest_Xray, mnist)
├── checkpoints/                      # modèles entraînés exposés à l'app et aux scripts
├── cnn/                              # implémentations CNN historiques, exposées via src.models.cnn
├── conception/                       # archive — anciens scripts d'entraînement, ne pas utiliser pour les runs finaux
├── train_mnist.py                    # legacy — entrée CNN sur MNIST
└── model_io.py                       # compatibilité — réexporte la persistance CNN depuis src/persistence.py
```

## Convention de branches

Tout nouveau travail part de `develop` et y revient via Pull Request.

| Préfixe | Usage | Exemple |
|---|---|---|
| `feat/` | Nouvelle fonctionnalité | `feat/eda-notebook` |
| `fix/` | Correction de bug | `fix/mlp-relu-divergence` |
| `chore/` | Hygiène, refactor non-fonctionnel | `chore/restructure-src` |
| `docs/` | Documentation pure | `docs/algorithms-md` |
| `experiment/` | Expérimentation jetable | `experiment/pca-100-components` |

Règle d'or : **une branche = un chantier ou une sous-tâche.** Pas de branches qui vivent 3 semaines.

Les branches `archive/*` (tags) conservent l'historique des branches obsolètes pré-unification (`main`, `mlp_and_baseline`, `baseline/training_pneumonia`, `mlp/training_pneumonia`, `cnn/architecture_setup`, `cnn/numba`, `cnn/training_pneumonia`).

## Prerequisites

- **Python 3.10+** (3.12 recommandé ; 3.13 fonctionne, sans numba — cf. ADR-008)
- **Node.js 18+** with npm

## Quick Start

### 1 — Install dependencies

```bash
# Python venv + packages (uv)
uv venv .venv
uv pip install --python .venv -r apps/api/requirements.txt
# ... ou sans uv :
#   python -m venv .venv && .venv/bin/pip install -r apps/api/requirements.txt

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
  - **Epochs** — per-epoch mean loss (left axis) and validation/test accuracy depending on dataset workflow (right axis, 0–100 % in 10 % steps)
  - **Steps** — intra-epoch step loss + probe accuracy for any completed epoch or the live current epoch, with configurable step-averaging interval
- Epoch Losses and Epoch Accuracies lists auto-scroll to the latest entry
- Live Logs panel auto-scrolls while new lines arrive; stops when you scroll up

### Evaluation
- Evaluate any saved checkpoint against the test set
- Overall accuracy + per-class breakdown table

### Prediction
- Chest X-ray upload for pneumonia checkpoints
- Legacy MNIST drawing canvas for digit checkpoints
- Top-K probability bar chart with class labels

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
