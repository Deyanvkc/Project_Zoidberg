# ✅ Ce qui est fait — T-DEV-810 Zoidberg 2.0

> Inventaire concret de tout ce qui est implémenté et fonctionnel à ce jour. Pour ce qui reste à faire, voir [`TODO.md`](./TODO.md). Pour le détail technique, voir [`RECAP.md`](./RECAP.md).

---

## 1. Régression Logistique (baseline) — branche `baseline/training_pneumonia`

### Code
- [x] Classe `BaselineModel` POO avec `train()`, `predict()`, `save_model()`, `load_model()` (`conception/baseline_fs/baseline_model.py`)
- [x] Script d'entraînement `trainer.py` avec lecture du dataset
- [x] Script d'évaluation `tester.py` qui calcule l'accuracy
- [x] `DataLoader.conversion_img()` : Pillow → 'L' → 64×64 → flatten → /255 (`conception/utils/data_loader.py`)
- [x] Option `augment=True` pour ajouter le miroir horizontal
- [x] Sauvegarde JSON du couple `{W, B}`
- [x] Scripts `run.bat` (Windows) et `run.sh` (Unix) pour lancer training + test

### Modèles entraînés (committés dans le repo)
- [x] `models/baseline/model_baseline_30.json`
- [x] `models/baseline/model_baseline_100.json` → **73 % accuracy**
- [x] `models/baseline/model_baseline_120.json` → **73 % accuracy**
- [x] Résultats documentés dans `models/baseline/results_baseline.md`

### Algos / Math
- [x] Forward : produit scalaire + sigmoid
- [x] Loss : Binary Cross-Entropy avec clipping anti-`log(0)`
- [x] Optimisation : SGD (1 update par image)
- [x] Backprop : dérivée combinée sigmoid + BCE simplifiée

---

## 2. MLP — branche `mlp/training_pneumonia`

### Code
- [x] Classe `MLP` POO avec architecture paramétrable (`conception/mlp_fs/mlp.py`)
- [x] Init aléatoire des poids `uniform(-0.1, 0.1)` (casse de symétrie)
- [x] `train_mlp.py` — script d'entraînement
- [x] `mlp_tester.py` — classe d'évaluation
- [x] `test_mlp.py` — script standalone de test
- [x] `ImageProcessor` — pipeline data partagé (`conception/utils/image_processor.py`)
- [x] `MathUtils` — sigmoid, prédiction, BCE, update SGD (`conception/utils/math_utils.py`)
- [x] `ModelManager` — save/load JSON dual baseline+MLP (`conception/utils/model_manager.py`)

### Modèles entraînés (committés)
- [x] `models/mlp/model_mlp_1_16.json` (test rapide 1 epoch)
- [x] `models/mlp/model_mlp_50_16.json` → **82 % accuracy**
- [x] `models/mlp/model_mlp_55_16.json` → **77 % accuracy** (avec data-augmentation)
- [x] Résultats documentés dans `models/mlp/results_mlp.md`

### Architecture
- [x] Réseau 2 couches : `Input(4096) → Hidden(16, sigmoid) → Output(1, sigmoid)`
- [x] Forward pass complet
- [x] Backpropagation manuelle complète (chain rule via dérivée sigmoid)
- [x] Shuffle d'époque

---

## 3. CNN — branche `cnn/training_dashboard` (HEAD)

### Couches from-scratch (Python pur, `cnn/core/`)
- [x] `ConvolutionalLayer` : forward + backward + update + mini-batch accumulation
- [x] `ReLULayer` : forward + backward
- [x] `PoolingLayer` : max + avg pooling, stride configurable, padding optionnel
- [x] `FlattenLayer` : 3D → 1D + inverse
- [x] `FullyConnectedLayer` : forward + backward + mini-batch accumulation
- [x] Initialisation He / Xavier-like (`sqrt(6 / fan_in)`)
- [x] Sérialisation `get_config()` / `from_config()` sur toutes les couches

### Couches Numba/CUDA (`cnn/numba/`)
- [x] Réimplémentation GPU des 5 couches via `@cuda.jit`
- [x] Kernels conv (forward, bias_grad, filter_grad, input_grad, update)
- [x] Kernels max/avg pool (forward + backward avec atomic add)
- [x] Kernels FC (forward, weight_grad, input_grad, weight_update)
- [x] Kernels ReLU + Flatten
- [x] API identique au backend Python pur (interchangeable au runtime)

### Boucle d'entraînement (`cnn/nn.py`)
- [x] Mini-batch via `accumulate_grad()` / `update_accumulated()`
- [x] Shuffle par époque
- [x] Callbacks `on_step` (interruption) et `on_epoch_end` (lr scheduling)
- [x] Reprise via `start_epoch` / `start_step`
- [x] `epoch_limit` pour sous-échantillonner

### Helpers (`cnn/core/helpers.py`)
- [x] 4 types de problèmes : `REGRESSION`, `BINARY`, `MULTI_CLASS`, `MULTI_LABEL`
- [x] Activations : sigmoid (stabilisée), softmax (stabilisé `exp(x − max)`)
- [x] Losses : MSE, BCE, Cross-Entropy
- [x] Dérivées combinées (sigmoid+BCE, softmax+CE)

### Sérialisation (`model_io.py`)
- [x] Format JSON versionné (`format_version: 2`)
- [x] `save_model()` / `load_model()` portables entre backends
- [x] `save_training_state()` / `load_training_state()` avec sidecar `_session.json`
- [x] Reprise complète d'un entraînement après pause/crash

### Pipeline MNIST (`train_mnist.py`)
- [x] Lecture format IDX (images + labels)
- [x] Construction de tenseurs `(1, 28, 28)`
- [x] Architecture : Conv16(5×5) → Pool → Conv32(3×3) → Pool → FC128 → FC10 → Softmax
- [x] Calcul automatique de la taille FC (`compute_fc_input_size`)
- [x] Évaluation par accuracy

---

## 4. Tableau de bord web — `apps/`

### Backend FastAPI (`apps/api/`)
- [x] 10 endpoints REST (health, train state/start/pause/stop, events SSE, checkpoints, evaluate, predict, network)
- [x] `TrainingManager` thread-safe (RLock, Condition)
- [x] File d'événements `deque(maxlen=4000)` avec replay par `last_event_id`
- [x] Pause/Stop via flags lus dans le callback `on_step`
- [x] Early stopping (patience configurable)
- [x] ReduceLROnPlateau
- [x] lr_decay exponentiel
- [x] Checkpoints périodiques pendant l'entraînement
- [x] Probe accuracy (200 images du test set en cours d'epoch)
- [x] Schémas Pydantic (`schemas.py`) pour tous les contrats API

### Frontend React (`apps/web/`)
- [x] Stack : React + TypeScript + Vite + Tailwind + shadcn/ui
- [x] Architecture feature-based (`features/{train,evaluate,predict,checkpoints}/`)
- [x] React Router (4 pages)
- [x] Page `/training` — formulaire complet, courbes live (loss + accuracy par époque + par step), logs auto-scrollés
- [x] Page `/evaluation` — accuracy globale + tableau par classe
- [x] Page `/drawing` — canvas freehand, prédiction temps réel, top-K bars
- [x] Page `/checkpoints` — sélection / activation globale
- [x] Hook `use-training-events.ts` — connexion SSE avec reconnect + last_event_id
- [x] Persistance localStorage (réglages + chemin du modèle actif)
- [x] Visualiseur de réseau — heatmaps des filtres conv

---

## 5. Data handling (acquis partiel)

### Pipelines existants (par branche)
- [x] `DataLoader` (baseline) : Pillow → 'L' → 64×64 → flatten → /255 + augmentation miroir optionnelle
- [x] `ImageProcessor` (MLP) : essentiellement le même pipeline, dupliqué dans `conception/utils/image_processor.py`
- [x] `train_mnist.py` : lecture format IDX pour MNIST (CNN actuel)

### Datasets utilisés
- [x] **MNIST** (chiffres manuscrits 28×28) : utilisé par le CNN actuel, fichiers IDX dans `data/mnist/`
- [x] **chest_Xray** (Kaggle) : utilisé par baseline et MLP, attendu sous `data/chest_Xray/{train,test,val}/{NORMAL,PNEUMONIA}/`

### Choix de preprocessing actuels
- [x] Conversion en niveaux de gris (`'L'`)
- [x] Redimensionnement 64×64 (LR + MLP) ou 28×28 (CNN/MNIST)
- [x] Normalisation par division par 255 (valeurs ∈ [0, 1])
- [x] Augmentation : miroir horizontal optionnel (MLP uniquement)

> ⚠️ Attention : la méthode `img.get_flattened_data()` utilisée dans le code baseline/MLP n'est **pas** standard Pillow (la méthode standard est `img.getdata()`) — à vérifier si le code marche réellement ou si c'est une dépendance custom.

---

## 6. Documentation existante

### Fichiers à la racine du repo
- [x] `README.md` (sur `cnn/training_dashboard`) — quick start, structure, dashboard features, endpoints API
- [x] `ARCHITECTURE.md` — design du dashboard (rebuild Gradio → React/FastAPI)
- [x] `RECAP.md` — vue technique complète des 3 algos + dashboard
- [x] `DONE.md` — ce fichier (état actuel)
- [x] `TODO.md` — ce qui reste à faire
- [x] `ROADMAP.md` — plan d'exécution étape par étape

### READMEs par branche
- [x] `README.md` sur `baseline/training_pneumonia` — explique l'algo, comment lancer le run
- [x] `README.md` sur `mlp/training_pneumonia` — équivalent pour le MLP
- [x] `README.md` sur `cnn/training_dashboard` — orienté dashboard MNIST

### Documentation inline du code
- [x] Docstrings sur les méthodes clés (`NeuralNetwork.train`, helpers...)
- [x] Commentaires explicatifs dans `train_mnist.py` (compute_fc_input_size, build_subset...)
- [x] Schémas Pydantic typés pour l'API (`apps/api/schemas.py`)

### Résultats expérimentaux trackés
- [x] `models/baseline/results_baseline.md` — résultats de la régression logistique
- [x] `models/mlp/results_mlp.md` — résultats du MLP

---

## 7. Infrastructure projet

- [x] Repo git multi-branches (1 par algo + branches d'évolution CNN)
- [x] `package.json` racine avec `npm run dev` qui lance API + web concurrently
- [x] `Makefile` + `scripts/{setup,dev}.sh` pour Linux/macOS
- [x] `.gitignore` qui exclut `data/`, `__pycache__/`, `node_modules/`, etc.
- [x] FastAPI génère un Swagger automatique sur `/docs` et `/redoc` (à confirmer)
- [x] Build frontend via Vite, dev server avec hot reload
- [x] Concurrently côté Node pour orchestrer API + Web

---

## Récapitulatif chiffré

| Composant | État |
|---|---|
| Régression Logistique | ✅ 100 % |
| MLP | ✅ 100 % |
| CNN (couches + backprop) | ✅ 100 % |
| CNN backend Numba/CUDA | ✅ 100 % |
| CNN sur MNIST | ✅ 100 % |
| **CNN sur `chest_Xray`** | ❌ **0 %** |
| Sérialisation CNN | ✅ 100 % |
| Reprise après pause | ✅ 100 % |
| Dashboard backend | ✅ 100 % |
| Dashboard frontend | ✅ 100 % |
| Comparaison rigoureuse 3 algos | ❌ ~10 % |
| Métriques médicales (Recall/F1/AUC) | ❌ 0 % |
| Cross-Validation | ❌ 0 % |
| **Data handling** (loader unifié, EDA, gestion déséquilibre) | 🟡 ~30 % |
| **Documentation onboarding** (INSTALL, DATASET, ALGORITHMS, ADR…) | 🟡 ~40 % |
| **Reproductibilité** (seeds, lockfiles, experiment tracking) | ❌ ~15 % |
| **Tests** (gradient check, persistence, intégration) | ❌ 0 % |

**Globalement** : l'infrastructure est très solide, mais le CNN n'a pas encore vu une seule radiographie de pneumonie, et aucun des 3 algos n'a été évalué avec des métriques pertinentes pour le diagnostic médical. Côté **data**, chaque branche a son propre loader dupliqué et le dataset n'a jamais été exploré formellement (pas d'EDA, pas de gestion documentée du déséquilibre des classes). Côté **documentation**, les fichiers techniques internes sont bons (RECAP, ROADMAP, TODO, DONE) mais il manque le tour guidé pour onboarder un nouveau venu et les supports pour la soutenance.
