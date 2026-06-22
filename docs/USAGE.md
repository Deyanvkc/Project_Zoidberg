# Guide d'utilisation

> Qu'est-ce que je tape pour faire X ?
>
> Ce document est organisé par cas d'usage : tu cherches l'action que tu veux
> faire, tu copies-colles les commandes, ça marche.

Pour l'installation initiale, voir [`INSTALL.md`](./INSTALL.md).
Pour la convention de branches et le workflow de PR, voir [`CONTRIBUTING.md`](./CONTRIBUTING.md).

---

## Sommaire

1. [Lancer le dashboard web](#1-lancer-le-dashboard-web)
2. [Entraîner un modèle en CLI](#2-entraîner-un-modèle-en-cli)
3. [Évaluer un checkpoint](#3-évaluer-un-checkpoint)
4. [Lancer les notebooks Jupyter](#4-lancer-les-notebooks-jupyter)
5. [Lancer la cross-validation comparative](#5-lancer-la-cross-validation-comparative)
6. [Générer le rapport HTML final](#6-générer-le-rapport-html-final)
7. [Lancer les tests](#7-lancer-les-tests)
8. [Workflow type pour produire un nouveau modèle de A à Z](#8-workflow-type)

---

## 1. Lancer le dashboard web

Le dashboard permet de piloter les entraînements en temps réel (loss/accuracy live, pause/stop, sauvegarde de checkpoint, dessin pour test rapide).

### Démarrage

#### Option A — un seul terminal (recommandé)

```bash
npm run dev
```

Lance le backend FastAPI (port 8000) **et** le frontend React (port 5173) en parallèle, avec output coloré.

#### Option B — deux terminaux séparés

**Terminal 1 — backend** :

```bash
# Linux / macOS
.venv/bin/python -m uvicorn apps.api.main:app --reload --host 0.0.0.0 --port 8000
```

```powershell
# Windows
.venv\Scripts\python -m uvicorn apps.api.main:app --reload --host 0.0.0.0 --port 8000
```

**Terminal 2 — frontend** :

```bash
cd apps/web
npm run dev
```

### Accès

- Dashboard : http://localhost:5173
- API directe : http://localhost:8000
- Doc Swagger : http://localhost:8000/docs

### Que faire dans le dashboard

- **Training** → choisir Dataset (Pneumonia / MNIST) + hyperparamètres + Start
- **Evaluation** → choisir un checkpoint sauvegardé et l'évaluer (matrice de confusion, ROC-AUC, F1)
- **Drawing** → dessiner un chiffre, voir la prédiction live (utilité limitée pour pneumonia)
- **Checkpoints** → naviguer parmi tous les modèles entraînés

---

## 2. Entraîner un modèle en CLI

Les scripts CLI sont dans `scripts/`. Tous acceptent `--seed` (défaut 42) pour la reproductibilité.

### CNN sur pneumonie

```powershell
# Smoke test (~10 secondes — vérifie que la chaîne marche)
.venv\Scripts\python scripts/train_cnn.py --train-limit 50 --test-limit 30 --epochs 1 --batch-size 4 --backend python --image-size 64 --output checkpoints/cnn/cnn_smoke

# Convergence test (~5-10 minutes)
.venv\Scripts\python scripts/train_cnn.py --train-limit 500 --test-limit 200 --epochs 10 --batch-size 16 --lr 0.001 --backend python --output checkpoints/cnn/cnn_conv500

# Run réel avec augmentation + balancing (long en pur Python — quelques heures)
.venv\Scripts\python scripts/train_cnn.py --epochs 30 --batch-size 16 --lr 0.001 --backend python --augment --balance oversample --early-stop-patience 5 --output checkpoints/cnn/cnn_pneumonia_aug_balance
```

Toutes les options : `python scripts/train_cnn.py --help`.

### Régression logistique (legacy script, fonctionnel)

```powershell
.venv\Scripts\python conception/baseline_fs/trainer.py
.venv\Scripts\python conception/baseline_fs/tester.py
```

Note : la baseline a ses propres défauts hardcodés dans le trainer (epochs=30, lr=0.005). Modifier le fichier ou utiliser le notebook 03 pour des configurations différentes.

### MLP (legacy script)

```powershell
.venv\Scripts\python conception/mlp_fs/train_mlp.py
.venv\Scripts\python conception/mlp_fs/test_mlp.py
```

Idem : configuration dans le `__main__`. Le notebook 04 permet d'explorer ReLU vs sigmoid + PCA.

### CNN sur MNIST (validation rapide du code, pas du sujet)

```powershell
.venv\Scripts\python train_mnist.py
```

---

## 3. Évaluer un checkpoint

### Via le dashboard

Onglet **Evaluation** → coller le path du checkpoint → bouton « Run evaluation ». Renvoie accuracy + matrice de confusion + per-class precision/recall/F1 + ROC-AUC + Average Precision.

### Via Python en ligne de commande

```powershell
.venv\Scripts\python -c "
import sys; sys.path.insert(0, '.')
from src.persistence import load_model_unified
from src.dataset.loader import PneumoniaDataset
from src.metrics import format_classification_report

# Charger le modèle (auto-détecte le format LR / MLP / CNN / cascade)
model = load_model_unified('checkpoints/cnn/cnn_pneumonia_aug_balance.json')

# Charger le test set
ds = PneumoniaDataset(root='data/chest_xray/test', image_size=64, output_format='tensor3d')
X, y = ds.load()

# Évaluer
report = model.evaluate(X, y)
print(format_classification_report(report))
"
```

### Comparaison de plusieurs checkpoints

Pour comparer plusieurs runs, utiliser le notebook 08 (`08_final_comparison.ipynb`).

---

## 4. Lancer les notebooks Jupyter

```powershell
.venv\Scripts\jupyter lab notebooks
```

Liste des notebooks (par ordre logique) :

| # | Fichier | Sujet |
|---|---|---|
| 01 | `01_eda_pneumonia.ipynb` | Exploration du dataset (volumes, résolutions, déséquilibre) |
| 02 | `02_data_augmentation.ipynb` | Visualisation des augmentations + balancing |
| 03 | `03_baseline_lr.ipynb` | Régression logistique avec viz des poids appris |
| 04 | `04_mlp.ipynb` | MLP sigmoid vs ReLU + PCA + scan hyperparams |
| 05 | `05_cnn.ipynb` | CNN — 4 runs (vanilla / +aug / +balance / +aug+balance) |
| 06 | `06_hierarchical_models.ipynb` | Cascade hiérarchique vs softmax flat 3 classes |
| 07 | `07_cross_validation.ipynb` | K-Fold visualisé (boxplots stabilité) |
| 08 | `08_final_comparison.ipynb` | **Comparaison finale** (le notebook que le jury va lire) |
| 09 | `09_failure_analysis.ipynb` | Analyse des erreurs du meilleur modèle |

### Exécuter un notebook de bout en bout

Dans Jupyter : **Run** → **Restart Kernel and Run All Cells**.

Les sorties (figures + CSV) atterrissent dans `notebooks/outputs/<NN_nom>/`.

> Convention : la plupart des notebooks ont un flag `RUN_INLINE = False` qui désactive l'entraînement long quand on ouvre le notebook (sinon ça bloquerait la lecture). Mettre `RUN_INLINE = True` pour entraîner réellement, **ou** utiliser le CLI dans un terminal séparé puis relire les checkpoints depuis le notebook.

---

## 5. Lancer la cross-validation comparative

```powershell
# Smoke test rapide (~5 minutes)
.venv\Scripts\python scripts/compare_algos.py --k 5 --seed 42 --train-limit 200

# Run réel sur le dataset complet (long en pur Python)
.venv\Scripts\python scripts/compare_algos.py --k 5 --seed 42 --output report/cv_results.json
```

Produit `report/cv_results.json` avec mean ± std sur 5 folds pour chaque approche.

Ouvrir ensuite le **notebook 07** pour la visualisation (barres groupées + boxplots) ou le **notebook 08** pour le tableau comparatif final.

---

## 6. Générer le rapport HTML final

Une fois les notebooks 01-09 exécutés au moins une fois (figures sauvegardées dans `notebooks/outputs/`), assemble le rapport :

```powershell
.venv\Scripts\python scripts/generate_report.py --output docs/REPORT.html
```

Ouvre `docs/REPORT.html` dans n'importe quel navigateur — pas besoin de serveur. Le rapport est autoportant (CSS inline) et peut être partagé tel quel.

Pour ne pas re-exécuter les notebooks à la conversion (si ils sont déjà à jour) :

```powershell
.venv\Scripts\python scripts/generate_report.py --no-execute
```

---

## 7. Lancer les tests

### Tous les tests

```powershell
.venv\Scripts\python -m pytest tests/ -v
```

Suite actuelle : ~67 tests, ~30 secondes.

### Par module

```powershell
.venv\Scripts\python -m pytest tests/test_metrics.py -v
.venv\Scripts\python -m pytest tests/test_loader.py -v
.venv\Scripts\python -m pytest tests/test_persistence.py -v
.venv\Scripts\python -m pytest tests/test_gradients.py -v       # gradient check CNN
.venv\Scripts\python -m pytest tests/test_hierarchical.py -v
```

### Sans les warnings (cosmétique)

```powershell
.venv\Scripts\python -m pytest tests/ -q --disable-warnings
```

### Sur un test spécifique

```powershell
.venv\Scripts\python -m pytest tests/test_metrics.py::TestROC::test_perfect_separator_auc_one -v
```

---

## 8. Workflow type

### Cas A — « Je veux entraîner et évaluer un nouveau CNN »

```powershell
# 1. Setup (une seule fois)
py -m venv .venv
.venv\Scripts\pip install -r apps/api/requirements.txt

# 2. Vérifier que le dataset est là
Get-ChildItem data\chest_xray

# 3. Smoke test (vérifier que tout marche)
.venv\Scripts\python scripts/train_cnn.py --train-limit 50 --epochs 1 --backend python --output checkpoints/cnn/smoke

# 4. Run réel
.venv\Scripts\python scripts/train_cnn.py --epochs 30 --batch-size 16 --lr 0.001 --augment --balance oversample --output checkpoints/cnn/run_v1

# 5. Évaluer
.venv\Scripts\python -c "
import sys; sys.path.insert(0, '.')
from src.persistence import load_model_unified
from src.dataset.loader import PneumoniaDataset
from src.metrics import format_classification_report
m = load_model_unified('checkpoints/cnn/run_v1.json')
ds = PneumoniaDataset(root='data/chest_xray/test', image_size=64, output_format='tensor3d')
X, y = ds.load()
print(format_classification_report(m.evaluate(X, y)))
"
```

### Cas B — « Je veux comparer LR / MLP / CNN sur les mêmes folds »

```powershell
# 1. Lancer la cross-validation (long)
.venv\Scripts\python scripts/compare_algos.py --k 5 --output report/cv_results.json

# 2. Ouvrir le notebook 08 pour voir le tableau final
.venv\Scripts\jupyter lab notebooks/08_final_comparison.ipynb
```

### Cas C — « Je veux contribuer une fonctionnalité »

Voir [`CONTRIBUTING.md`](./CONTRIBUTING.md). Résumé :

```powershell
# 1. Mettre à jour le tronc
git checkout develop
git pull

# 2. Créer une branche thématique
git checkout -b feat/ma-fonctionnalite

# 3. Coder, tester
.venv\Scripts\python -m pytest tests/ -q

# 4. Commit (messages en français, descriptifs)
git add .
git commit -m "feat(...): ..."

# 5. Push + ouvrir PR vers develop
git push -u origin feat/ma-fonctionnalite
gh pr create --base develop
```

---

## 9. Astuces et raccourcis

### Aliases utiles à mettre dans ton profil PowerShell

```powershell
# Active le venv pour la session
function venv { .\.venv\Scripts\Activate.ps1 }

# Lance le dashboard
function dash { npm run dev }

# Lance Jupyter
function nb { .venv\Scripts\jupyter lab notebooks }

# Lance les tests
function tt { .venv\Scripts\python -m pytest tests/ -q --disable-warnings }
```

### Sortir d'un état git bizarre

```powershell
# Discarder les modifs locales (ATTENTION : irréversible)
git restore .

# Annuler le dernier commit local (garde les changements en working tree)
git reset --soft HEAD~1

# Voir d'où vient une ligne dans un fichier
git blame <fichier>
```

### Déboguer un training qui ne converge pas

1. Vérifier la loss : si elle reste à ~0.69 (= ln 2), le réseau ne sort pas du random
2. Tester avec `--lr 0.01` (plus haut) ou `--lr 0.0005` (plus bas)
3. Activer `--augment` et/ou `--balance oversample`
4. Vérifier la matrice de confusion : si tout va dans une seule classe, déséquilibre non géré
5. Vérifier les filtres conv (heatmap dans `network-visualizer.tsx` ou notebook 05) — si bruit aléatoire, le réseau n'a pas appris
