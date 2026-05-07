# Plan d'exécution — T-DEV-810 Zoidberg 2.0

> Plan structuré par EPICs, depuis l'unification du dépôt jusqu'à la soutenance.
> Pour le détail technique de chaque module et chaque algorithme, voir les notebooks
> dans [`notebooks/`](./notebooks/) et la documentation dans [`docs/`](./docs/).

---

## EPIC 0 — Unification du dépôt ✅

### 0.1 Audit des branches existantes

| Branche | Contenu de référence à garder | Action |
|---|---|---|
| `main` | Squelette initial | 🗄️ Archivé via tag |
| `mlp_and_baseline` | Code LR + MLP combinés | 🗄️ Archivé via tag (le plus récent côté LR + MLP) |
| `mlp/training_pneumonia` | MLP POO + résultats 82 % | 🗄️ Archivé via tag |
| `cnn/architecture_setup` | Étape historique | 🗄️ Archivé via tag |
| `cnn/numba` | Étape historique | 🗄️ Archivé via tag |
| `cnn/training_pneumonia` | Étape historique | 🗄️ Archivé via tag |
| `cnn/training_dashboard` (HEAD précédent) | Tout le CNN + dashboard | 🟢 Base du tronc |
| `baseline/training_pneumonia` | LR POO + résultats 73 % | 🗄️ Archivé via tag |

### 0.2 Création du tronc unifié ✅

Branche cible : `integration/unified` (créée depuis `cnn/training_dashboard`).

Tags d'archivage poussés sur `origin` :
- `archive/main-scaffold`
- `archive/cnn-arch-setup`
- `archive/cnn-numba`
- `archive/cnn-training-pneumonia-v1`
- `archive/mlp-training-pneumonia`
- `archive/baseline-training-pneumonia`
- `archive/mlp-and-baseline`

### 0.3 Restructuration du dépôt sur `integration/unified` ✅

Structure cible mise en place :

```
zoidberg-2.0/
├── README.md                          # quickstart projet
├── EXECUTION_PLAN.md                  # ce fichier
├── ARCHITECTURE.md                    # design du dashboard
├── docs/
│   ├── ARCHITECTURE.md                # déjà existant
│   ├── DATASET.md                     # placeholder (EPIC 1)
│   ├── ALGORITHMS.md                  # placeholder (EPIC 7)
│   └── decisions/                     # ADRs (placeholder)
├── notebooks/                         # placeholder + index README (EPIC 1, 2, 4, 6, 7, 9)
├── src/                               # cœur du code réutilisable
│   ├── dataset/
│   │   ├── loader.py                  # stub (EPIC 1/2)
│   │   ├── augmentation.py            # stub (EPIC 2)
│   │   ├── balancing.py               # stub (EPIC 2)
│   │   ├── splits.py                  # stub (EPIC 2/6)
│   │   ├── _legacy_data_loader.py     # déplacé de conception/utils/
│   │   └── _legacy_image_processor.py # déplacé de conception/utils/
│   ├── models/
│   │   ├── baseline.py                # déplacé de conception/baseline_fs/
│   │   ├── mlp.py                     # déplacé de conception/mlp_fs/
│   │   ├── cnn/                       # forwarder vers cnn/ racine (EPIC 2)
│   │   └── hierarchical.py            # stub (EPIC 4)
│   ├── _legacy/                       # math_utils.py, model_manager.py
│   ├── metrics.py                     # stub (EPIC 6)
│   ├── cross_validation.py            # stub (EPIC 6)
│   ├── persistence.py                 # stub (EPIC 2/3)
│   └── viz.py                         # stub (EPIC 6/9)
├── apps/
│   ├── api/                           # FastAPI (déjà existant)
│   └── web/                           # React (déjà existant)
├── scripts/
│   ├── download_dataset.py            # stub (EPIC 1)
│   ├── train_baseline.py              # stub (EPIC 7)
│   ├── train_mlp.py                   # stub (EPIC 7)
│   ├── train_cnn.py                   # stub (EPIC 1)
│   ├── compare_algos.py               # stub (EPIC 6)
│   └── generate_report.py             # stub (EPIC 9)
├── tests/
│   ├── test_metrics.py                # placeholder
│   ├── test_persistence.py            # placeholder
│   ├── test_gradients.py              # placeholder
│   └── test_loader.py                 # placeholder
├── data/                              # gitignored (chest_Xray, mnist)
├── checkpoints/                       # cible des modèles entraînés futurs
│   ├── baseline/
│   ├── mlp/
│   ├── cnn/
│   └── hierarchical/
├── conception/                        # legacy — scripts d'entraînement existants
│   ├── baseline_fs/                   # trainer.py, tester.py (imports redirigés vers src/)
│   └── mlp_fs/                        # train_mlp.py, mlp_tester.py, test_mlp.py
├── cnn/                               # legacy — couches CNN (Python pur + Numba)
├── train_mnist.py                     # legacy — entrée CNN sur MNIST
├── model_io.py                        # legacy — sérialisation CNN
└── .github/
    └── pull_request_template.md
```

### 0.4 Convention de nommage des branches futures

Tout nouveau travail part de `integration/unified` et y revient via PR :

| Préfixe | Usage | Exemple |
|---|---|---|
| `feat/` | Nouvelle fonctionnalité | `feat/eda-notebook` |
| `fix/` | Correction de bug | `fix/mlp-relu-divergence` |
| `chore/` | Hygiène, refactor non-fonctionnel | `chore/restructure-src` |
| `docs/` | Documentation pure | `docs/algorithms-md` |
| `experiment/` | Expérimentation jetable | `experiment/pca-100-components` |

**Règle d'or** : une branche = un EPIC ou une sous-tâche d'EPIC. Pas de branches qui vivent 3 semaines.

### ✅ Critères d'acceptation EPIC 0

- [x] Tags `archive/*` posés sur les 7 branches obsolètes, push sur origin
- [x] Branche `integration/unified` créée et poussée
- [x] Code baseline + MLP intégré dans `integration/unified` (compile, imports OK)
- [x] Structure de dossiers cible mise en place (avec stubs)
- [x] README.md mis à jour avec la nouvelle convention de branches
- [x] PR template créé : `.github/pull_request_template.md`

**Estimation** : 0.5 jour. **Réalisé.**

---

## EPIC 1 — CNN sur le dataset pneumonie 🔴 BLOQUANT

Brancher le CNN actuellement entraîné sur MNIST sur les radiographies thoraciques.
Implique : `train_pneumonia.py` (calqué sur `train_mnist.py`), adaptation de l'archi
pour 64×64, bascule en `ProblemType.BINARY`, intégration dans le dashboard.

Livrables : `scripts/train_cnn.py`, `notebooks/01_eda_pneumonia.ipynb`,
`docs/DATASET.md` complété.

## EPIC 2 — Pipeline data unifié + format de sauvegarde unifié 🔴

Module `src/dataset/loader.py` qui remplace `_legacy_data_loader.py` et
`_legacy_image_processor.py`. Module `src/persistence.py` au format unifié
`format_version: 2` partagé par les 3 algos. Migration de `cnn/` sous
`src/models/cnn/`.

Livrables : `src/dataset/loader.py`, `src/persistence.py`, migration `cnn/`.

## EPIC 3 — Métriques médicales unifiées 🔴

Module `src/metrics.py` from-scratch avec `accuracy`, `confusion_matrix`,
`precision_recall_f1`, `roc_auc`, `classification_report`. Branchement dans
les testers des 3 algos et dans `apps/api/services/`.

Livrables : `src/metrics.py`, `tests/test_metrics.py`, mise à jour
`apps/api/schemas.py:EvaluateResponse`.

## EPIC 4 — Modèles hiérarchiques (NORMAL → VIRUS/BACTERIE) 🟢

Wrapper deux étages (`src/models/hierarchical.py`) : étage 1 binaire NORMAL vs
PNEUMONIA, étage 2 binaire VIRUS vs BACTERIA conditionnel.

Livrables : `src/models/hierarchical.py`, `notebooks/06_hierarchical_models.ipynb`.

## EPIC 5 — Améliorations MLP (ReLU, PCA, mini-batch) 🟡

Remplacer la sigmoid de la couche cachée par ReLU. PCA en amont pour réduire
de 4096 à ~100 features. Mini-batch sur LR + MLP.

Livrables : refactor `src/models/mlp.py`, `conception/utils/pca.py`.

## EPIC 6 — K-Fold + comparaison rigoureuse 🔴

`src/cross_validation.py` avec K-Fold stratifiée. `scripts/compare_algos.py`
qui produit le tableau comparatif final (Accuracy, Recall, F1, AUC ± std).

Livrables : `src/cross_validation.py`, `scripts/compare_algos.py`,
`notebooks/07_cross_validation.ipynb`, `notebooks/08_final_comparison.ipynb`.

## EPIC 7 — Notebooks pédagogiques 🟡

9 notebooks (voir `notebooks/README.md`) qui orchestrent depuis `src/` et
documentent chaque algo de bout en bout.

Livrables : `notebooks/03_baseline_lr.ipynb`, `notebooks/04_mlp.ipynb`,
`notebooks/05_cnn.ipynb`, `docs/ALGORITHMS.md` complété.

## EPIC 8 — Documentation finale (ADRs, model cards, INSTALL) 🟡

ADRs (`docs/decisions/ADR-*.md`), `INSTALL.md` détaillé, model cards par
modèle entraîné, `docs/CODE_TOUR.md` pour onboarder un nouveau venu en 15 min.

Livrables : 8 ADRs, `INSTALL.md`, `docs/MODEL_CARDS.md`, `docs/CODE_TOUR.md`.

## EPIC 9 — Rapport HTML + analyse d'échecs + soutenance 🟢

`scripts/generate_report.py` qui agrège les notebooks en `docs/REPORT.html`.
`notebooks/09_failure_analysis.ipynb` sur les erreurs du meilleur modèle.
Slides + screencast pour la soutenance.

Livrables : `docs/REPORT.html`, `notebooks/09_failure_analysis.ipynb`,
`docs/DEMO.md`.
