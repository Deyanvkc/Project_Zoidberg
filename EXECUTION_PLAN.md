# Plan d'exécution — Zoidberg 2.0

> Ordre d'attaque des chantiers, depuis l'unification du dépôt jusqu'à la
> soutenance. Pour le détail technique, voir les notebooks dans
> [`notebooks/`](./notebooks/) et la documentation dans [`docs/`](./docs/).

---

## Phase 0 — Unification du dépôt ✅

### Audit des branches existantes

| Branche | Contenu de référence à garder | Action |
|---|---|---|
| `main` | Squelette initial | 🗄️ Archivée via tag |
| `mlp_and_baseline` | Code LR + MLP combinés | 🗄️ Archivée via tag (la plus récente côté LR + MLP) |
| `mlp/training_pneumonia` | MLP POO + résultats 82 % | 🗄️ Archivée via tag |
| `cnn/architecture_setup` | Étape historique | 🗄️ Archivée via tag |
| `cnn/numba` | Étape historique | 🗄️ Archivée via tag |
| `cnn/training_pneumonia` | Étape historique | 🗄️ Archivée via tag |
| `cnn/training_dashboard` (HEAD précédent) | Tout le CNN + dashboard | 🟢 Base du tronc |
| `baseline/training_pneumonia` | LR POO + résultats 73 % | 🗄️ Archivée via tag |

### Tronc unifié

Branche cible : `integration/unified` (créée depuis `cnn/training_dashboard`).

Tags d'archivage poussés sur `origin` :
- `archive/main-scaffold`
- `archive/cnn-arch-setup`
- `archive/cnn-numba`
- `archive/cnn-training-pneumonia-v1`
- `archive/mlp-training-pneumonia`
- `archive/baseline-training-pneumonia`
- `archive/mlp-and-baseline`

### Restructuration du dépôt

Structure cible mise en place :

```
zoidberg-2.0/
├── README.md                          # quickstart projet
├── EXECUTION_PLAN.md                  # ce fichier
├── ARCHITECTURE.md                    # design du dashboard
├── docs/
│   ├── DATASET.md                     # à compléter (analyse exploratoire)
│   ├── ALGORITHMS.md                  # à compléter (vue pédagogique des 3 algos)
│   └── decisions/                     # ADRs
├── notebooks/                         # 9 notebooks à produire
├── src/                               # cœur du code réutilisable
│   ├── dataset/
│   │   ├── loader.py                  # à implémenter (loader unifié)
│   │   ├── augmentation.py            # à implémenter
│   │   ├── balancing.py               # à implémenter
│   │   ├── splits.py                  # à implémenter
│   │   ├── _legacy_data_loader.py     # déplacé de conception/utils/
│   │   └── _legacy_image_processor.py # déplacé de conception/utils/
│   ├── models/
│   │   ├── baseline.py                # déplacé de conception/baseline_fs/
│   │   ├── mlp.py                     # déplacé de conception/mlp_fs/
│   │   ├── cnn/                       # forwarder vers cnn/ racine
│   │   └── hierarchical.py            # à implémenter
│   ├── _legacy/                       # math_utils.py, model_manager.py
│   ├── metrics.py                     # à implémenter
│   ├── cross_validation.py            # à implémenter
│   ├── persistence.py                 # à implémenter (format unifié)
│   └── viz.py                         # à implémenter
├── apps/
│   ├── api/                           # FastAPI (déjà existant)
│   └── web/                           # React (déjà existant)
├── scripts/
│   ├── download_dataset.py            # à implémenter
│   ├── train_baseline.py              # à implémenter
│   ├── train_mlp.py                   # à implémenter
│   ├── train_cnn.py                   # à implémenter
│   ├── compare_algos.py               # à implémenter
│   └── generate_report.py             # à implémenter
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

### Convention de branches

Tout nouveau travail part de `integration/unified` et y revient via PR :

| Préfixe | Usage | Exemple |
|---|---|---|
| `feat/` | Nouvelle fonctionnalité | `feat/eda-notebook` |
| `fix/` | Correction de bug | `fix/mlp-relu-divergence` |
| `chore/` | Hygiène, refactor non-fonctionnel | `chore/restructure-src` |
| `docs/` | Documentation pure | `docs/algorithms-md` |
| `experiment/` | Expérimentation jetable | `experiment/pca-100-components` |

**Règle d'or** : une branche = un chantier ou une sous-tâche. Pas de branches qui vivent 3 semaines.

---

## Phase 1 — Brancher le CNN sur `chest_Xray` 🔴 BLOQUANT

C'est le chantier qui débloque tout le reste : tant que le CNN n'a pas vu une
seule radiographie, on ne peut pas le comparer aux deux autres algos.

À faire :
- `train_pneumonia.py` calqué sur `train_mnist.py` (lecture Pillow au lieu d'IDX, tenseurs `(1, 64, 64)`)
- Adapter l'archi CNN pour 64×64 (typiquement une couche conv/pool en plus)
- Bascule en `ProblemType.BINARY` (ou `MULTI_CLASS` pour le bonus 3 classes)
- Câbler le dashboard : sélecteur de dataset dans le formulaire training

Livrables : `scripts/train_cnn.py`, `notebooks/01_eda_pneumonia.ipynb`,
`docs/DATASET.md` complété.

---

## Phase 2 — Pipeline data unifié + format de sauvegarde unifié 🔴

Une fois le CNN sur pneumonie, factoriser les loaders dupliqués entre
baseline / MLP / CNN dans un seul module configurable. Pareil pour la
sérialisation : un seul format JSON `format_version: 2` partagé.

À faire :
- `src/dataset/loader.py` qui remplace `_legacy_data_loader.py` et `_legacy_image_processor.py`
- `src/persistence.py` qui remplace `_legacy/model_manager.py` et `model_io.py`
- Migrer `cnn/` sous `src/models/cnn/`
- Bug Pillow à fixer en passant : `img.get_flattened_data()` n'est pas standard, utiliser `img.getdata()`

---

## Phase 3 — Métriques médicales 🔴

L'accuracy seule est trompeuse sur un dataset déséquilibré comme pneumonie.
Il faut **Recall, F1, ROC-AUC, matrice de confusion** pour évaluer correctement.

À faire :
- `src/metrics.py` from-scratch (cohérent avec la contrainte projet) : `confusion_matrix`, `precision_recall_f1`, `roc_auc`, `classification_report`
- Brancher dans les testers des 3 algos
- Étendre l'API du dashboard (`apps/api/services/`) pour exposer ces métriques
- Afficher dans le frontend (tableau + matrice de confusion)

---

## Phase 4 — Validation croisée 🔴

Un seul split train/test fige le score à un échantillon donné. Sur un dataset
de taille modeste, c'est trompeur. K-Fold stratifiée → score moyenné robuste.

À faire :
- `src/cross_validation.py` avec K-Fold stratifié + `run_cv()`
- `scripts/compare_algos.py` qui produit le tableau comparatif final
- `notebooks/07_cross_validation.ipynb` + `notebooks/08_final_comparison.ipynb`

> ⚠️ Le CNN est lent — sur 5-fold avec ~5000 images, compter 5–10h GPU. Premier run en `epoch_limit=500` pour valider, full run en overnight.

---

## Phase 5 — Améliorations MLP 🟡

Trois améliorations rapides à gros gain :
- ReLU sur la couche cachée (au lieu de sigmoid → évite la saturation des gradients)
- PCA en amont (4096 → ~100 features → drastiquement moins de surapprentissage)
- Mini-batch (au lieu de SGD pur, lisse les updates)

Refactor `src/models/mlp.py` + nouveau module `src/dataset/pca.py`.

---

## Phase 6 — Bonus 3 classes (NORMAL / VIRUS / BACTERIE) 🟢

Le sous-dossier `data/chest_Xray/train/PNEUMONIA/` contient des fichiers
nommés `*_virus_*.jpeg` et `*_bacteria_*.jpeg`. Détecter via regex,
basculer en `ProblemType.MULTI_CLASS` softmax 3 sorties.

Possible aussi : classifieur **hiérarchique** (`src/models/hierarchical.py`),
étage 1 NORMAL vs PNEUMONIA puis étage 2 VIRUS vs BACTERIA conditionnel.

---

## Phase 7 — Notebooks pédagogiques 🟡

9 notebooks (voir `notebooks/README.md`) qui orchestrent depuis `src/` et
documentent chaque algo de bout en bout. C'est le **livrable principal**
côté ML pour la soutenance.

Convention : les notebooks importent depuis `src/`, ne redéfinissent rien.

---

## Phase 8 — Documentation finale 🟡

- `INSTALL.md` détaillé (Python, Node, CUDA, dataset, premier run)
- ADRs dans `docs/decisions/` (les décisions structurantes du projet)
- Fiches techniques par modèle (`docs/MODEL_CARDS.md`)
- Tour guidé du code (`docs/CODE_TOUR.md`)
- Mise à jour finale du `README.md`

---

## Phase 9 — Soutenance 🟢

- `scripts/generate_report.py` qui agrège les notebooks en `docs/REPORT.html`
- `notebooks/09_failure_analysis.ipynb` : où le meilleur modèle se trompe
- Slides + screencast court pour la démo
- `docs/DEMO.md` avec les commandes à taper en live et les questions probables du jury
