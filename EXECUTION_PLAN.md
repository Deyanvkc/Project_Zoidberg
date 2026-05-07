# Plan d'exécution — T-DEV-810 Zoidberg 2.0

> Plan structuré par EPICs, depuis l'unification du dépôt jusqu'à la soutenance.
> Pour le détail technique des modules existants, voir [`RECAP.md`](./RECAP.md).
> Pour la roadmap technique des chantiers ML, voir [`ROADMAP.md`](./ROADMAP.md).
> Pour ce qui est fait / reste à faire en checklist, voir [`DONE.md`](./DONE.md) et [`TODO.md`](./TODO.md).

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
├── RECAP.md / DONE.md / TODO.md / ROADMAP.md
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

À détailler. Voir [`ROADMAP.md`](./ROADMAP.md) § Étape 1.

## EPIC 2 — Pipeline data unifié + format de sauvegarde unifié 🔴

À détailler. Voir [`TODO.md`](./TODO.md) § Pipeline data unifié.

## EPIC 3 — Métriques médicales unifiées 🔴

À détailler. Voir [`ROADMAP.md`](./ROADMAP.md) § Étape 2.

## EPIC 4 — Modèles hiérarchiques (NORMAL → VIRUS/BACTERIE) 🟢

À détailler. Voir bonus 3 classes dans [`TODO.md`](./TODO.md).

## EPIC 5 — Améliorations MLP (ReLU, PCA, mini-batch) 🟡

À détailler. Voir [`ROADMAP.md`](./ROADMAP.md) § Étape 5.

## EPIC 6 — K-Fold + comparaison rigoureuse 🔴

À détailler. Voir [`ROADMAP.md`](./ROADMAP.md) § Étape 3.

## EPIC 7 — Notebooks pédagogiques 🟡

À détailler. Voir `notebooks/README.md`.

## EPIC 8 — Documentation finale (ADRs, model cards, INSTALL) 🟡

À détailler. Voir [`TODO.md`](./TODO.md) § Documentation.

## EPIC 9 — Rapport HTML + analyse d'échecs + soutenance 🟢

À détailler. Voir [`TODO.md`](./TODO.md) § Documentation pour la soutenance.
