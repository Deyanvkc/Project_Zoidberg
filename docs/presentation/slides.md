---
title: "Détection de pneumonie sur radiographies"
subtitle: "T-DEV-810 Zoidberg 2.0 — approches from-scratch"
author: "Équipe Zoidberg"
date: "Soutenance"
---

## Le problème

- **Pneumonie** : diagnostic en grande partie sur radiographie thoracique.
- **But** : un classifieur automatique pour pré-screening et hiérarchisation.
- **Contrainte projet** : tout *from-scratch*, sans framework de deep learning.
- **Coût asymétrique** : un faux négatif (pneumonie ratée) >> un faux positif.

## Le dataset

| Split | NORMAL | PNEUMONIA | Total |
|---|---|---|---|
| train | 1 341 | 3 875 | 5 216 |
| test | 234 | 390 | 624 |
| val | 8 | 8 | 16 |

- **Déséquilibre 74 % PNEUMONIA** → la *majority baseline* fait déjà 74 %.
- `val/` officiel inutilisable (16 images) → split stratifié sur `train/`.

## Ce qu'on a regardé (EDA)

![Inventaire par classe et split](../../notebooks/outputs/01_eda_pneumonia/inventory_bar.png)

- Résolutions très variables, médiane ≫ 64×64.
- Risque d'**artefacts** (marqueurs R/L) → le modèle pourrait tricher.

## Données = citoyen de première classe

- **Augmentation justifiée médicalement** : rotation, zoom, brightness,
  contraste, blur, bruit photonique.
- **Interdit** : miroir horizontal/vertical (inverse l'asymétrie cardiaque).
- **Balancing** : oversample sur le train uniquement.

![Pipeline d'augmentation](../../notebooks/outputs/02_data_augmentation/pipeline_16_variations.png)

## Approches comparées

- **Régression logistique** — baseline linéaire (borne basse).
- **MLP** — 1 couche cachée, sigmoid/ReLU.
- **CNN** — Conv→ReLU→MaxPool ×3 + FC.
- **CNN 3-classes plat** vs **cascade hiérarchique** (NORMAL/PNEUMONIA → VIRUS/BACTERIA).
- **SOM** — clustering non supervisé (exploration).

## SOM : structure non supervisée

![SOM 12×12](../../notebooks/outputs/10_som_clustering/som_summary.png)

- **NORMAL** se sépare nettement de **PNEUMONIA**.
- **VIRUS / BACTERIA** se mélangent → le sous-typage est la tâche difficile.

## Le bon modèle : robustesse spatiale

![Invariance du CNN à la translation](../../notebooks/outputs/11_spatial_robustness/input_vs_output.png)

- On translate l'image : l'**entrée** change jusqu'à ~60 % (norme L2)…
- …mais la **sortie CNN** bouge à peine (~0.03) : conv + pooling = invariance.
- Reconnaître le motif **quelle que soit sa position** (issue #9).

## Mesurer juste, pas seulement l'accuracy

- Accuracy trompeuse sur données déséquilibrées (74 % « gratuits »).
- **Recall PNEUMONIA** d'abord (coût des faux négatifs).
- **ROC-AUC** : seuil-indépendant et prévalence-indépendant.
- Métriques *from-scratch*, validées vs scikit-learn.

## Le compromis précision / coût

![Benchmark de vitesse](../../notebooks/outputs/12_speed_benchmark/benchmark_summary.png)

- CNN ~1 000× plus lent par image que la LR → backend Numba/CUDA optionnel.

## Résultats

| Approche | Accuracy | Recall PNEU | AUC | Coût |
|---|---|---|---|---|
| LR | ~73 % | moyen | moyen | très faible |
| MLP | ~82 % | bon | bon | faible |
| CNN | le + élevé | le meilleur | le meilleur | élevé |
| Cascade | — | sous-typage | — | élevé |

*Chiffres exacts : K-Fold 5 plis, notebook 08.*

## Conclusion

- Pipeline complet *from-scratch* : data, modèles, métriques, CV, dashboard.
- **CNN = bon outil pour des images** ; LR = baseline pédagogique.
- Rapport HTML autoportant : `docs/REPORT.html`.
- **Pistes** : Numba stable, dataset adulte externe, ensembling, transfer learning.

## Questions

Merci. — Démo dashboard + notebooks 01–12 disponibles.
