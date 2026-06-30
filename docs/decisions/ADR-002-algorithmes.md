# ADR-002 — 5 algorithmes : LR, MLP, CNN, cascade, SOM

## Statut

Accepté.

## Contexte

Le sujet demande d'explorer et de comparer plusieurs méthodes de
classification sur les radios `chest_xray`, avec une gradation de complexité
plutôt qu'un unique modèle posé d'emblée. Le problème n'est pas « classer des
images » mais **dépister une pathologie** : le coût d'erreur est asymétrique
(un faux négatif PNEUMONIA est plus grave qu'un faux positif) et le split
d'entraînement est déséquilibré (~74 % PNEUMONIA). La métrique de sélection
est donc le **rappel PNEUMONIA** d'abord, l'**AUC** ensuite, pas l'accuracy
brute (voir `docs/METRICS.md` et `docs/PERTINENCE.md`). La contrainte
from-scratch (numpy, sans PyTorch/TensorFlow/scikit-learn pour les modèles)
fixe le plafond de complexité raisonnablement implémentable à la main.

## Décision

Implémenter et comparer cinq algorithmes, chacun un palier de complexité :

1. **Régression Logistique** (`src/models/baseline.py`) — référence/plancher
   interprétable. Gradient fermé `(ŷ − y)·x`, poids visualisables en image
   64×64. Tout modèle plus complexe doit la battre, sinon sa complexité n'est
   pas justifiée.
2. **MLP** (`src/models/mlp.py`) — apport de la non-linéarité (sigmoïde vs
   ReLU), variante PCA en amont (`src/dataset/pca.py`, 4096 → 100).
3. **CNN** (façade `src/models/cnn/`, backends `cnn/core/` et `cnn/numba/`) —
   exploite la structure 2D et l'invariance par translation. **Modèle de
   production retenu.**
4. **Cascade hiérarchique** (`src/models/hierarchical.py`) — deux binaires en
   série NORMAL→VIRUS/BACTERIA pour la tâche 3-classes (bonus virus vs
   bactérie), décomposition probabiliste exacte (les trois classes somment à 1).
5. **SOM** (`src/models/som.py`, CLI `scripts/train_som.py`) — bonus non
   supervisé, contrôle de séparabilité du dataset.

**Règle de progression :** chaque palier doit battre le précédent ; la
sélection se fait sur le rappel PNEUMONIA puis l'AUC (notebook
`notebooks/08_final_comparison.ipynb`).

## Conséquences

- La comparaison des cinq modèles est committée et reproductible (notebooks
  `03` à `06`, `08`, synthèse `docs/ALGORITHMS.md` et `docs/PERTINENCE.md`).
- Le **CNN est le modèle final** ; LR et MLP restent au dossier comme preuve
  du gain de complexité, la cascade traite le 3-classes (à confirmer par la
  comparaison cascade vs CNN flat `output_size=3`, notebook 06), le SOM
  éclaire la structure du dataset sans entrer dans le choix de production.
- Coût assumé : maintenir cinq implémentations from-scratch et leurs
  checkpoints (`checkpoints/baseline/`, `checkpoints/mlp/`, etc.).
- Le backend `cnn/numba/` (CUDA) est nécessaire pour rendre l'entraînement
  CNN praticable (Python pur = heures/époque).

## Alternatives considérées

- **SVM linéaire** — frontière de même nature que la LR, mais sans la lecture
  probabiliste de la sigmoïde ni le gradient fermé qui rend la LR
  implémentable en quelques lignes. Gain nul pour un coût supérieur. Écarté.
- **Random Forest / Gradient Boosting** sur pixels aplatis — robustes au
  déséquilibre mais aveugles à la structure spatiale, et hors périmètre
  from-scratch raisonnable (un GBM correct à la main coûte plus qu'un MLP).
  Écartés.
- **Transfer learning (ResNet/VGG pré-entraînés)** — état de l'art en
  pratique, mais interdit par la contrainte from-scratch et contraire à
  l'objectif pédagogique (comprendre la rétropropagation conv). Écarté par
  contrainte, pas par performance.
- **CNN softmax 3-classes « à plat »** — conservé comme comparaison du
  3-classes (notebook 06) plutôt qu'écarté : le choix cascade-vs-plat doit
  être tranché par les chiffres, pas a priori.
