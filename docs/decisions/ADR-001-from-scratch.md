# ADR-001 — From-scratch (pas de PyTorch / TensorFlow)

## Statut

Accepté.

## Contexte

Le sujet Epitech impose une implémentation **sans bibliothèque d'apprentissage
de haut niveau**. Cette contrainte rejoint l'objectif pédagogique du projet :
comprendre et coder soi-même la rétropropagation, les activations, le pooling et
la descente de gradient, plutôt que de les déléguer à un framework opaque.

Le projet compare plusieurs algorithmes de classification sur le dataset Chest
X-Ray Pneumonia : régression logistique (`src/models/baseline.py`), MLP
(`src/models/mlp.py`), CNN (façade `src/models/cnn/`, backends `cnn/core/` en
numpy et `cnn/numba/` en CUDA), cascade hiérarchique
(`src/models/hierarchical.py`) et SOM (`src/models/som.py`). Tous doivent
partager la même base mathématique maison, sous peine d'incohérence entre les
modèles comparés.

Le raisonnement détaillé par algorithme est tenu dans `docs/PERTINENCE.md`
(section « Décisions transverses ») ; le présent ADR fige la décision de cadre.

## Décision

Tout est implémenté **from-scratch en numpy**. La pile mathématique (produit
matriciel, sigmoïde, ReLU, softmax stabilisé, gradients) est écrite à la main
dans `src/` et `cnn/`. Aucune dépendance d'apprentissage de haut niveau n'est
utilisée pour les modèles eux-mêmes.

La seule entorse autorisée concerne les **tests** : scikit-learn peut servir
d'**oracle de référence optionnel** dans `tests/test_metrics.py`, uniquement
pour valider nos métriques maison (accuracy, rappel, F1, ROC-AUC), jamais pour
entraîner ou inférer un modèle de production.

## Conséquences

- **Optimisation volontairement minimale** : SGD simple, sans momentum, sans
  Adam, sans dropout ni L2. La régularisation passe par l'augmentation de
  données et l'early stopping (cf. `src/models/cnn/`).
- **Performance brute sacrifiée à la maîtrise du mécanisme** : on assume un
  plafond de précision plus bas qu'un framework optimisé, en échange d'une
  compréhension complète du gradient.
- **Le transfer learning est interdit de fait** : charger des poids ResNet/VGG
  pré-entraînés est impossible sans framework. Cette exclusion est une
  **conséquence de la contrainte, pas un verdict de performance** — le transfer
  learning resterait l'état de l'art en pratique (voir `docs/PERTINENCE.md` §3).
- **Coût en calcul** : les convolutions en Python pur sont impraticables, d'où
  le backend CUDA `cnn/numba/` (décision tracée séparément dans
  `docs/PERFORMANCE.md`).
- **Cohérence pédagogique** : les notebooks `notebooks/` peuvent dérouler chaque
  étape de calcul, ce qui serait masqué par un `model.fit()`.

## Alternatives considérées

- **PyTorch / TensorFlow** — écartés par la contrainte de sujet, et
  contre-productifs pédagogiquement : l'autograd masque précisément ce que le
  projet veut faire comprendre. La rétropropagation deviendrait une boîte noire.
- **scikit-learn pour les modèles** — même raison. Toléré uniquement comme
  oracle de test dans `tests/test_metrics.py`, pas comme estimateur.
- **CuPy / JAX** comme accélérateurs — auraient impliqué de réécrire
  l'algorithme dans une API tierce ; Numba `@cuda.jit` accélère le même code
  numpy sans le réécrire (voir `docs/PERFORMANCE.md`).
