# ADR-003 — POO : le code dur dans src/, les notebooks orchestrent

## Statut

Accepté.

## Contexte

Le projet expose le même cœur d'apprentissage (régression logistique, MLP,
CNN, cascade hiérarchique, SOM) à plusieurs consommateurs : les neuf
notebooks listés dans `notebooks/README.md`, les scripts d'entraînement de
`scripts/`, le dashboard et la suite `tests/`. Si chaque notebook redéfinit
en cellules sa propre version d'un loader ou d'un modèle, le code se duplique,
diverge d'un notebook à l'autre, et devient impossible à tester
automatiquement (une cellule de notebook n'est pas une cible pytest).

Le chargement des images en est l'exemple le plus sensible : préprocessing,
mise en niveaux de gris, redimensionnement avec padding médian
(`PneumoniaDataset._load_image` dans `src/dataset/loader.py`), équilibrage
des classes et augmentations doivent être strictement identiques entre l'EDA,
chaque algorithme et le dashboard, sous peine de comparaisons faussées.

## Décision

Le code dur vit dans `src/`, sous forme de classes réutilisables ; les
notebooks importent depuis `src/` et se contentent d'orchestrer (fixer les
seeds, définir les chemins, appeler le loader, lancer l'entraînement,
afficher les métriques).

- Le chargement et le preprocessing sont centralisés dans une seule classe
  `PneumoniaDataset` (`src/dataset/loader.py`), paramétrable par
  `output_format` (`flat` pour LR/MLP, `tensor3d` pour le CNN), `label_mode`,
  `subset` et `balance_strategy`. Les trois algorithmes consomment la même
  API `load()`.
- Les modèles sont des classes : `BaselineModel`, `MLP`
  (`src/models/mlp.py`), et les couches CNN dans `cnn/core`. Elles partagent
  des conventions communes — par exemple `MLP.evaluate` reprend la signature
  de `BaselineModel.evaluate` et délègue à `src.metrics.classification_report`,
  ce qui permet un évaluateur générique partagé entre les trois algorithmes.
- La convention est inscrite dans `notebooks/README.md` : « chaque notebook
  importe depuis `src/` plutôt que de redéfinir des fonctions inline ».

## Conséquences

- Le cœur est testable par pytest sous `tests/`, indépendamment de tout
  notebook ; une régression dans le loader ou un modèle est détectée par la CI.
- Le même code est réutilisé par `scripts/`, le dashboard et les notebooks :
  une correction (ex. la dérivée ReLU de `MLP`) profite à tous les
  consommateurs sans copier-coller.
- Les notebooks restent courts et lisibles : ils racontent une démarche, pas
  une implémentation, et le jury voit l'orchestration sans le bruit.
- Contrainte acceptée : toute logique réutilisable doit être remontée dans
  `src/` avant d'être utilisée en notebook, ce qui demande un peu de
  discipline (pas de prototypage durable en cellule).

## Alternatives considérées

- **Redéfinir des fonctions inline dans chaque notebook.** Écartée : le code
  se duplique entre `03_baseline_lr.ipynb`, `04_mlp.ipynb` et
  `05_cnn.ipynb`, les versions divergent silencieusement (un preprocessing
  différent par notebook fausse `08_final_comparison.ipynb`), et rien n'est
  couvert par `tests/` puisqu'une cellule n'est pas importable.
- **Un unique module monolithique** regroupant loader et modèles dans un seul
  fichier. Écartée : couplage fort, fichier ingérable, et impossibilité
  d'isoler les responsabilités (`src/dataset/` vs `src/models/` vs `cnn/core`).
