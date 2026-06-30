# ADR-007 — Checkpoints JSON versionnés plutôt que pickle

## Statut

Accepté.

## Contexte

Le projet entraîne plusieurs familles de modèles écrits from-scratch en
numpy : régression logistique (`src/models/baseline.py`), perceptron
multicouche (`src/models/mlp.py`), réseau convolutif (`src/models/cnn`),
carte auto-organisatrice (`src/models/som.py`) et cascade hiérarchique
(`src/models/hierarchical.py`). Chacun doit pouvoir être sauvegardé après
entraînement puis rechargé pour évaluation, dans le dashboard ou dans des
scripts, parfois sur une autre machine et avec un backend différent (python
pur, numpy, numba/cupy via `src/models/cnn`).

Il faut donc un format de persistance portable, inspectable et sûr, capable de
porter à la fois les poids et les métadonnées d'entraînement, sans coupler le
fichier à une version précise des classes Python du dépôt.

## Décision

Tous les checkpoints sont écrits en JSON avec un champ de version explicite
(`format_version`, p. ex. `2` pour le CNN) ou un marqueur de type
(`model_type: "som"`). La logique est centralisée dans `src/persistence.py`,
qui expose `save_model`, `load_model`, `save_training_state`,
`load_training_state` et surtout `load_model_unified(path)`.

`load_model_unified` auto-détecte le format via `_detect_format` en
inspectant la structure JSON : `format_version == 2` + clé `layers` → CNN ;
`model_type == "som"` → SOM ; présence de `W1`/`W2` → MLP ; `W`/`B` → baseline ;
dossier contenant `cascade_meta.json` → cascade. Toutes les instances
retournées exposent `evaluate(X, y) -> dict`.

Un checkpoint d'entraînement est composé de deux fichiers : `<path>.json`
(poids et configuration des couches) et `<path>_session.json` (état de
session via `_resolve_session_path`, qui porte `training_meta`). Le module
racine `model_io.py` réexporte `src/persistence.py` pour compatibilité avec
les anciens notebooks, scripts et le dashboard.

## Conséquences

- Les fichiers de `checkpoints/baseline/`, `checkpoints/mlp/` et des autres
  modèles sont lisibles et diffables : on peut ouvrir un checkpoint dans un
  éditeur et vérifier dimensions et hyperparamètres.
- Aucun risque de désérialisation arbitraire : `json.load` ne reconstruit
  pas d'objets ni n'exécute de code, contrairement à pickle.
- Portabilité entre backends : un CNN sauvé en numba peut être rechargé en
  python pur (`load_model(path, backend=...)` via `load_backend_by_name`).
- Les couches doivent implémenter `get_config()` / `from_config()` ; sinon
  `save_model`/`load_model` lèvent une erreur explicite. Coût d'écriture
  assumé pour garantir un format stable.
- Le JSON est plus volumineux et plus lent qu'un binaire pour de gros poids ;
  acceptable à l'échelle du projet (radios chest_xray, modèles modestes).

## Alternatives considérées

- **pickle** : écarté. Faille de sécurité (exécution de code à la lecture),
  fragile aux changements de signature/chemin des classes, illisible et non
  portable entre versions de Python ou backends.
- **`.npz` (numpy)** : écarté. Binaire opaque, non diffable, sans schéma de
  métadonnées structuré (problem_type, configuration des couches, version),
  ce qui compliquerait l'auto-détection de `_detect_format`.
