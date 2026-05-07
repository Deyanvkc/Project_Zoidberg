"""Sauvegarde / chargement unifiée — format_version: 2.

À implémenter dans EPIC 2/3. Doit remplacer :
- ``conception/utils/model_manager.py``  (LR + MLP, formats `{W, B}` et `{W1, B1, W2, B2}`)
- ``model_io.py`` racine                 (CNN, format `{format_version, layers: [...]}`)

L'idée : tout passe par ``get_config()`` / ``from_config()`` à la racine,
quel que soit l'algo. Permet ensuite un évaluateur générique commun
``evaluate(model_path)`` qui marche sur les 3 algos.
"""

raise NotImplementedError("persistence unifiée — à implémenter dans EPIC 2/3")
