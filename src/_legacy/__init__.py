"""Modules legacy en attente de refactor.

Contenu hérité de ``conception/utils/``, conservé ici parce qu'il est encore
**utilisé par du code vivant** :

- ``math_utils`` est importé par ``src/models/mlp.py`` et
  ``apps/api/services/legacy_models.py``.

À terme, ``math_utils`` sera fusionné dans ``src/models/`` ou ``src/metrics.py``.

(``model_manager`` a été déplacé sous ``archive/conception/`` : il n'était utilisé
que par les scripts archivés.)
"""
