"""Tests unitaires pour ``src.metrics``.

À compléter dans EPIC 6. Cas à couvrir :
- ``accuracy`` sur cas trivial
- ``confusion_matrix`` avec dataset équilibré et déséquilibré
- ``precision_recall_f1`` sur cas connu (vérifier vs sklearn manuellement)
- ``roc_auc`` : AUC = 1.0 pour séparateur parfait, AUC = 0.5 pour aléatoire
- ``classification_report`` retourne tous les champs attendus
"""

import pytest


@pytest.mark.skip(reason="src.metrics pas encore implémenté — voir EPIC 6")
def test_metrics_placeholder():
    pass
