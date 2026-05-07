"""Tests de sauvegarde / chargement pour les 3 algos.

À compléter quand ``src.persistence`` sera implémenté. Cas à couvrir :
- LR : train → save → reload → re-evaluate → score identique
- MLP : idem
- CNN : idem (sur petit modèle MNIST en mode rapide)
- Vérifier que ``format_version: 2`` est bien produit par tous
"""

import pytest


@pytest.mark.skip(reason="src.persistence pas encore implémenté")
def test_persistence_placeholder():
    pass
