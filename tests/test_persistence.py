"""Tests de sauvegarde / chargement pour les 3 algos.

À compléter dans EPIC 2 / EPIC 3. Cas à couvrir :
- LR : train → save → reload → re-evaluate → score identique
- MLP : idem
- CNN : idem (sur petit modèle MNIST en mode rapide)
- Vérifier que ``format_version: 2`` est bien produit par tous
"""

import pytest


@pytest.mark.skip(reason="src.persistence pas encore implémenté — voir EPIC 2/3")
def test_persistence_placeholder():
    pass
