"""Tests du loader unifié ``src.dataset.loader``.

À compléter quand le loader sera implémenté. Cas à couvrir :
- Chargement en mode ``flat``  (vecteur 1D pour LR/MLP)
- Chargement en mode ``tensor3d``  (1, H, W) pour CNN
- ``image_size`` paramétrable (32, 64, 128)
- ``n_classes=2`` (binaire) et ``n_classes=3`` (NORMAL/VIRUS/BACTERIE)
- ``augment=False`` par défaut (déterministe)
- Gestion des fichiers cachés / non-image dans le dataset
"""

import pytest


@pytest.mark.skip(reason="src.dataset.loader pas encore implémenté")
def test_loader_placeholder():
    pass
