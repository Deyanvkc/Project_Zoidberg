"""Wrapper CLI pour entraîner le CNN sur chest_Xray.

À implémenter dans EPIC 1 (chemin critique — c'est le portage MNIST → pneumonie).
Usage cible :

    python scripts/train_cnn.py \\
        --backend numba --epochs 20 --batch 8 --lr 0.01 \\
        --output checkpoints/cnn/model.json

Délègue à ``src.models.cnn`` (forwarder vers ``cnn/`` racine).
"""

raise NotImplementedError("train_cnn CLI — à implémenter dans EPIC 1")
