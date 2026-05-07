"""Forwarder vers l'implémentation CNN actuelle (à la racine ``cnn/``).

Plus tard, le contenu de ``cnn/core/`` et ``cnn/numba/`` sera physiquement
déplacé sous ce package. En attendant, on importe depuis l'emplacement legacy.

Usage cible :

    from src.models.cnn import build_cnn   # une fois le forwarder peuplé

Pour l'instant, importer directement depuis ``cnn.core`` ou ``cnn.numba``
comme avant — rien n'a été déplacé physiquement.
"""
