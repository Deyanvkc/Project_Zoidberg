"""Forwarder vers l'implémentation CNN actuelle (à la racine ``cnn/``).

EPIC 2 migrera physiquement le contenu de ``cnn/core/`` et ``cnn/numba/``
sous ce package. En attendant, on importe depuis l'emplacement legacy.

Usage :

    from src.models.cnn import build_cnn   # une fois le forwarder peuplé

Pour l'instant, importez directement depuis ``cnn.core`` ou ``cnn.numba``
comme avant — rien n'a été déplacé physiquement.
"""
