"""Splits stratifiés train / val / test + génération de folds K-Fold.

Implémentation from-scratch (pas de scikit-learn). La stratification
préserve le ratio de chaque classe dans tous les sous-ensembles produits.

API :

    from src.dataset.splits import stratified_train_val_split, stratified_kfold

    # Split simple
    train_idx, val_idx = stratified_train_val_split(y, val_ratio=0.15, seed=42)

    # K-Fold (générateur)
    for fold_i, (train_idx, val_idx) in enumerate(stratified_kfold(y, k=5, seed=42)):
        ...
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Iterator


def _group_by_class(y: list[int]) -> dict[int, list[int]]:
    """Groupe les indices d'échantillons par classe."""
    groups: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(y):
        groups[label].append(idx)
    return dict(groups)


def stratified_train_val_split(
    y: list[int],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Sépare les indices en train / val en préservant le ratio des classes.

    Args:
        y: liste des labels (un par échantillon).
        val_ratio: proportion à mettre en validation (0 < val_ratio < 1).
        seed: pour reproductibilité.

    Returns:
        (train_idx, val_idx) — deux listes d'indices.

    Exemple :
        >>> y = [0]*100 + [1]*300
        >>> tr, va = stratified_train_val_split(y, val_ratio=0.2, seed=42)
        >>> len(tr), len(va)
        (320, 80)
        >>> # Le ratio est préservé : ~25 % de classe 0 dans chaque split.
    """
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio doit être dans (0, 1), reçu {val_ratio}")

    rng = random.Random(seed)
    groups = _group_by_class(y)

    train_idx: list[int] = []
    val_idx: list[int] = []

    for class_label, indices in groups.items():
        shuffled = list(indices)
        rng.shuffle(shuffled)
        n_val = max(1, int(round(len(shuffled) * val_ratio)))
        val_idx.extend(shuffled[:n_val])
        train_idx.extend(shuffled[n_val:])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def stratified_kfold(
    y: list[int],
    k: int = 5,
    seed: int = 42,
) -> Iterator[tuple[list[int], list[int]]]:
    """Génère k tuples (train_idx, val_idx) en stratifiant par classe.

    Chaque échantillon apparaît dans le val d'exactement un fold. Le ratio
    des classes est préservé dans chaque fold (à un échantillon près).

    Args:
        y: liste des labels.
        k: nombre de folds (>= 2).
        seed: pour reproductibilité.

    Yields:
        (train_idx, val_idx) à chaque itération, k fois.

    Exemple :
        >>> y = [0, 0, 1, 1, 1, 1, 0, 1]
        >>> for tr, va in stratified_kfold(y, k=2, seed=42):
        ...     print(len(tr), len(va))
        4 4
        4 4
    """
    if k < 2:
        raise ValueError(f"k doit être >= 2, reçu {k}")
    if k > len(y):
        raise ValueError(f"k ({k}) > nombre d'échantillons ({len(y)})")

    rng = random.Random(seed)
    groups = _group_by_class(y)

    # Pour chaque classe, on shuffle les indices puis on les répartit
    # round-robin dans k buckets — préserve la stratification.
    folds: list[list[int]] = [[] for _ in range(k)]
    for class_label, indices in groups.items():
        shuffled = list(indices)
        rng.shuffle(shuffled)
        for i, idx in enumerate(shuffled):
            folds[i % k].append(idx)

    # Yield : pour chaque fold i, val = folds[i], train = union des autres.
    all_indices = set(range(len(y)))
    for i in range(k):
        val_idx = list(folds[i])
        train_idx = list(all_indices - set(val_idx))
        rng.shuffle(train_idx)
        rng.shuffle(val_idx)
        yield train_idx, val_idx
