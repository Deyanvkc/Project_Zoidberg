"""Stratégies de gestion du déséquilibre des classes.

Le dataset chest_Xray a ~74 % de PNEUMONIA dans le train set. Sans
correction, l'accuracy seule est trompeuse (un classifieur trivial
qui dit toujours « PNEUMONIA » obtient déjà 74 %).

Trois stratégies fournies, à choisir selon le contexte :

- ``oversample_minority`` : duplique aléatoirement la classe rare jusqu'à équilibre
- ``undersample_majority`` : enlève des échantillons de la classe majoritaire
- ``compute_class_weights`` : calcule des poids à appliquer dans la loss

API :

    from src.dataset.balancing import oversample_minority, compute_class_weights

    X_bal, y_bal = oversample_minority(X, y, seed=42)
    weights = compute_class_weights(y)
    # → {0: 1.94, 1: 0.67}  par exemple
"""
from __future__ import annotations

import random
from collections import Counter
from typing import Sequence, TypeVar

T = TypeVar("T")


def _log(msg: str, verbose: bool) -> None:
    if verbose:
        print(msg)


def oversample_minority(
    X: Sequence[T],
    y: Sequence[int],
    seed: int = 42,
    verbose: bool = True,
) -> tuple[list[T], list[int]]:
    """Duplique aléatoirement les classes minoritaires jusqu'à équilibre.

    Toutes les classes finissent avec la même cardinalité que la classe
    majoritaire d'origine. Les échantillons de la classe majoritaire
    sont conservés tels quels (aucune duplication ni suppression).

    Args:
        X: liste des features (ou tout itérable indexable).
        y: liste des labels (mêmes indices que X).
        seed: pour reproductibilité du tirage des duplicatas.
        verbose: si True, log les comptes avant / après.

    Returns:
        (X_balanced, y_balanced) — listes de même longueur.
    """
    if len(X) != len(y):
        raise ValueError(f"X et y de tailles différentes : {len(X)} vs {len(y)}")

    rng = random.Random(seed)
    counts = Counter(y)
    target = max(counts.values())

    if verbose:
        before = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        _log(f"[oversample] avant : {before} (target par classe = {target})", verbose)

    X_out: list[T] = []
    y_out: list[int] = []

    # Indices par classe
    by_class: dict[int, list[int]] = {}
    for idx, label in enumerate(y):
        by_class.setdefault(label, []).append(idx)

    for label, indices in by_class.items():
        # Échantillons originaux
        for idx in indices:
            X_out.append(X[idx])
            y_out.append(label)
        # Duplicatas aléatoires pour atteindre le target
        deficit = target - len(indices)
        if deficit > 0:
            for _ in range(deficit):
                idx = rng.choice(indices)
                X_out.append(X[idx])
                y_out.append(label)

    if verbose:
        after = ", ".join(f"{k}={v}" for k, v in sorted(Counter(y_out).items()))
        _log(f"[oversample] apres : {after}", verbose)

    return X_out, y_out


def undersample_majority(
    X: Sequence[T],
    y: Sequence[int],
    seed: int = 42,
    verbose: bool = True,
) -> tuple[list[T], list[int]]:
    """Supprime aléatoirement des échantillons des classes majoritaires.

    Toutes les classes finissent avec la même cardinalité que la classe
    minoritaire d'origine. Aucune duplication.

    ⚠️ Inconvénient : on perd des données utiles. Préférer ``oversample``
    si le dataset n'est pas énorme.

    Args:
        X: liste des features.
        y: liste des labels.
        seed: pour reproductibilité.
        verbose: si True, log les comptes avant / après.

    Returns:
        (X_balanced, y_balanced).
    """
    if len(X) != len(y):
        raise ValueError(f"X et y de tailles différentes : {len(X)} vs {len(y)}")

    rng = random.Random(seed)
    counts = Counter(y)
    target = min(counts.values())

    if verbose:
        before = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        _log(f"[undersample] avant : {before} (target par classe = {target})", verbose)

    by_class: dict[int, list[int]] = {}
    for idx, label in enumerate(y):
        by_class.setdefault(label, []).append(idx)

    X_out: list[T] = []
    y_out: list[int] = []
    for label, indices in by_class.items():
        kept = rng.sample(indices, target)
        for idx in kept:
            X_out.append(X[idx])
            y_out.append(label)

    if verbose:
        after = ", ".join(f"{k}={v}" for k, v in sorted(Counter(y_out).items()))
        _log(f"[undersample] apres : {after}", verbose)

    return X_out, y_out


def compute_class_weights(y: Sequence[int]) -> dict[int, float]:
    """Calcule des poids inversement proportionnels à la fréquence des classes.

    Formule classique (« balanced ») :

        w[c] = N / (n_classes * count[c])

    où ``N`` est le nombre total d'échantillons. Les poids sont normalisés
    de sorte que ``mean(w) ≈ 1``.

    À utiliser dans la BCE pondérée :

        loss = -(w[y]) * (y * log(p) + (1 - y) * log(1 - p))

    Args:
        y: liste des labels.

    Returns:
        Dict {classe: poids}.

    Exemple :
        >>> compute_class_weights([0]*1341 + [1]*3875)
        {0: 1.945..., 1: 0.673...}
    """
    if len(y) == 0:
        raise ValueError("y est vide — impossible de calculer les poids")

    counts = Counter(y)
    n_total = len(y)
    n_classes = len(counts)
    return {c: n_total / (n_classes * count) for c, count in counts.items()}
