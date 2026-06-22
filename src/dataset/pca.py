"""Analyse en Composantes Principales — implementation from-scratch.

Reduit la dimensionnalite des images aplaties (4096 features pour du 64x64)
vers un espace de plus faible dimension qui conserve l'essentiel de la
variance. Utile pour LR et MLP qui souffrent du fleau de la dimensionnalite.

L'algebre lineaire est faite via ``numpy.linalg`` (autorise dans le projet :
ce ne sont pas des fonctions ML mais des routines BLAS/LAPACK pures).

API :

    from src.dataset.pca import PCA

    pca = PCA(n_components=100)
    pca.fit(X_train)              # apprend la transformation
    X_train_low = pca.transform(X_train)
    X_test_low  = pca.transform(X_test)

    # OU en une etape sur le train :
    X_train_low = pca.fit_transform(X_train)

    pca.save("checkpoints/pca_100.json")
    pca2 = PCA.load("checkpoints/pca_100.json")
    X_test_low = pca2.transform(X_test)

    # Combien de variance preserve-t-on ?
    print(f"variance expliquee = {pca.explained_variance_ratio.sum() * 100:.1f}%")
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class PCA:
    """Analyse en Composantes Principales sans sklearn.

    Args:
        n_components: nombre de composantes a garder.
    """

    def __init__(self, n_components: int) -> None:
        if n_components < 1:
            raise ValueError(f"n_components doit etre >= 1, recu {n_components}")
        self.n_components = n_components
        self.mean: np.ndarray | None = None
        self.components: np.ndarray | None = None  # shape (n_components, n_features)
        self.explained_variance: np.ndarray | None = None  # shape (n_components,)
        self.explained_variance_ratio: np.ndarray | None = None

    def fit(self, X) -> "PCA":
        """Apprend la transformation a partir de ``X``.

        Args:
            X: liste de vecteurs (ou ndarray 2D) de meme longueur.
        """
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"X doit etre 2D, recu {X.ndim}D shape={X.shape}")
        n_samples, n_features = X.shape
        if self.n_components > min(n_samples, n_features):
            raise ValueError(
                f"n_components={self.n_components} > min(n_samples={n_samples}, "
                f"n_features={n_features})"
            )

        self.mean = X.mean(axis=0)
        Xc = X - self.mean

        # Decomposition en valeurs propres de la matrice de covariance.
        # On utilise eigh (matrice symetrique) — plus stable et plus rapide
        # que eig pour ce cas. Les valeurs propres sont en ordre croissant
        # avec eigh ; on inverse pour avoir les plus grandes en premier.
        cov = np.cov(Xc, rowvar=False)
        eigvals, eigvecs = np.linalg.eigh(cov)

        idx = np.argsort(eigvals)[::-1][: self.n_components]
        self.explained_variance = eigvals[idx]
        self.components = eigvecs[:, idx].T  # shape (n_components, n_features)

        total_var = float(eigvals.sum())
        self.explained_variance_ratio = (
            self.explained_variance / total_var if total_var > 0 else np.zeros_like(self.explained_variance)
        )
        return self

    def transform(self, X) -> list[list[float]]:
        """Projette ``X`` sur les composantes principales apprises.

        Returns:
            Liste de listes (n_samples x n_components), prete a etre passee
            aux modeles legacy qui attendent du Python natif.
        """
        if self.components is None or self.mean is None:
            raise RuntimeError("PCA non fitte — appeler fit() d'abord.")
        X = np.asarray(X, dtype=np.float64)
        Xc = X - self.mean
        Xt = Xc @ self.components.T  # shape (n_samples, n_components)
        return Xt.tolist()

    def fit_transform(self, X) -> list[list[float]]:
        self.fit(X)
        return self.transform(X)

    # --- Persistance --------------------------------------------------

    def save(self, path: str | Path) -> Path:
        """Sauve la transformation dans un JSON."""
        if self.components is None or self.mean is None:
            raise RuntimeError("PCA non fitte — rien a sauvegarder.")
        p = Path(path)
        if p.suffix != ".json":
            p = p.with_suffix(".json")
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "pca-1",
            "n_components": int(self.n_components),
            "mean": self.mean.tolist(),
            "components": self.components.tolist(),
            "explained_variance": self.explained_variance.tolist(),
            "explained_variance_ratio": self.explained_variance_ratio.tolist(),
        }
        with p.open("w", encoding="utf-8") as f:
            json.dump(payload, f)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "PCA":
        p = Path(path)
        if p.suffix != ".json":
            p = p.with_suffix(".json")
        with p.open(encoding="utf-8") as f:
            payload = json.load(f)
        pca = cls(n_components=int(payload["n_components"]))
        pca.mean = np.array(payload["mean"], dtype=np.float64)
        pca.components = np.array(payload["components"], dtype=np.float64)
        pca.explained_variance = np.array(payload["explained_variance"], dtype=np.float64)
        pca.explained_variance_ratio = np.array(payload["explained_variance_ratio"], dtype=np.float64)
        return pca
