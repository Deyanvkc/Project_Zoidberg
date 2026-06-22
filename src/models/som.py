"""Carte auto-organisatrice (Self-Organizing Map, Kohonen) — from-scratch.

Une SOM est un algorithme **non supervise** qui projette des donnees de
grande dimension (ici des radiographies aplaties) sur une grille 2D tout en
preservant la topologie : deux entrees proches dans l'espace d'origine
finissent sur des cellules proches de la grille. On l'utilise pour
*visualiser* la structure des images (clusters NORMAL / PNEUMONIA) sans jamais
montrer les labels au modele.

L'algorithme (boucle d'apprentissage, recherche du BMU, voisinage gaussien,
decroissance du pas et du rayon) est ecrit a la main. Comme pour ``src/dataset/pca.py``,
numpy n'est utilise que pour le stockage des tableaux et l'arithmetique
vectorisee (distances euclidiennes) — ce ne sont pas des fonctions ML, mais
des primitives de calcul.

Principe d'un pas d'entrainement, pour une entree ``x`` :

1. **BMU** : trouver la cellule ``(i*, j*)`` dont le poids est le plus proche
   de ``x`` (distance euclidienne).
2. **Voisinage** : pour chaque cellule ``(i, j)``, calculer une influence
   gaussienne ``h = exp(-d_grille² / (2σ²))`` ou ``d_grille`` est la distance
   *sur la grille* au BMU.
3. **Mise a jour** : ``w(i,j) += lr · h · (x − w(i,j))``.
4. ``lr`` et ``σ`` decroissent a chaque iteration (ordering global -> reglage fin).

API :

    from src.models.som import SelfOrganizingMap

    som = SelfOrganizingMap(grid_height=10, grid_width=10, input_dim=4096, seed=42)
    som.train(X, n_epochs=10)

    coords = som.bmu(x)            # (i, j) du neurone gagnant
    u = som.u_matrix()            # frontieres entre clusters (HxW)
    hits = som.hit_map(X)         # densite d'activation par cellule
    qe = som.quantization_error(X)

    som.save("checkpoints/som.json")
    som2 = SelfOrganizingMap.load("checkpoints/som.json")
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


class SelfOrganizingMap:
    """Carte de Kohonen rectangulaire.

    Args:
        grid_height: nombre de lignes de la grille.
        grid_width: nombre de colonnes de la grille.
        input_dim: dimension des vecteurs d'entree.
        learning_rate: pas d'apprentissage initial ``lr0`` (decroit).
        radius: rayon de voisinage initial ``r0`` (decroit). Par defaut
            ``max(H, W) / 2`` — couvre la moitie de la grille au depart.
        seed: graine pour l'initialisation des poids et l'ordre de parcours.
    """

    def __init__(
        self,
        grid_height: int,
        grid_width: int,
        input_dim: int,
        learning_rate: float = 0.5,
        radius: float | None = None,
        seed: int = 42,
    ) -> None:
        if grid_height < 1 or grid_width < 1:
            raise ValueError("grid_height et grid_width doivent etre >= 1")
        if input_dim < 1:
            raise ValueError("input_dim doit etre >= 1")

        self.grid_height = grid_height
        self.grid_width = grid_width
        self.input_dim = input_dim
        self.learning_rate = float(learning_rate)
        self.radius = float(radius) if radius is not None else max(grid_height, grid_width) / 2.0
        self.seed = seed

        # RNG unique : init + permutations -> reproductibilite totale a seed fixe.
        self._rng = np.random.default_rng(seed)
        self.weights = self._rng.random((grid_height, grid_width, input_dim))

        # Coordonnees de chaque cellule sur la grille (precalculees une fois).
        gi, gj = np.indices((grid_height, grid_width))
        self._grid_i = gi.astype(float)
        self._grid_j = gj.astype(float)

        # Erreur de quantification a la fin de chaque epoque (courbe de convergence).
        self.qe_history: list[float] = []

    # --- Decroissance lr / rayon ----------------------------------------

    def _decay(self, t: int, total: int) -> tuple[float, float]:
        """Pas d'apprentissage et rayon a l'iteration ``t`` sur ``total``.

        ``lr(t) = lr0 · exp(-t / total)``.
        ``σ(t) = r0 · exp(-t / τ)`` avec ``τ = total / ln(r0)`` (si ``r0 > 1``),
        ce qui fait converger σ vers ~1 cellule en fin d'entrainement.
        """
        if total <= 0:
            return self.learning_rate, self.radius
        lr = self.learning_rate * math.exp(-t / total)
        if self.radius > 1.0:
            tau_r = total / math.log(self.radius)
            sigma = self.radius * math.exp(-t / tau_r)
        else:
            sigma = self.radius * math.exp(-t / total)
        return lr, max(sigma, 1e-6)

    # --- BMU -------------------------------------------------------------

    def _bmu_idx(self, x: np.ndarray) -> tuple[int, int]:
        """Indice ``(i, j)`` du Best-Matching Unit (sans validation)."""
        diff = self.weights - x  # (H, W, D) par broadcast
        dist2 = np.einsum("ijk,ijk->ij", diff, diff)  # somme des carres -> (H, W)
        i, j = np.unravel_index(int(np.argmin(dist2)), dist2.shape)
        return int(i), int(j)

    def bmu(self, x) -> tuple[int, int]:
        """Coordonnees ``(ligne, colonne)`` du neurone gagnant pour ``x``."""
        x = np.asarray(x, dtype=float)
        if x.shape != (self.input_dim,):
            raise ValueError(
                f"x doit etre de dimension {self.input_dim}, recu {x.shape}"
            )
        return self._bmu_idx(x)

    # Alias usuel dans la litterature SOM.
    winner = bmu

    # --- Entrainement ----------------------------------------------------

    def train(self, X, n_epochs: int = 10, verbose: bool = False) -> "SelfOrganizingMap":
        """Entraine la carte sur ``X`` pendant ``n_epochs`` passes completes.

        Args:
            X: liste de vecteurs (ou ndarray 2D) de dimension ``input_dim``.
            n_epochs: nombre de passes sur l'ensemble des donnees.
            verbose: log l'erreur de quantification a chaque epoque.
        """
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.input_dim:
            raise ValueError(
                f"X doit etre 2D (n, {self.input_dim}), recu {X.shape}"
            )

        n = X.shape[0]
        total = n_epochs * n
        t = 0
        self.qe_history = []
        for epoch in range(n_epochs):
            order = self._rng.permutation(n)
            for idx in order:
                x = X[idx]
                lr, sigma = self._decay(t, total)
                bi, bj = self._bmu_idx(x)
                # Distance au carre sur la grille -> influence gaussienne.
                d2 = (self._grid_i - bi) ** 2 + (self._grid_j - bj) ** 2
                influence = np.exp(-d2 / (2.0 * sigma * sigma))  # (H, W)
                # w += lr · h · (x − w), diffuse sur tout le voisinage.
                self.weights += lr * influence[..., np.newaxis] * (x - self.weights)
                t += 1
            qe = self.quantization_error(X)
            self.qe_history.append(qe)
            if verbose:
                print(f"Epoque {epoch + 1}/{n_epochs} — erreur de quantification = {qe:.4f}")
        return self

    # --- Mesures / visualisation ----------------------------------------

    def quantization_error(self, X) -> float:
        """Distance euclidienne moyenne entre chaque entree et son BMU.

        Plus elle est basse, mieux la carte « couvre » les donnees.
        """
        X = np.asarray(X, dtype=float)
        errors = []
        for x in X:
            bi, bj = self._bmu_idx(x)
            errors.append(float(np.linalg.norm(x - self.weights[bi, bj])))
        return sum(errors) / len(errors) if errors else 0.0

    def map_vects(self, X) -> list[tuple[int, int]]:
        """BMU de chaque entree — utile pour superposer les vraies classes."""
        X = np.asarray(X, dtype=float)
        return [self._bmu_idx(x) for x in X]

    def hit_map(self, X) -> list[list[int]]:
        """Nombre d'entrees dont chaque cellule est le BMU (densite)."""
        counts = [[0] * self.grid_width for _ in range(self.grid_height)]
        for bi, bj in self.map_vects(X):
            counts[bi][bj] += 1
        return counts

    def u_matrix(self) -> list[list[float]]:
        """U-matrix : distance moyenne d'une cellule a ses voisines (8-connexite).

        Les zones claires (faibles distances) sont des clusters homogenes ;
        les cretes sombres (fortes distances) marquent les frontieres entre
        clusters. C'est la lecture standard d'une SOM.
        """
        H, W = self.grid_height, self.grid_width
        u = [[0.0] * W for _ in range(H)]
        for i in range(H):
            for j in range(W):
                dists = []
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        if di == 0 and dj == 0:
                            continue
                        ni, nj = i + di, j + dj
                        if 0 <= ni < H and 0 <= nj < W:
                            dists.append(
                                float(np.linalg.norm(self.weights[i, j] - self.weights[ni, nj]))
                            )
                u[i][j] = sum(dists) / len(dists) if dists else 0.0
        return u

    # --- Persistance -----------------------------------------------------

    def save(self, path: str | Path) -> Path:
        """Sauve la carte (poids + hyperparametres) dans un JSON."""
        p = Path(path)
        if p.suffix != ".json":
            p = p.with_suffix(".json")
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "som-1",
            "grid_height": self.grid_height,
            "grid_width": self.grid_width,
            "input_dim": self.input_dim,
            "learning_rate": self.learning_rate,
            "radius": self.radius,
            "seed": self.seed,
            "weights": self.weights.tolist(),
        }
        with p.open("w", encoding="utf-8") as f:
            json.dump(payload, f)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "SelfOrganizingMap":
        p = Path(path)
        if p.suffix != ".json":
            p = p.with_suffix(".json")
        with p.open(encoding="utf-8") as f:
            payload = json.load(f)
        som = cls(
            grid_height=int(payload["grid_height"]),
            grid_width=int(payload["grid_width"]),
            input_dim=int(payload["input_dim"]),
            learning_rate=float(payload["learning_rate"]),
            radius=float(payload["radius"]),
            seed=int(payload["seed"]),
        )
        som.weights = np.array(payload["weights"], dtype=float)
        return som
