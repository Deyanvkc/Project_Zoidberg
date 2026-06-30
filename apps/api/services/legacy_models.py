"""Adaptateurs MLP / Baseline pour le dashboard — implémentation NumPy vectorisée.

Ce sont les modèles de COMPARAISON entraînés depuis le dashboard (binaire
NORMAL vs PNEUMONIA). Contrairement aux versions pédagogiques en Python pur de
``src/models/{mlp,baseline}.py`` (utilisées dans les notebooks), ces wrappers
sont vectorisés (matmul NumPy) : ~100-1000x plus rapides, donc utilisables sur
des milliers d'images sans boucle Python par pixel. Même mathématiques
(régression logistique / MLP 1 couche cachée, sigmoïde, perte BCE, descente de
gradient), juste écrites en algèbre matricielle.

Interface attendue par le dashboard :
    .train_step(x_batch, y_batch, lr) -> float (perte moyenne du batch)
    .forward(inputs) -> np.ndarray (n, 2) = [P(NORMAL), P(PNEUMONIA)]
    .predict(sample) -> np.ndarray (1, 2)
Les poids sont exposés en attributs (w/b ou W1/B1/W2/B2) pour la sérialisation.
"""
from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    # Sigmoïde stable (évite l'overflow de exp sur de grandes valeurs).
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


def _bce(y: np.ndarray, p: np.ndarray) -> float:
    eps = 1e-7
    p = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def _flatten_batch(batch) -> np.ndarray:
    arr = np.asarray(batch, dtype=np.float64)
    return arr.reshape(arr.shape[0], -1)


class BaselineWrapper:
    """Régression logistique binaire vectorisée."""

    def __init__(self, input_size: int, **kwargs):
        self.input_size = int(input_size)
        self.w = np.zeros(self.input_size, dtype=np.float64)
        self.b = 0.0

    def train_step(self, x_batch, y_batch, lr: float) -> float:
        X = _flatten_batch(x_batch)               # (n, d)
        y = np.asarray(y_batch, dtype=np.float64)  # (n,)
        n = max(len(y), 1)
        p = _sigmoid(X @ self.w + self.b)          # (n,)
        err = p - y                                # (n,)
        self.w -= lr * (X.T @ err) / n
        self.b -= lr * float(err.mean())
        return _bce(y, p)

    def forward(self, inputs, training: bool = False) -> np.ndarray:
        X = _flatten_batch(inputs)
        p = _sigmoid(X @ self.w + self.b)
        return np.stack([1.0 - p, p], axis=1)      # (n, 2)

    def predict(self, sample) -> np.ndarray:
        return self.forward([sample])              # (1, 2)


class MLPWrapper:
    """Perceptron à une couche cachée (binaire), vectorisé."""

    def __init__(self, input_size: int, mlp_hidden_size: int = 32,
                 hidden_activation: str = "sigmoid", **kwargs):
        self.input_size = int(input_size)
        self.hidden = int(mlp_hidden_size)
        self.hidden_activation = hidden_activation if hidden_activation in ("sigmoid", "relu") else "sigmoid"
        rng = np.random.default_rng(42)
        self.W1 = rng.uniform(-0.1, 0.1, size=(self.hidden, self.input_size))
        self.B1 = np.zeros(self.hidden, dtype=np.float64)
        self.W2 = rng.uniform(-0.1, 0.1, size=self.hidden)
        self.B2 = 0.0

    def _hidden(self, Z1: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, Z1) if self.hidden_activation == "relu" else _sigmoid(Z1)

    def _hidden_grad(self, Z1: np.ndarray, A1: np.ndarray) -> np.ndarray:
        return (Z1 > 0).astype(np.float64) if self.hidden_activation == "relu" else A1 * (1.0 - A1)

    def train_step(self, x_batch, y_batch, lr: float) -> float:
        X = _flatten_batch(x_batch)                 # (n, d)
        y = np.asarray(y_batch, dtype=np.float64)   # (n,)
        n = max(len(y), 1)
        Z1 = X @ self.W1.T + self.B1                # (n, h)
        A1 = self._hidden(Z1)                       # (n, h)
        p = _sigmoid(A1 @ self.W2 + self.B2)        # (n,)
        dz2 = p - y                                 # (n,)
        dW2 = (A1.T @ dz2) / n                       # (h,)
        dB2 = float(dz2.mean())
        dZ1 = np.outer(dz2, self.W2) * self._hidden_grad(Z1, A1)  # (n, h)
        dW1 = (dZ1.T @ X) / n                         # (h, d)
        dB1 = dZ1.mean(axis=0)                        # (h,)
        self.W2 -= lr * dW2
        self.B2 -= lr * dB2
        self.W1 -= lr * dW1
        self.B1 -= lr * dB1
        return _bce(y, p)

    def forward(self, inputs, training: bool = False) -> np.ndarray:
        X = _flatten_batch(inputs)
        A1 = self._hidden(X @ self.W1.T + self.B1)
        p = _sigmoid(A1 @ self.W2 + self.B2)
        return np.stack([1.0 - p, p], axis=1)

    def predict(self, sample) -> np.ndarray:
        return self.forward([sample])
