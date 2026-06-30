"""Self-organizing map implemented from scratch.

The map can be used for visualization (BMU coordinates, hit map, U-matrix,
quantization error) and can also be labelled after training by assigning each
unit the majority class of the training samples mapped to it.
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Sequence


class SelfOrganizingMap:
    """Rectangular Kohonen map with optional majority-label classification."""

    def __init__(
        self,
        width: int = 8,
        height: int = 8,
        input_size: int | None = None,
        learning_rate: float = 0.3,
        sigma: float | None = None,
        seed: int = 42,
        *,
        grid_width: int | None = None,
        grid_height: int | None = None,
        input_dim: int | None = None,
    ):
        # Alias rétro-compatibles (notebook 10, scripts/benchmark_speed.py) :
        # grid_width/grid_height/input_dim -> width/height/input_size.
        if grid_width is not None:
            width = grid_width
        if grid_height is not None:
            height = grid_height
        if input_dim is not None:
            input_size = input_dim
        if width < 1 or height < 1:
            raise ValueError("width and height must be >= 1")
        if input_size is not None and input_size < 1:
            raise ValueError("input_size must be >= 1")
        self.width = width
        self.height = height
        self.input_size = input_size
        self.learning_rate = learning_rate
        self.sigma = sigma if sigma is not None else max(width, height) / 2
        self.seed = seed
        self.weights: list[list[float]] = []
        self.unit_labels: dict[str, int] = {}
        self.default_label = 0
        self.qe_history: list[float] = []

    # Alias d'attributs rétro-compatibles.
    @property
    def grid_width(self) -> int:
        return self.width

    @property
    def grid_height(self) -> int:
        return self.height

    def _init_weights(self, input_size: int) -> None:
        self.input_size = input_size
        rng = random.Random(self.seed)
        self.weights = [
            [rng.random() for _ in range(input_size)]
            for _ in range(self.width * self.height)
        ]

    def _coords(self, unit_index: int) -> tuple[int, int]:
        return unit_index % self.width, unit_index // self.width

    def _index(self, x: int, y: int) -> int:
        return y * self.width + x

    def _unit_key(self, unit_index: int) -> str:
        x, y = self._coords(unit_index)
        return f"{x},{y}"

    @staticmethod
    def _squared_distance(a: Sequence[float], b: Sequence[float]) -> float:
        return sum((float(x) - float(y)) ** 2 for x, y in zip(a, b))

    def best_matching_unit(self, sample: Sequence[float]) -> int:
        if not self.weights:
            raise ValueError("SOM weights are not initialized. Call train() first.")
        return min(
            range(len(self.weights)),
            key=lambda i: self._squared_distance(sample, self.weights[i]),
        )

    def bmu(self, sample: Sequence[float]) -> tuple[int, int]:
        """Return BMU coordinates as ``(x, y)``."""
        return self._coords(self.best_matching_unit(sample))

    winner = bmu

    def train(self, X: Sequence[Sequence[float]], epochs: int = 10, verbose: bool = False,
              on_epoch_end=None, should_stop=None, *, n_epochs: int | None = None) -> None:
        """Entraîne la carte (compétition + voisinage gaussien décroissant).

        Args:
            on_epoch_end: callback optionnel ``(epoch, quantization_error)`` appelé
                après chaque époque — pour streamer la convergence côté dashboard.
            should_stop: callable optionnel renvoyant True pour interrompre
                proprement entre deux époques (bouton Stop).
            n_epochs: alias rétro-compatible de ``epochs`` (notebook 10, benchmark).
        """
        if n_epochs is not None:
            epochs = n_epochs
        if len(X) == 0:  # len() marche pour list ET ndarray (`not X` est ambigu sur un ndarray)
            raise ValueError("X must contain at least one sample")
        if epochs < 1:
            raise ValueError("epochs must be >= 1")
        input_size = len(X[0])
        if self.input_size is None or not self.weights:
            self._init_weights(input_size)
        if self.input_size != input_size:
            raise ValueError(f"Expected samples of size {self.input_size}, got {input_size}")

        rng = random.Random(self.seed)
        total_steps = max(1, epochs * len(X))
        initial_sigma = max(self.sigma, 1e-9)
        step = 0
        self.qe_history = []

        for epoch in range(epochs):
            if should_stop is not None and should_stop():
                break
            indices = list(range(len(X)))
            rng.shuffle(indices)
            for sample_index in indices:
                sample = X[sample_index]
                bmu = self.best_matching_unit(sample)
                bmu_x, bmu_y = self._coords(bmu)
                progress = step / total_steps
                lr = self.learning_rate * math.exp(-progress)
                sigma = initial_sigma * math.exp(-progress)
                radius_sq = max(sigma * sigma, 1e-12)

                for unit_index, weights in enumerate(self.weights):
                    unit_x, unit_y = self._coords(unit_index)
                    grid_dist_sq = (unit_x - bmu_x) ** 2 + (unit_y - bmu_y) ** 2
                    influence = math.exp(-grid_dist_sq / (2 * radius_sq))
                    if influence < 1e-6:
                        continue
                    for feature_index, value in enumerate(sample):
                        weights[feature_index] += lr * influence * (float(value) - weights[feature_index])
                step += 1

            qe = self.quantization_error(X)
            self.qe_history.append(qe)
            if verbose:
                print(f"Epoch {epoch + 1}/{epochs} - quantization_error={qe:.4f}")
            if on_epoch_end is not None:
                on_epoch_end(epoch, qe)

    def quantization_error(self, X: Sequence[Sequence[float]]) -> float:
        errors = []
        for sample in X:
            bmu = self.best_matching_unit(sample)
            errors.append(math.sqrt(self._squared_distance(sample, self.weights[bmu])))
        return sum(errors) / len(errors) if errors else 0.0

    def map_vects(self, X: Sequence[Sequence[float]]) -> list[tuple[int, int]]:
        return [self.bmu(sample) for sample in X]

    def hit_map(self, X: Sequence[Sequence[float]]) -> list[list[int]]:
        counts = [[0] * self.width for _ in range(self.height)]
        for x, y in self.map_vects(X):
            counts[y][x] += 1
        return counts

    def u_matrix(self) -> list[list[float]]:
        u = [[0.0] * self.width for _ in range(self.height)]
        for y in range(self.height):
            for x in range(self.width):
                current = self.weights[self._index(x, y)]
                dists = []
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < self.width and 0 <= ny < self.height:
                            other = self.weights[self._index(nx, ny)]
                            dists.append(math.sqrt(self._squared_distance(current, other)))
                u[y][x] = sum(dists) / len(dists) if dists else 0.0
        return u

    def fit_labels(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> None:
        if len(X) != len(y):
            raise ValueError("X and y must have the same length")
        if not X:
            raise ValueError("X must contain at least one sample")

        votes: dict[str, Counter] = {}
        global_votes = Counter(int(label) for label in y)
        self.default_label = global_votes.most_common(1)[0][0]
        for sample, label in zip(X, y):
            key = self._unit_key(self.best_matching_unit(sample))
            votes.setdefault(key, Counter())[int(label)] += 1
        self.unit_labels = {
            key: counter.most_common(1)[0][0]
            for key, counter in votes.items()
        }

    def predict(self, sample: Sequence[float]) -> int:
        key = self._unit_key(self.best_matching_unit(sample))
        return self.unit_labels.get(key, self.default_label)

    def evaluate(self, X: Sequence[Sequence[float]], y: Sequence[int], class_names=None) -> dict:
        from src.metrics import classification_report

        if class_names is None:
            class_names = ["NORMAL", "PNEUMONIA"]
        y_pred = [self.predict(sample) for sample in X]
        return classification_report(y, y_pred, n_classes=len(class_names), class_names=class_names)

    def save(self, path: str | Path) -> Path:
        output_path = Path(path)
        if output_path.suffix != ".json":
            output_path = output_path.with_suffix(".json")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 1,
            "model_type": "som",
            "width": self.width,
            "height": self.height,
            "input_size": self.input_size,
            "learning_rate": self.learning_rate,
            "sigma": self.sigma,
            "seed": self.seed,
            "weights": self.weights,
            "unit_labels": self.unit_labels,
            "default_label": self.default_label,
            "qe_history": self.qe_history,
        }
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f)
        return output_path

    @classmethod
    def load(cls, path: str | Path) -> "SelfOrganizingMap":
        input_path = Path(path)
        if input_path.suffix != ".json":
            input_path = input_path.with_suffix(".json")
        with input_path.open(encoding="utf-8") as f:
            payload = json.load(f)
        if payload.get("model_type") != "som":
            raise ValueError(f"Not a SOM checkpoint: {input_path}")
        model = cls(
            width=payload["width"],
            height=payload["height"],
            input_size=payload["input_size"],
            learning_rate=payload["learning_rate"],
            sigma=payload["sigma"],
            seed=payload["seed"],
        )
        model.weights = payload["weights"]
        model.unit_labels = {str(k): int(v) for k, v in payload.get("unit_labels", {}).items()}
        model.default_label = int(payload.get("default_label", 0))
        model.qe_history = [float(v) for v in payload.get("qe_history", [])]
        return model
