"""Self-organizing map classifier implemented from scratch."""
from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Sequence


class SelfOrganizingMap:
    """Unsupervised SOM with majority-label classification after training."""

    def __init__(
        self,
        width: int = 8,
        height: int = 8,
        input_size: int | None = None,
        learning_rate: float = 0.3,
        sigma: float | None = None,
        seed: int = 42,
    ):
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

    def _init_weights(self, input_size: int) -> None:
        self.input_size = input_size
        rng = random.Random(self.seed)
        self.weights = [
            [rng.random() for _ in range(input_size)]
            for _ in range(self.width * self.height)
        ]

    def _coords(self, unit_index: int) -> tuple[int, int]:
        return unit_index % self.width, unit_index // self.width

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

    def train(self, X: Sequence[Sequence[float]], epochs: int = 10) -> None:
        if not X:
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

        for _ in range(epochs):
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
        return model
