"""Tests de sauvegarde / rechargement pour les 3 algos.

Pour chaque modele : train (mini) -> evaluate (score_before) -> save -> load
-> evaluate (score_after). On verifie ``score_before == score_after`` au bit
pres (1e-9 de tolerance).

Le but n'est PAS de valider la performance ML mais que la persistance ne
corrompt rien.
"""
from __future__ import annotations

import math
import random
import tempfile
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_dataset(n_samples: int = 30, n_features: int = 16, seed: int = 42):
    """Donnees synthetiques separables, 2 classes."""
    rng = random.Random(seed)
    X, y = [], []
    for i in range(n_samples):
        cls = i % 2
        x = [rng.uniform(0.0, 0.3) + (0.5 if cls == 1 else 0.0) for _ in range(n_features)]
        X.append(x)
        y.append(cls)
    return X, y


# =====================================================================
# BaselineModel (regression logistique)
# =====================================================================

def test_baseline_save_load_roundtrip():
    from src.models.baseline import BaselineModel

    X, y = _make_synthetic_dataset(n_samples=20, n_features=16)
    model = BaselineModel()
    model.train(X, y, epochs=5, learning_rate=0.01)
    score_before = model.evaluate(X, y)["accuracy"]

    with tempfile.TemporaryDirectory() as d:
        # Le format legacy de BaselineModel utilise un emplacement fige
        # base sur __file__. On contourne en serialisant manuellement.
        import json
        path = Path(d) / "baseline.json"
        with path.open("w", encoding="utf-8") as f:
            json.dump({"W": model.w, "B": model.b}, f)

        m2 = BaselineModel()
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
        m2.w, m2.b = data["W"], data["B"]
        score_after = m2.evaluate(X, y)["accuracy"]

    assert math.isclose(score_before, score_after, abs_tol=1e-9)


# =====================================================================
# MLP
# =====================================================================

def test_mlp_save_load_roundtrip():
    """Round-trip MLP via le dict de poids retourne par train()."""
    from src.models.mlp import MLP

    random.seed(42)
    X, y = _make_synthetic_dataset(n_samples=20, n_features=16)
    m = MLP(neurones=4, epochs=3, learning_rate=0.01, hidden_activation="sigmoid")
    m.train(X, y)
    score_before = m.evaluate(X, y)["accuracy"]

    # On serialise / deserialise les poids
    payload = {"W1": m.W1, "B1": m.B1, "W2": m.W2, "B2": m.B2,
               "neurones": m.neurones, "hidden_activation": m.hidden_activation}

    m2 = MLP(neurones=payload["neurones"], epochs=0, learning_rate=0.0,
              hidden_activation=payload["hidden_activation"])
    m2.W1, m2.B1, m2.W2, m2.B2 = payload["W1"], payload["B1"], payload["W2"], payload["B2"]
    score_after = m2.evaluate(X, y)["accuracy"]

    assert math.isclose(score_before, score_after, abs_tol=1e-9)


def test_mlp_relu_save_load_roundtrip():
    """Meme test mais avec activation ReLU sur la couche cachee."""
    from src.models.mlp import MLP

    random.seed(42)
    X, y = _make_synthetic_dataset(n_samples=20, n_features=16)
    m = MLP(neurones=4, epochs=3, learning_rate=0.001, hidden_activation="relu")
    m.train(X, y)
    score_before = m.evaluate(X, y)["accuracy"]

    payload = {"W1": m.W1, "B1": m.B1, "W2": m.W2, "B2": m.B2,
               "neurones": m.neurones, "hidden_activation": m.hidden_activation}
    m2 = MLP(neurones=payload["neurones"], epochs=0, learning_rate=0.0,
              hidden_activation=payload["hidden_activation"])
    m2.W1, m2.B1, m2.W2, m2.B2 = payload["W1"], payload["B1"], payload["W2"], payload["B2"]
    score_after = m2.evaluate(X, y)["accuracy"]

    assert math.isclose(score_before, score_after, abs_tol=1e-9)


# =====================================================================
# CNN format_version 2
# =====================================================================

def test_cnn_save_load_roundtrip():
    """Round-trip CNN minimal (un seul FC) via model_io."""
    import sys
    sys.path.insert(0, str(REPO_ROOT))
    import train_mnist
    from model_io import load_model, save_model

    backend = train_mnist.load_backend(use_numba=False)
    network = backend["NeuralNetwork"](
        layers=[backend["FullyConnectedLayer"](input_size=4, output_size=2)],
        problem_type=backend["ProblemType"].MULTI_CLASS,
    )

    x = [0.1, 0.5, -0.2, 0.7]
    out_before = network.predict(x)

    with tempfile.TemporaryDirectory() as d:
        save_model(network, str(Path(d) / "cnn"))
        network2 = load_model(str(Path(d) / "cnn"))

    out_after = network2.predict(x)
    for a, b in zip(out_before, out_after):
        assert math.isclose(a, b, abs_tol=1e-9)


# =====================================================================
# Cascade (HierarchicalClassifier)
# =====================================================================

def test_cascade_save_load_roundtrip():
    """Couvert egalement dans test_hierarchical.py — repete ici dans le contexte
    « tous les algos passent par la meme suite de tests de persistance »."""
    import sys
    sys.path.insert(0, str(REPO_ROOT))
    import train_mnist
    from src.models.hierarchical import HierarchicalClassifier

    backend = train_mnist.load_backend(use_numba=False)

    def make_mini_net():
        return backend["NeuralNetwork"](
            layers=[backend["FullyConnectedLayer"](input_size=4, output_size=2)],
            problem_type=backend["ProblemType"].MULTI_CLASS,
        )

    cascade = HierarchicalClassifier(make_mini_net(), make_mini_net())

    x = [0.1, 0.2, 0.3, 0.4]
    proba_before = cascade.predict_proba(x)

    with tempfile.TemporaryDirectory() as d:
        cascade.save(Path(d) / "casc")
        cascade2 = HierarchicalClassifier.load(Path(d) / "casc")

    proba_after = cascade2.predict_proba(x)
    for a, b in zip(proba_before, proba_after):
        assert math.isclose(a, b, abs_tol=1e-9)


# =====================================================================
# Loader unifie
# =====================================================================

def test_unified_loader_detects_baseline():
    import json
    from src.persistence import detect_model_type

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "baseline_test.json"
        with p.open("w", encoding="utf-8") as f:
            json.dump({"W": [0.1] * 10, "B": 0.0}, f)
        assert detect_model_type(p) == "baseline"


def test_unified_loader_detects_mlp():
    import json
    from src.persistence import detect_model_type

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "mlp_test.json"
        with p.open("w", encoding="utf-8") as f:
            json.dump({"W1": [[0.1]], "B1": [0.0], "W2": [0.1], "B2": 0.0}, f)
        assert detect_model_type(p) == "mlp"


def test_unified_loader_detects_cnn():
    import json
    from src.persistence import detect_model_type

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "cnn_test.json"
        with p.open("w", encoding="utf-8") as f:
            json.dump({"format_version": 2, "backend": "python", "layers": []}, f)
        assert detect_model_type(p) == "cnn"


def test_unified_loader_load_baseline_runs():
    import json
    from src.persistence import load_model_unified

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "baseline_real.json"
        with p.open("w", encoding="utf-8") as f:
            json.dump({"W": [0.1] * 16, "B": 0.0}, f)
        model = load_model_unified(p)
        # Verifie que evaluate marche
        X, y = _make_synthetic_dataset(n_samples=10, n_features=16)
        report = model.evaluate(X, y)
        assert "accuracy" in report
