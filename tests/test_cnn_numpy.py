"""Le backend numpy doit être numériquement identique au backend pur-Python.

On vérifie deux choses, à poids initiaux *copiés* :
1. **Forward** : `predict` donne les mêmes probabilités.
2. **Un epoch d'entraînement** : les poids après mise à jour coïncident.

Si ces deux tests passent, le backend numpy est un drop-in correct — juste
beaucoup plus rapide.
"""
import random
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import train_mnist  # noqa: E402


def _build_small_net(backend):
    """Petit CNN sur entrée (1, 8, 8) -> 3 classes (rapide même en pur-Python)."""
    Conv = backend["ConvolutionalLayer"]
    Pool = backend["PoolingLayer"]
    Flat = backend["FlattenLayer"]
    FC = backend["FullyConnectedLayer"]
    ReLU = backend["ReLULayer"]
    NN = backend["NeuralNetwork"]
    PT = backend["ProblemType"]
    layers = [
        Conv(nb_filters=2, filter_size=3, input_depth=1),  # 8 -> 6
        ReLU(),
        Pool(pool_size=2, stride=2, pooling_mode="max", padding=False),  # 6 -> 3
        Flat(),
        FC(input_size=2 * 3 * 3, output_size=3),
    ]
    return NN(layers=layers, problem_type=PT.MULTI_CLASS)


def _copy_weights(src_net, dst_net):
    """Copie les poids de src vers dst couche par couche (layouts identiques)."""
    for s, d in zip(src_net.layers, dst_net.layers):
        cfg = s.get_config()
        if "filters" in cfg:
            d.filters = np.array(cfg["filters"], dtype=float)
            d.biases = np.array(cfg["biases"], dtype=float)
        elif "weights" in cfg:
            d.weights = np.array(cfg["weights"], dtype=float)
            d.biases = np.array(cfg["biases"], dtype=float)


def _flatten_params(net):
    """Concatène tous les poids du réseau en un vecteur (pour comparaison)."""
    vals = []
    for layer in net.layers:
        cfg = layer.get_config()
        for key in ("filters", "weights", "biases"):
            if key in cfg:
                vals.extend(np.asarray(cfg[key], dtype=float).ravel().tolist())
    return np.array(vals)


@pytest.fixture
def nets():
    py = train_mnist.load_backend(backend="python")
    npb = train_mnist.load_backend(backend="numpy")
    py_net = _build_small_net(py)
    np_net = _build_small_net(npb)
    _copy_weights(py_net, np_net)  # mêmes poids de départ
    return py_net, np_net


def test_forward_parity(nets):
    py_net, np_net = nets
    rng = random.Random(0)
    x = [[[rng.uniform(0, 1) for _ in range(8)] for _ in range(8)]]  # (1, 8, 8)
    py_out = py_net.predict(x)
    np_out = np_net.predict(x)
    assert np.allclose(py_out, np_out, atol=1e-9), f"{py_out} vs {np_out}"


def test_training_step_parity(nets):
    py_net, np_net = nets
    rng = random.Random(1)
    X = [[[[rng.uniform(0, 1) for _ in range(8)] for _ in range(8)]] for _ in range(4)]
    Y = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]]  # one-hot

    py_net.train(X, Y, epochs=1, learning_rate=0.1, shuffle=False)
    np_net.train(X, Y, epochs=1, learning_rate=0.1, shuffle=False)

    diff = np.abs(_flatten_params(py_net) - _flatten_params(np_net)).max()
    assert diff < 1e-9, f"écart max des poids après 1 epoch : {diff}"


def test_predict_shape_and_softmax(nets):
    _, np_net = nets
    rng = random.Random(2)
    x = [[[rng.uniform(0, 1) for _ in range(8)] for _ in range(8)]]
    out = np_net.predict(x)
    assert len(out) == 3
    assert abs(sum(out) - 1.0) < 1e-9  # softmax somme à 1
