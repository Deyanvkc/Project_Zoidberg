"""Gradient check par differences finies sur les couches du CNN.

Pour chaque couche, on compare le gradient analytique (forward + backward)
avec une approximation numerique :

    grad_numeric ≈ (f(x + ε) − f(x − ε)) / (2 ε)

Si |grad_analytic - grad_numeric| < TOL, la backprop de la couche est
correcte. C'est le filet de securite avant un long training.

Couvre : ConvolutionalLayer, PoolingLayer, FlattenLayer, FullyConnectedLayer,
ReLULayer.
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import train_mnist  # noqa: E402 — load_backend


EPS = 1e-4
TOL = 5e-3  # tolerance relative (pas absolue, plus realiste pour Python pur)


def _backend():
    return train_mnist.load_backend(use_numba=False)


def _flatten(value):
    """Aplatit recursivement listes / tenseurs imbriques en un seul vecteur."""
    if not isinstance(value, list):
        return [float(value)]
    out = []
    for v in value:
        out.extend(_flatten(v))
    return out


def _scalar_loss_and_seed(layer, x):
    """Calcule un scalaire ``L = sum(forward(x))`` et le ``output_gradient``
    correspondant (un vecteur de 1 de la meme forme que la sortie).

    Renvoie (L, output_grad). On peut alors comparer le gradient numerique
    de L par rapport a x avec le gradient analytique propage par backward(seed).
    """
    out = layer.forward(x)
    out_flat = _flatten(out)
    L = sum(out_flat)
    # Seed de meme forme que la sortie, rempli de 1.0
    if isinstance(out, list) and isinstance(out[0], list) and isinstance(out[0][0], list):
        # tenseur 3D
        seed = [[[1.0 for _ in row] for row in chan] for chan in out]
    elif isinstance(out, list) and isinstance(out[0], list):
        seed = [[1.0 for _ in row] for row in out]
    else:
        seed = [1.0 for _ in out]
    return L, seed


def _numeric_grad(layer, x, eps=EPS):
    """Gradient numerique de L = sum(forward(x)) par rapport a chaque element de x.

    Utilise les differences finies centrees ``(L(x+ε) − L(x−ε)) / (2 ε)``.
    Renvoie le gradient sous la meme forme que x (3D ou 1D).
    """
    def shape_like(value):
        if not isinstance(value, list):
            return None
        if isinstance(value[0], list):
            return [shape_like(v) if isinstance(v, list) else 0.0 for v in value]
        return [0.0] * len(value)

    grad = shape_like(x)

    def _walk(prefix, v_in, v_grad):
        if isinstance(v_in, list):
            for i, child in enumerate(v_in):
                _walk(prefix + [i], child, v_grad)
        else:
            # On modifie x en place pour obtenir la derivee de L par rapport
            # a ce scalaire.
            target = x
            for idx in prefix[:-1]:
                target = target[idx]
            i_last = prefix[-1]

            target[i_last] = v_in + eps
            L_plus = sum(_flatten(layer.forward(x)))
            target[i_last] = v_in - eps
            L_minus = sum(_flatten(layer.forward(x)))
            target[i_last] = v_in  # restore

            g = (L_plus - L_minus) / (2 * eps)
            target_grad = grad
            for idx in prefix[:-1]:
                target_grad = target_grad[idx]
            target_grad[i_last] = g

    _walk([], x, grad)
    return grad


def _max_relative_diff(grad_a, grad_b):
    """Retourne max |a - b| / (|a| + |b| + ε) sur les tenseurs flatten."""
    a = _flatten(grad_a)
    b = _flatten(grad_b)
    return max(abs(x - y) / (abs(x) + abs(y) + 1e-9) for x, y in zip(a, b))


# =====================================================================
# Tests
# =====================================================================

def test_relu_gradient_1d():
    backend = _backend()
    layer = backend["ReLULayer"]()
    x = [0.5, -0.3, 0.7, -0.1, 1.2, -2.0]
    _, seed = _scalar_loss_and_seed(layer, x)

    layer.forward(x)  # sets self.input_data
    grad_analytic = layer.backward(seed)
    grad_numeric = _numeric_grad(layer, x)

    diff = _max_relative_diff(grad_analytic, grad_numeric)
    assert diff < TOL, f"diff = {diff}"


def test_relu_gradient_3d():
    backend = _backend()
    layer = backend["ReLULayer"]()
    x = [[[0.5, -0.3], [0.7, -0.1]], [[-0.4, 0.6], [0.2, -0.5]]]  # (2, 2, 2)
    _, seed = _scalar_loss_and_seed(layer, x)
    layer.forward(x)
    grad_analytic = layer.backward(seed)
    grad_numeric = _numeric_grad(layer, x)
    diff = _max_relative_diff(grad_analytic, grad_numeric)
    assert diff < TOL, f"diff = {diff}"


def test_flatten_gradient():
    backend = _backend()
    layer = backend["FlattenLayer"]()
    # 3D input (2, 3, 2)
    random.seed(42)
    x = [[[random.uniform(-1, 1) for _ in range(2)] for _ in range(3)] for _ in range(2)]
    _, seed = _scalar_loss_and_seed(layer, x)
    layer.forward(x)
    grad_analytic = layer.backward(seed)
    grad_numeric = _numeric_grad(layer, x)
    diff = _max_relative_diff(grad_analytic, grad_numeric)
    # Flatten est lineaire — la difference doit etre extremement petite
    assert diff < TOL, f"diff = {diff}"


def test_fc_gradient_input():
    backend = _backend()
    random.seed(42)
    layer = backend["FullyConnectedLayer"](input_size=4, output_size=3)
    x = [random.uniform(-1, 1) for _ in range(4)]
    _, seed = _scalar_loss_and_seed(layer, x)
    layer.forward(x)
    grad_analytic = layer.backward(seed)
    grad_numeric = _numeric_grad(layer, x)
    diff = _max_relative_diff(grad_analytic, grad_numeric)
    assert diff < TOL, f"diff = {diff}"


def test_pool_gradient_max():
    backend = _backend()
    layer = backend["PoolingLayer"](pool_size=2, stride=2, pooling_mode="max", padding=False)
    # Input 3D : (2 channels, 4, 4)
    random.seed(42)
    x = [[[random.uniform(0, 1) for _ in range(4)] for _ in range(4)] for _ in range(2)]
    _, seed = _scalar_loss_and_seed(layer, x)
    layer.forward(x)
    grad_analytic = layer.backward(seed)
    grad_numeric = _numeric_grad(layer, x)
    diff = _max_relative_diff(grad_analytic, grad_numeric)
    # Max pooling a une derivee discontinue (l'argmax saute) — tolerance plus large
    assert diff < 0.05, f"diff = {diff}"


def test_pool_gradient_avg():
    backend = _backend()
    layer = backend["PoolingLayer"](pool_size=2, stride=2, pooling_mode="avg", padding=False)
    random.seed(42)
    x = [[[random.uniform(-1, 1) for _ in range(4)] for _ in range(4)]]
    _, seed = _scalar_loss_and_seed(layer, x)
    layer.forward(x)
    grad_analytic = layer.backward(seed)
    grad_numeric = _numeric_grad(layer, x)
    diff = _max_relative_diff(grad_analytic, grad_numeric)
    assert diff < TOL, f"diff = {diff}"


def test_conv_gradient_input():
    backend = _backend()
    random.seed(42)
    # input_depth=1, filter_size=3, output_depth=2, on 5x5 input
    layer = backend["ConvolutionalLayer"](nb_filters=2, filter_size=3, input_depth=1)
    x = [[[random.uniform(-1, 1) for _ in range(5)] for _ in range(5)]]
    _, seed = _scalar_loss_and_seed(layer, x)
    layer.forward(x)
    grad_analytic = layer.backward(seed)
    grad_numeric = _numeric_grad(layer, x)
    diff = _max_relative_diff(grad_analytic, grad_numeric)
    # Conv a beaucoup de chemins additifs — tolerance un peu plus large
    assert diff < 0.01, f"diff = {diff}"
