"""Gradient check par différences finies sur les couches du CNN.

À compléter dans EPIC 7 / nice-to-have. Pour chaque couche, comparer
le gradient analytique avec une approximation numérique :

    grad_numeric_i ≈ (f(x + ε) − f(x − ε)) / (2 * ε)
    assert |grad_analytic - grad_numeric| < TOL

Couches à tester : ConvolutionalLayer, PoolingLayer, FlattenLayer,
FullyConnectedLayer, ReLULayer.
"""

import pytest


@pytest.mark.skip(reason="gradient check pas encore implémenté — voir EPIC 7 / nice-to-have")
def test_gradients_placeholder():
    pass
