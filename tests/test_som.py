"""Tests de la carte auto-organisatrice (SOM) from-scratch.

On verifie les proprietes fondamentales d'une SOM (independantes du tirage exact) :
forme de la grille de poids, BMU, determinisme a seed fixe, baisse de l'erreur de
quantification, separation de deux clusters, save/load, formes U-matrix / hit-map,
et labellisation par vote majoritaire.

API actuelle : ``SelfOrganizingMap(width, height, input_size, learning_rate, sigma, seed)``
avec ``train(X, epochs)``. Les poids sont une liste plate de ``width*height`` vecteurs,
initialisee au premier ``train``.
"""
import math
import random

import pytest

from src.models.som import SelfOrganizingMap


def _two_clusters(n_per_cluster=40, dim=6, seed=0):
    """Deux nuages gaussiens bien separes dans R^dim."""
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(n_per_cluster):
        X.append([rng.gauss(0, 0.3) for _ in range(dim)])
        y.append(0)
        X.append([5.0 + rng.gauss(0, 0.3) for _ in range(dim)])
        y.append(1)
    return X, y


def test_weight_grid_shape():
    som = SelfOrganizingMap(width=5, height=4, input_size=6, seed=42)
    som.train([[0.0] * 6, [1.0] * 6], epochs=1)
    assert len(som.weights) == 4 * 5          # width*height unites
    assert len(som.weights[0]) == 6           # input_size


def test_bmu_before_train_raises():
    som = SelfOrganizingMap(width=3, height=3, input_size=4, seed=1)
    with pytest.raises(ValueError):
        som.bmu([0.0, 0.0, 0.0, 0.0])         # poids non initialises


def test_bmu_of_exact_weight_is_that_cell():
    som = SelfOrganizingMap(width=3, height=3, input_size=4, seed=1)
    som.train([[0.0] * 4, [1.0] * 4], epochs=1)
    idx = som._index(1, 2)                     # cellule (x=1, y=2)
    w = list(som.weights[idx])
    assert som.bmu(w) == (1, 2)


def test_determinism_same_seed():
    X, _ = _two_clusters(seed=7)
    s1 = SelfOrganizingMap(width=3, height=3, input_size=6, seed=123)
    s2 = SelfOrganizingMap(width=3, height=3, input_size=6, seed=123)
    s1.train(X, epochs=3)
    s2.train(X, epochs=3)
    assert s1.weights == s2.weights


def test_training_reduces_quantization_error():
    X, _ = _two_clusters(seed=3)
    som = SelfOrganizingMap(width=4, height=4, input_size=6, seed=42)
    som.train(X, epochs=1)
    before = som.quantization_error(X)
    som.train(X, epochs=15)
    after = som.quantization_error(X)
    assert after < before


def test_qe_history_decreases():
    X, _ = _two_clusters(seed=4)
    som = SelfOrganizingMap(width=4, height=4, input_size=6, seed=42)
    som.train(X, epochs=10)
    assert som.qe_history[-1] < som.qe_history[0]


def test_separated_clusters_reach_different_bmus():
    X, y = _two_clusters(seed=11)
    som = SelfOrganizingMap(width=5, height=5, input_size=6, seed=42)
    som.train(X, epochs=25)
    bmu0 = {som.bmu(x) for x, lab in zip(X, y) if lab == 0}
    bmu1 = {som.bmu(x) for x, lab in zip(X, y) if lab == 1}
    assert bmu0 != bmu1
    assert bmu0.isdisjoint(bmu1)


def test_save_load_roundtrip(tmp_path):
    X, _ = _two_clusters(seed=5)
    som = SelfOrganizingMap(width=4, height=3, input_size=6, seed=42)
    som.train(X, epochs=5)
    qe_before = som.quantization_error(X)

    path = som.save(tmp_path / "som.json")
    som2 = SelfOrganizingMap.load(path)

    assert som2.weights == som.weights
    assert math.isclose(som2.quantization_error(X), qe_before, rel_tol=1e-12)


def test_u_matrix_shape():
    som = SelfOrganizingMap(width=6, height=4, input_size=6, seed=42)
    som.train([[0.0] * 6, [1.0] * 6], epochs=1)
    u = som.u_matrix()
    assert len(u) == 4 and len(u[0]) == 6     # (height, width)


def test_hit_map_counts_all_inputs():
    X, _ = _two_clusters(seed=9)
    som = SelfOrganizingMap(width=4, height=4, input_size=6, seed=42)
    som.train(X, epochs=5)
    hits = som.hit_map(X)
    total = sum(sum(row) for row in hits)
    assert total == len(X)


def test_label_and_predict():
    X, y = _two_clusters(seed=8)
    som = SelfOrganizingMap(width=5, height=5, input_size=6, seed=42)
    som.train(X, epochs=20)
    som.fit_labels(X, y)
    acc = sum(som.predict(x) == lab for x, lab in zip(X, y)) / len(y)
    assert acc > 0.8                           # SOM labellisee separe bien 2 clusters
