"""Tests de la carte auto-organisatrice (SOM) from-scratch.

On verifie les proprietes fondamentales d'une SOM plutot que des valeurs
numeriques exactes (qui dependent du tirage aleatoire) :

- forme correcte de la grille de poids ;
- le BMU d'un vecteur egal a un poids est bien cette cellule ;
- le determinisme a seed fixe ;
- l'entrainement reduit l'erreur de quantification ;
- deux clusters bien separes finissent sur des BMU distincts ;
- save / load preserve exactement les poids ;
- formes de la U-matrix et de la hit-map ;
- decroissance du taux d'apprentissage et du rayon ;
- validation de la dimension des entrees.

L'API testee est celle de ``src.models.som.SelfOrganizingMap`` : grille
``width x height``, poids stockes comme liste de vecteurs Python, BMU renvoye
en coordonnees ``(x, y)``.
"""
import math
import random

import pytest

from src.models.som import SelfOrganizingMap


def _two_clusters(n_per_cluster=40, dim=6, seed=0):
    """Deux nuages gaussiens bien separes dans R^dim."""
    rng = random.Random(seed)
    a = [0.0] * dim
    b = [5.0] * dim
    X, y = [], []
    for _ in range(n_per_cluster):
        X.append([a[k] + rng.gauss(0, 0.3) for k in range(dim)])
        y.append(0)
        X.append([b[k] + rng.gauss(0, 0.3) for k in range(dim)])
        y.append(1)
    return X, y


def test_weight_grid_shape():
    som = SelfOrganizingMap(width=5, height=4, input_size=6, seed=42)
    som.train([[float(i)] * 6 for i in range(8)], epochs=1)
    assert len(som.weights) == 4 * 5
    assert all(len(w) == 6 for w in som.weights)


def test_bmu_of_exact_weight_is_that_cell():
    som = SelfOrganizingMap(width=3, height=3, input_size=4, seed=1)
    som.train([[float(i)] * 4 for i in range(6)], epochs=1)
    # On lit le poids d'une cellule connue et on verifie qu'il est son propre BMU.
    target_index = som._index(2, 1)
    w = list(som.weights[target_index])
    assert som.bmu(w) == som._coords(target_index)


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


def test_separated_clusters_reach_different_bmus():
    X, y = _two_clusters(seed=11)
    som = SelfOrganizingMap(width=5, height=5, input_size=6, seed=42)
    som.train(X, epochs=25)
    bmu_cluster0 = {som.bmu(x) for x, lab in zip(X, y) if lab == 0}
    bmu_cluster1 = {som.bmu(x) for x, lab in zip(X, y) if lab == 1}
    # Les deux clusters ne doivent pas se projeter exactement sur les memes cellules.
    assert bmu_cluster0 != bmu_cluster1
    assert bmu_cluster0.isdisjoint(bmu_cluster1)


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
    som.train([[float(i)] * 6 for i in range(8)], epochs=1)
    u = som.u_matrix()
    assert len(u) == 4 and len(u[0]) == 6


def test_hit_map_counts_all_inputs():
    X, _ = _two_clusters(seed=9)
    som = SelfOrganizingMap(width=4, height=4, input_size=6, seed=42)
    som.train(X, epochs=5)
    hits = som.hit_map(X)
    total = sum(sum(row) for row in hits)
    assert total == len(X)


def test_lr_and_radius_decay():
    som = SelfOrganizingMap(
        width=5, height=5, input_size=6, learning_rate=0.5, sigma=3.0, seed=42
    )
    lr0, r0 = som._decay(0, total=100)
    lr1, r1 = som._decay(99, total=100)
    assert lr1 < lr0
    assert r1 < r0


def test_input_dim_validation():
    som = SelfOrganizingMap(width=3, height=3, input_size=4, seed=1)
    som.train([[float(i)] * 4 for i in range(6)], epochs=1)
    with pytest.raises(ValueError):
        som.bmu([1.0, 2.0])  # mauvaise dimension
