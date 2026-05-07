"""Tests du classifieur hierarchique a deux etages.

Couvre la logique de cascade (predict / predict_proba) avec des modeles
factices, puis le round-trip save / load avec de vrais (mini) reseaux.
"""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

import pytest

from src.models.hierarchical import (
    CLASS_INDEX,
    INDEX_CLASS,
    HierarchicalClassifier,
)


class _FakeModel:
    """Modele factice qui retourne des probas hardcodees."""

    def __init__(self, p_class0: float, p_class1: float):
        self.p0, self.p1 = p_class0, p_class1

    def predict(self, x):
        return [self.p0, self.p1]


# --- Logique predict / predict_proba ---------------------------------

class TestCascadeLogic:
    def test_predict_normal(self):
        clf = HierarchicalClassifier(_FakeModel(0.8, 0.2), _FakeModel(0.5, 0.5))
        out = clf.predict([0.0])
        assert out["class"] == "NORMAL"
        assert out["confidence"] == pytest.approx(0.8)
        assert out["p_pneumonia"] == pytest.approx(0.2)

    def test_predict_pneumonia_virus(self):
        clf = HierarchicalClassifier(_FakeModel(0.1, 0.9), _FakeModel(0.7, 0.3))
        out = clf.predict([0.0])
        assert out["class"] == "PNEUMONIA-VIRUS"
        assert out["confidence_pneumonia"] == pytest.approx(0.9)
        assert out["confidence_subtype"] == pytest.approx(0.7)

    def test_predict_pneumonia_bacteria(self):
        clf = HierarchicalClassifier(_FakeModel(0.05, 0.95), _FakeModel(0.15, 0.85))
        out = clf.predict([0.0])
        assert out["class"] == "PNEUMONIA-BACTERIA"
        assert out["confidence_subtype"] == pytest.approx(0.85)

    def test_predict_proba_sums_to_one(self):
        cases = [
            (_FakeModel(0.8, 0.2), _FakeModel(0.5, 0.5)),
            (_FakeModel(0.1, 0.9), _FakeModel(0.7, 0.3)),
            (_FakeModel(0.05, 0.95), _FakeModel(0.15, 0.85)),
            (_FakeModel(0.5, 0.5), _FakeModel(0.5, 0.5)),
        ]
        for s1, s2 in cases:
            clf = HierarchicalClassifier(s1, s2)
            p = clf.predict_proba([0.0])
            assert math.isclose(sum(p), 1.0, abs_tol=1e-9)

    def test_predict_class_index_matches_predict(self):
        # Cas NORMAL doit donner index 0
        clf = HierarchicalClassifier(_FakeModel(0.9, 0.1), _FakeModel(0.5, 0.5))
        assert clf.predict_class_index([0.0]) == CLASS_INDEX["NORMAL"]

        # Cas VIRUS doit donner index 1
        clf = HierarchicalClassifier(_FakeModel(0.1, 0.9), _FakeModel(0.9, 0.1))
        assert clf.predict_class_index([0.0]) == CLASS_INDEX["PNEUMONIA-VIRUS"]

        # Cas BACTERIA doit donner index 2
        clf = HierarchicalClassifier(_FakeModel(0.1, 0.9), _FakeModel(0.1, 0.9))
        assert clf.predict_class_index([0.0]) == CLASS_INDEX["PNEUMONIA-BACTERIA"]

    def test_class_index_inversibility(self):
        # CLASS_INDEX et INDEX_CLASS sont reciproques
        for name, idx in CLASS_INDEX.items():
            assert INDEX_CLASS[idx] == name


# --- Round-trip save / load ------------------------------------------

class TestPersistence:
    def _make_mini_network(self, seed: int):
        """Mini reseau (un seul FC) pour tester save/load sans entrainement long.

        On passe par ``train_mnist.load_backend`` qui configure correctement
        sys.path pour les imports internes a cnn/.
        """
        import random
        random.seed(seed)
        import train_mnist
        backend = train_mnist.load_backend(use_numba=False)
        return backend["NeuralNetwork"](
            layers=[backend["FullyConnectedLayer"](input_size=4, output_size=2)],
            problem_type=backend["ProblemType"].MULTI_CLASS,
        )

    def test_save_load_roundtrip_preserves_predictions(self):
        s1 = self._make_mini_network(seed=1)
        s2 = self._make_mini_network(seed=2)
        clf = HierarchicalClassifier(s1, s2)

        x = [0.1, 0.2, 0.3, 0.4]
        proba_before = clf.predict_proba(x)

        with tempfile.TemporaryDirectory() as d:
            saved = clf.save(Path(d) / "cascade")
            assert (saved / "cascade_meta.json").exists()
            assert (saved / "stage1_normal_vs_pneumonia.json").exists()
            assert (saved / "stage2_virus_vs_bacteria.json").exists()

            clf2 = HierarchicalClassifier.load(saved)
            proba_after = clf2.predict_proba(x)

        for a, b in zip(proba_before, proba_after):
            assert math.isclose(a, b, abs_tol=1e-9)

    def test_load_missing_meta_raises(self):
        with tempfile.TemporaryDirectory() as d:
            with pytest.raises(FileNotFoundError):
                HierarchicalClassifier.load(Path(d) / "ne_existe_pas")

    def test_load_invalid_meta_type_raises(self):
        import json
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "bad"
            bad.mkdir()
            (bad / "cascade_meta.json").write_text(
                json.dumps({"type": "WrongType"}), encoding="utf-8"
            )
            with pytest.raises(ValueError, match="type de meta"):
                HierarchicalClassifier.load(bad)
