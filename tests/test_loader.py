"""Tests basiques du pipeline data unifié.

Couvre les modules ``src.dataset.{splits, balancing, augmentation, loader}``.

Les tests qui dépendent du dataset réel sont skipés automatiquement si
``data/chest_xray/`` n'existe pas — on peut donc lancer la suite n'importe
où sans avoir téléchargé les ~2.4 GB d'images.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
from PIL import Image

from src.dataset.augmentation import (
    AugmentationPipeline,
    list_available_augmentations,
)
from src.dataset.balancing import (
    compute_class_weights,
    oversample_minority,
    undersample_majority,
)
from src.dataset.splits import stratified_kfold, stratified_train_val_split


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIRS = [
    REPO_ROOT / "data" / "chest_Xray",
    REPO_ROOT / "data" / "chest_xray",
]
DATASET_PRESENT = any(p.exists() for p in DATA_DIRS)


# --- splits.py ----------------------------------------------------------

class TestSplits:
    def test_stratified_split_preserves_ratio(self):
        y = [0] * 100 + [1] * 300
        train_idx, val_idx = stratified_train_val_split(y, val_ratio=0.2, seed=42)
        assert len(train_idx) + len(val_idx) == len(y)
        # Les indices ne se chevauchent pas
        assert not (set(train_idx) & set(val_idx))
        # Ratio préservé : 25 % de classe 0
        n0_val = sum(1 for i in val_idx if y[i] == 0)
        assert abs(n0_val / len(val_idx) - 0.25) < 0.05

    def test_stratified_split_deterministic(self):
        y = [0] * 50 + [1] * 50
        a = stratified_train_val_split(y, val_ratio=0.2, seed=42)
        b = stratified_train_val_split(y, val_ratio=0.2, seed=42)
        assert a == b

    def test_stratified_kfold_each_sample_once(self):
        y = [0] * 40 + [1] * 60
        all_val: list[int] = []
        for train_idx, val_idx in stratified_kfold(y, k=5, seed=42):
            all_val.extend(val_idx)
            # Pas de chevauchement train / val
            assert not (set(train_idx) & set(val_idx))
        # Chaque échantillon dans val exactement une fois
        assert sorted(all_val) == list(range(len(y)))

    def test_stratified_kfold_invalid_k(self):
        with pytest.raises(ValueError):
            list(stratified_kfold([0, 1], k=1))


# --- balancing.py -------------------------------------------------------

class TestBalancing:
    def test_oversample_equalizes(self):
        X = list(range(10))
        y = [0] * 3 + [1] * 7
        Xb, yb = oversample_minority(X, y, seed=42, verbose=False)
        counts = Counter(yb)
        assert counts[0] == counts[1] == 7

    def test_undersample_equalizes(self):
        X = list(range(10))
        y = [0] * 3 + [1] * 7
        Xb, yb = undersample_majority(X, y, seed=42, verbose=False)
        counts = Counter(yb)
        assert counts[0] == counts[1] == 3

    def test_class_weights_inversely_proportional(self):
        y = [0] * 1341 + [1] * 3875
        w = compute_class_weights(y)
        # La classe minoritaire a le poids le plus élevé
        assert w[0] > w[1]
        # Vérification de la formule N / (n_classes * count[c])
        assert w[0] == pytest.approx(5216 / (2 * 1341))
        assert w[1] == pytest.approx(5216 / (2 * 3875))


# --- augmentation.py ----------------------------------------------------

class TestAugmentation:
    def setup_method(self) -> None:
        # Image de test 32x32 (gradient)
        self.img = Image.new("L", (32, 32))
        pixels = self.img.load()
        for x in range(32):
            for y in range(32):
                pixels[x, y] = (x + y) % 256

    def test_each_augmentation_preserves_size_and_mode(self):
        for name in list_available_augmentations():
            pipe = AugmentationPipeline([(name, {"p": 1.0})], seed=42)
            out = pipe(self.img)
            assert out.size == self.img.size
            assert out.mode == self.img.mode

    def test_pipeline_deterministic_with_seed(self):
        pipe1 = AugmentationPipeline([("rotation", {"max_angle": 10, "p": 1.0})], seed=42)
        pipe2 = AugmentationPipeline([("rotation", {"max_angle": 10, "p": 1.0})], seed=42)
        out1 = pipe1(self.img)
        out2 = pipe2(self.img)
        assert list(out1.getdata()) == list(out2.getdata())

    def test_horizontal_flip_forbidden(self):
        with pytest.raises(ValueError, match="interdite"):
            AugmentationPipeline([("horizontal_flip", {})])

    def test_vertical_flip_forbidden(self):
        with pytest.raises(ValueError, match="interdite"):
            AugmentationPipeline([("vertical_flip", {})])

    def test_unknown_aug_rejected(self):
        with pytest.raises(ValueError, match="inconnue"):
            AugmentationPipeline([("does_not_exist", {})])


# --- loader.py — tests qui dépendent du dataset ------------------------

@pytest.mark.skipif(not DATASET_PRESENT, reason="data/chest_xray/ absent")
class TestLoader:
    @pytest.fixture
    def root(self):
        for p in DATA_DIRS:
            if (p / "test").exists():
                return p / "test"
        pytest.skip("data/chest_xray/test absent")

    def test_flat_output_shape(self, root):
        from src.dataset.loader import PneumoniaDataset
        ds = PneumoniaDataset(root=root, image_size=64, output_format="flat", verbose=False)
        x, y = ds[0]
        assert isinstance(x, list)
        assert len(x) == 64 * 64
        assert all(0.0 <= v <= 1.0 for v in x)
        assert y in (0, 1)

    def test_tensor3d_output_shape(self, root):
        from src.dataset.loader import PneumoniaDataset
        ds = PneumoniaDataset(root=root, image_size=64, output_format="tensor3d", verbose=False)
        x, y = ds[0]
        assert len(x) == 1
        assert len(x[0]) == 64
        assert len(x[0][0]) == 64

    def test_pneumonia_only_subtype(self, root):
        from src.dataset.loader import PneumoniaDataset
        ds = PneumoniaDataset(
            root=root, image_size=32, output_format="flat",
            subset="pneumonia_only", label_mode="subtype", verbose=False,
        )
        labels = {ds[i][1] for i in range(min(50, len(ds)))}
        # Labels valides : 0 (VIRUS) ou 1 (BACTERIA)
        assert labels.issubset({0, 1})

    def test_subtype_requires_pneumonia_only(self, root):
        from src.dataset.loader import PneumoniaDataset
        with pytest.raises(ValueError):
            PneumoniaDataset(
                root=root, output_format="flat",
                subset="all", label_mode="subtype",
            )

    def test_oversample_balances(self, root):
        from src.dataset.loader import PneumoniaDataset
        ds = PneumoniaDataset(
            root=root, image_size=32, output_format="flat",
            balance_strategy="oversample", cache=False, verbose=False,
        )
        X, y = ds.load()
        counts = Counter(y)
        assert counts[0] == counts[1]
