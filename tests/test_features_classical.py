"""Tests for the classical feature extraction pipeline."""

import sys
from pathlib import Path

import numpy as np
import pytest

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.classical import IMG_SIZE, extract_features, preprocess


@pytest.fixture
def gray_image():
    """A dummy grayscale image (uint8)."""
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, (200, 180), dtype=np.uint8)


def test_preprocess_preserves_shape_and_dtype(gray_image):
    out = preprocess(gray_image)
    assert out.shape == gray_image.shape
    assert out.dtype == np.uint8


def test_extract_features_returns_1d_vector(gray_image):
    features = extract_features(gray_image)
    assert features.ndim == 1
    assert features.shape[0] > 0
    assert np.isfinite(features).all()


def test_extract_features_is_deterministic(gray_image):
    f1 = extract_features(gray_image)
    f2 = extract_features(gray_image)
    np.testing.assert_array_equal(f1, f2)


def test_extract_features_constant_length_across_input_sizes():
    """Different input resolutions must yield the same feature length
    (everything is resized to IMG_SIZE internally)."""
    rng = np.random.default_rng(0)
    small = rng.integers(0, 256, (90, 90), dtype=np.uint8)
    large = rng.integers(0, 256, (400, 350), dtype=np.uint8)
    assert extract_features(small).shape == extract_features(large).shape


def test_img_size_is_positive():
    assert IMG_SIZE > 0
