import pytest
import numpy as np
from pathlib import Path
import sys

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.reproducibility import set_all_seeds

# `src.data` / `src.models` are not present on every branch (they land via the
# integration work). Skip the data-dependent tests instead of failing collection.
try:
    from src.data.preprocessing import ImagePreprocessor, DataAugmenter

    HAS_DATA_MODULE = True
except ImportError:
    ImagePreprocessor = DataAugmenter = None
    HAS_DATA_MODULE = False

needs_data = pytest.mark.skipif(
    not HAS_DATA_MODULE,
    reason="src.data.preprocessing is not available on this branch",
)


@pytest.fixture
def sample_image():
    """Create a dummy random image (256x256 RGB)."""
    return np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)


@pytest.fixture
def preprocessor():
    """Create a standard preprocessor."""
    return ImagePreprocessor(target_size=(224, 224), normalize=True)


@needs_data
class TestPreprocessing:
    def test_resize_shape(self, preprocessor, sample_image):
        """Test if resizing produces correct shape."""
        processed = preprocessor.resize(sample_image)
        assert processed.shape == (224, 224, 3)

    def test_normalization_minmax(self, preprocessor, sample_image):
        """Test minmax normalization range."""
        normalized = preprocessor.normalize_image(sample_image, mode="minmax")
        assert normalized.dtype == np.float32
        assert normalized.min() >= 0.0
        assert normalized.max() <= 1.0

    def test_normalization_imagenet(self, preprocessor, sample_image):
        """Test ImageNet normalization output type."""
        normalized = preprocessor.normalize_image(sample_image, mode="imagenet")
        assert normalized.dtype == np.float32
        # Values can be < 0 or > 1 after standardization, just check it runs
        assert normalized.shape == sample_image.shape


@pytest.fixture
def augmenter():
    return DataAugmenter(seed=42)


@needs_data
class TestAugmentation:
    def test_augmentation_shape(self, augmenter, sample_image):
        """Augmentation should not change output shape."""
        augmented = augmenter(sample_image)
        assert augmented.shape == sample_image.shape

    def test_reproducibility(self, sample_image):
        """Same seed should produce same augmentation."""
        aug1 = DataAugmenter(seed=123)
        img1 = aug1(sample_image.copy())

        aug2 = DataAugmenter(seed=123)
        img2 = aug2(sample_image.copy())

        np.testing.assert_array_equal(img1, img2)


class TestUtilities:
    def test_seed_setting(self):
        """Test if set_all_seeds works for numpy."""
        set_all_seeds(42)
        val1 = np.random.rand()

        set_all_seeds(42)
        val2 = np.random.rand()

        assert val1 == val2
