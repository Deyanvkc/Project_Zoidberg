"""
Feature extraction module for the CAD pneumonia detection pipeline.
Implements HOG, LBP, and other feature extraction methods for classical ML.
"""

import logging
from pathlib import Path
from typing import Tuple, Optional, List, Dict, Any
import numpy as np
from tqdm import tqdm
import joblib

from .config import FEATURE_CONFIG, PREPROCESS_CONFIG

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HOGExtractor:
    """
    Histogram of Oriented Gradients (HOG) feature extractor.

    HOG captures edge/gradient structure which is useful for
    detecting patterns in chest X-rays.
    """

    def __init__(
        self,
        orientations: int = FEATURE_CONFIG.HOG_ORIENTATIONS,
        pixels_per_cell: Tuple[int, int] = FEATURE_CONFIG.HOG_PIXELS_PER_CELL,
        cells_per_block: Tuple[int, int] = FEATURE_CONFIG.HOG_CELLS_PER_BLOCK,
        block_norm: str = FEATURE_CONFIG.HOG_BLOCK_NORM,
        visualize: bool = False,
    ):
        """
        Initialize HOG extractor.

        Args:
            orientations: Number of orientation bins.
            pixels_per_cell: Size of a cell in pixels.
            cells_per_block: Number of cells in each block.
            block_norm: Block normalization method.
            visualize: Whether to return visualization image.
        """
        self.orientations = orientations
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block
        self.block_norm = block_norm
        self.visualize = visualize

        self.feature_dim = None  # Set after first extraction

    def _ensure_grayscale(self, img: np.ndarray) -> np.ndarray:
        """Convert to grayscale if needed."""
        if len(img.shape) == 3:
            import cv2

            return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return img

    def extract(self, img: np.ndarray) -> np.ndarray:
        """
        Extract HOG features from an image.

        Args:
            img: Input image (grayscale or RGB).

        Returns:
            HOG feature vector.
        """
        from skimage.feature import hog

        # Ensure grayscale
        img = self._ensure_grayscale(img)

        # Ensure uint8
        if img.dtype == np.float32 or img.dtype == np.float64:
            if img.max() <= 1.0:
                img = (img * 255).astype(np.uint8)
            else:
                img = img.astype(np.uint8)

        # Extract HOG features
        if self.visualize:
            features, hog_image = hog(
                img,
                orientations=self.orientations,
                pixels_per_cell=self.pixels_per_cell,
                cells_per_block=self.cells_per_block,
                block_norm=self.block_norm,
                visualize=True,
                feature_vector=True,
            )
            return features, hog_image
        else:
            features = hog(
                img,
                orientations=self.orientations,
                pixels_per_cell=self.pixels_per_cell,
                cells_per_block=self.cells_per_block,
                block_norm=self.block_norm,
                visualize=False,
                feature_vector=True,
            )

            if self.feature_dim is None:
                self.feature_dim = len(features)
                logger.info(f"HOG feature dimension: {self.feature_dim}")

            return features

    def extract_batch(self, images: List[np.ndarray]) -> np.ndarray:
        """
        Extract HOG features from a batch of images.

        Args:
            images: List of images.

        Returns:
            Feature matrix (n_samples, n_features).
        """
        features = []
        for img in tqdm(images, desc="Extracting HOG features"):
            features.append(self.extract(img))
        return np.array(features)

    def get_params(self) -> Dict[str, Any]:
        """Get extractor parameters."""
        return {
            "orientations": self.orientations,
            "pixels_per_cell": self.pixels_per_cell,
            "cells_per_block": self.cells_per_block,
            "block_norm": self.block_norm,
            "feature_dim": self.feature_dim,
        }


class LBPExtractor:
    """
    Local Binary Pattern (LBP) feature extractor.

    LBP captures local texture patterns which can help distinguish
    between normal and abnormal lung tissue.
    """

    def __init__(
        self,
        n_points: int = FEATURE_CONFIG.LBP_NUM_POINTS,
        radius: int = FEATURE_CONFIG.LBP_RADIUS,
        method: str = FEATURE_CONFIG.LBP_METHOD,
        n_bins: Optional[int] = None,
    ):
        """
        Initialize LBP extractor.

        Args:
            n_points: Number of circularly symmetric neighbor points.
            radius: Radius of circle (spatial resolution).
            method: LBP method ('default', 'ror', 'uniform', 'var').
            n_bins: Number of histogram bins (auto if None).
        """
        self.n_points = n_points
        self.radius = radius
        self.method = method

        # Auto-compute number of bins for uniform LBP
        if n_bins is None:
            if method == "uniform":
                self.n_bins = n_points + 2
            else:
                self.n_bins = 2**n_points
        else:
            self.n_bins = n_bins

        self.feature_dim = self.n_bins

    def _ensure_grayscale(self, img: np.ndarray) -> np.ndarray:
        """Convert to grayscale if needed."""
        if len(img.shape) == 3:
            import cv2

            return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return img

    def extract(self, img: np.ndarray) -> np.ndarray:
        """
        Extract LBP histogram features from an image.

        Args:
            img: Input image.

        Returns:
            LBP histogram feature vector.
        """
        from skimage.feature import local_binary_pattern

        # Ensure grayscale
        img = self._ensure_grayscale(img)

        # Ensure uint8
        if img.dtype == np.float32 or img.dtype == np.float64:
            if img.max() <= 1.0:
                img = (img * 255).astype(np.uint8)
            else:
                img = img.astype(np.uint8)

        # Compute LBP
        lbp = local_binary_pattern(
            img, P=self.n_points, R=self.radius, method=self.method
        )

        # Compute histogram
        hist, _ = np.histogram(
            lbp.ravel(), bins=self.n_bins, range=(0, self.n_bins), density=True
        )

        return hist.astype(np.float32)

    def extract_batch(self, images: List[np.ndarray]) -> np.ndarray:
        """Extract LBP features from a batch of images."""
        features = []
        for img in tqdm(images, desc="Extracting LBP features"):
            features.append(self.extract(img))
        return np.array(features)

    def get_params(self) -> Dict[str, Any]:
        """Get extractor parameters."""
        return {
            "n_points": self.n_points,
            "radius": self.radius,
            "method": self.method,
            "n_bins": self.n_bins,
            "feature_dim": self.feature_dim,
        }


class RawPixelExtractor:
    """
    Raw pixel feature extractor (baseline).

    Uses flattened, downsampled pixel values as features.
    Simple but provides a baseline for comparison.
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = PREPROCESS_CONFIG.TINY_IMAGE_SIZE,
        grayscale: bool = True,
    ):
        """
        Initialize raw pixel extractor.

        Args:
            target_size: Size to downsample images to.
            grayscale: Whether to convert to grayscale.
        """
        self.target_size = target_size
        self.grayscale = grayscale

        if grayscale:
            self.feature_dim = target_size[0] * target_size[1]
        else:
            self.feature_dim = target_size[0] * target_size[1] * 3

    def extract(self, img: np.ndarray) -> np.ndarray:
        """
        Extract raw pixel features.

        Args:
            img: Input image.

        Returns:
            Flattened pixel values.
        """
        import cv2

        # Convert to grayscale if needed
        if self.grayscale and len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        # Resize to target size
        img = cv2.resize(img, self.target_size)

        # Normalize to [0, 1]
        if img.dtype == np.uint8:
            img = img.astype(np.float32) / 255.0

        # Flatten
        return img.flatten()

    def extract_batch(self, images: List[np.ndarray]) -> np.ndarray:
        """Extract raw pixel features from a batch of images."""
        features = []
        for img in tqdm(images, desc="Extracting raw pixels"):
            features.append(self.extract(img))
        return np.array(features)

    def get_params(self) -> Dict[str, Any]:
        """Get extractor parameters."""
        return {
            "target_size": self.target_size,
            "grayscale": self.grayscale,
            "feature_dim": self.feature_dim,
        }


class CombinedFeatureExtractor:
    """
    Combines multiple feature extractors.
    """

    def __init__(
        self, extractors: List[Tuple[str, Any]], weights: Optional[List[float]] = None
    ):
        """
        Initialize combined extractor.

        Args:
            extractors: List of (name, extractor) tuples.
            weights: Optional weights for each feature set.
        """
        self.extractors = extractors
        self.weights = weights or [1.0] * len(extractors)

        # Compute total feature dimension
        self.feature_dim = sum(
            ext.feature_dim
            for _, ext in extractors
            if hasattr(ext, "feature_dim") and ext.feature_dim is not None
        )

    def extract(self, img: np.ndarray) -> np.ndarray:
        """Extract combined features."""
        features = []
        for (name, extractor), weight in zip(self.extractors, self.weights):
            feat = extractor.extract(img)
            features.append(feat * weight)
        return np.concatenate(features)

    def extract_batch(self, images: List[np.ndarray]) -> np.ndarray:
        """Extract combined features from a batch."""
        features = []
        for img in tqdm(images, desc="Extracting combined features"):
            features.append(self.extract(img))
        return np.array(features)

    def get_params(self) -> Dict[str, Any]:
        """Get extractor parameters."""
        params = {"n_extractors": len(self.extractors)}
        for name, extractor in self.extractors:
            params[name] = extractor.get_params()
        return params


class PCAReducer:
    """
    PCA dimensionality reduction for features.
    """

    def __init__(
        self,
        n_components: Optional[int] = FEATURE_CONFIG.PCA_N_COMPONENTS,
        variance_threshold: float = FEATURE_CONFIG.PCA_VARIANCE_THRESHOLD,
        max_components: int = FEATURE_CONFIG.PCA_MAX_COMPONENTS,
    ):
        """
        Initialize PCA reducer.

        Args:
            n_components: Number of components (None = auto).
            variance_threshold: Minimum variance to retain.
            max_components: Maximum number of components.
        """
        self.n_components = n_components
        self.variance_threshold = variance_threshold
        self.max_components = max_components
        self.pca = None
        self.scaler = None
        self.is_fitted = False

    def fit(self, X: np.ndarray) -> "PCAReducer":
        """
        Fit PCA on training data.

        Args:
            X: Feature matrix (n_samples, n_features).

        Returns:
            Self.
        """
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        # Scale features first
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        # Determine number of components
        if self.n_components is None:
            # Use variance threshold
            pca_full = PCA()
            pca_full.fit(X_scaled)

            cumsum = np.cumsum(pca_full.explained_variance_ratio_)
            n_components = np.searchsorted(cumsum, self.variance_threshold) + 1
            n_components = min(n_components, self.max_components)

            logger.info(
                f"Auto-selected {n_components} PCA components "
                f"({self.variance_threshold * 100:.0f}% variance)"
            )
        else:
            n_components = self.n_components

        # Fit final PCA
        self.pca = PCA(n_components=n_components)
        self.pca.fit(X_scaled)

        self.is_fitted = True
        logger.info(f"PCA fitted: {X.shape[1]} -> {n_components} dimensions")
        logger.info(
            f"Explained variance: {sum(self.pca.explained_variance_ratio_) * 100:.1f}%"
        )

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform features using fitted PCA.

        Args:
            X: Feature matrix.

        Returns:
            Reduced feature matrix.
        """
        if not self.is_fitted:
            raise RuntimeError("PCA not fitted. Call fit() first.")

        X_scaled = self.scaler.transform(X)
        return self.pca.transform(X_scaled)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit and transform in one step."""
        self.fit(X)
        return self.transform(X)

    def get_explained_variance(self) -> np.ndarray:
        """Get explained variance ratio per component."""
        if not self.is_fitted:
            raise RuntimeError("PCA not fitted.")
        return self.pca.explained_variance_ratio_

    def get_cumulative_variance(self) -> np.ndarray:
        """Get cumulative explained variance."""
        return np.cumsum(self.get_explained_variance())

    def get_params(self) -> Dict[str, Any]:
        """Get reducer parameters."""
        params = {
            "n_components": self.n_components,
            "variance_threshold": self.variance_threshold,
            "max_components": self.max_components,
        }
        if self.is_fitted:
            params["actual_components"] = self.pca.n_components_
            params["explained_variance"] = float(
                sum(self.pca.explained_variance_ratio_)
            )
        return params

    def save(self, filepath: Path) -> None:
        """Save fitted PCA to disk."""
        if not self.is_fitted:
            raise RuntimeError("PCA not fitted.")

        joblib.dump(
            {"pca": self.pca, "scaler": self.scaler, "params": self.get_params()},
            filepath,
        )
        logger.info(f"PCA saved to {filepath}")

    def load(self, filepath: Path) -> "PCAReducer":
        """Load fitted PCA from disk."""
        data = joblib.load(filepath)
        self.pca = data["pca"]
        self.scaler = data["scaler"]
        self.is_fitted = True
        logger.info(f"PCA loaded from {filepath}")
        return self


def cache_features(
    images: List[np.ndarray],
    extractor: Any,
    cache_path: Path,
    force_recompute: bool = False,
) -> np.ndarray:
    """
    Extract and cache features to disk.

    Args:
        images: List of images.
        extractor: Feature extractor.
        cache_path: Path to cache file.
        force_recompute: Whether to force recomputation.

    Returns:
        Feature matrix.
    """
    cache_path = Path(cache_path)

    if cache_path.exists() and not force_recompute:
        logger.info(f"Loading cached features from {cache_path}")
        return np.load(cache_path)

    # Extract features
    features = extractor.extract_batch(images)

    # Cache to disk
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, features)
    logger.info(f"Features cached to {cache_path}")

    return features


def get_feature_extractor(method: str, **kwargs) -> Any:
    """
    Factory function to get a feature extractor.

    Args:
        method: Feature extraction method ('hog', 'lbp', 'raw', 'combined').
        **kwargs: Additional arguments for the extractor.

    Returns:
        Feature extractor instance.
    """
    extractors = {"hog": HOGExtractor, "lbp": LBPExtractor, "raw": RawPixelExtractor}

    if method.lower() not in extractors:
        raise ValueError(
            f"Unknown method: {method}. Available: {list(extractors.keys())}"
        )

    return extractors[method.lower()](**kwargs)


if __name__ == "__main__":
    # Example usage
    print("Feature extraction module")

    # Create sample image
    sample_img = np.random.randint(0, 256, (64, 64), dtype=np.uint8)

    # Test HOG
    hog = HOGExtractor()
    hog_features = hog.extract(sample_img)
    print(f"HOG features shape: {hog_features.shape}")

    # Test LBP
    lbp = LBPExtractor()
    lbp_features = lbp.extract(sample_img)
    print(f"LBP features shape: {lbp_features.shape}")

    # Test raw pixels
    raw = RawPixelExtractor(target_size=(16, 16))
    raw_features = raw.extract(sample_img)
    print(f"Raw pixel features shape: {raw_features.shape}")
