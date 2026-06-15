"""
Classical feature extraction for chest X-ray pneumonia detection.

This module is the single source of truth for the handcrafted feature pipeline.
Both the training script (`scripts/training/train_classical.py`) and the Gradio
inference app (`scripts/viz/gradio_app.py`) import from here, so training and
inference can never drift apart.

Pipeline (per grayscale image):
    CLAHE contrast normalization
    -> multi-scale HOG (coarse 16x16 + fine 8x8 center crop)
    -> LBP texture histogram
    -> intensity histogram
    -> 4x4 zonal mean/std statistics
    -> global intensity statistics

These exact parameters reproduce the reference SVM result
(87% accuracy / AUC 0.93 on the Kaggle chest_xray test set).
"""

import os
from typing import List, Tuple

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

# Resolution the feature extractor operates at. Kept at 128 to match the
# reference pipeline; changing it changes the feature vector length and
# invalidates previously trained models.
IMG_SIZE = 128

# Class folder name -> binary label.
CLASS_LABELS = {"NORMAL": 0, "PNEUMONIA": 1}

# Accepted image extensions when scanning a dataset directory.
VALID_EXTENSIONS = (".jpeg", ".jpg", ".png")


def preprocess(img: np.ndarray) -> np.ndarray:
    """Apply CLAHE to normalize contrast across different X-ray sources.

    Args:
        img: Grayscale image as a 2D uint8 array.

    Returns:
        Contrast-normalized grayscale image.
    """
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)


def extract_features(img: np.ndarray) -> np.ndarray:
    """Extract the full handcrafted feature vector from a grayscale image.

    Args:
        img: Grayscale image as a 2D uint8 array.

    Returns:
        1D feature vector (concatenation of HOG, LBP, histogram, zonal and
        global statistics).
    """
    img = preprocess(img)
    resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    features: List[np.ndarray] = []

    # HOG at 16x16 cells (coarse structure).
    hog_16 = hog(
        resized,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        feature_vector=True,
    )
    features.append(hog_16)

    # HOG at 8x8 cells on center crop (fine structure).
    center = resized[32:96, 32:96]
    hog_8 = hog(
        center,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        feature_vector=True,
    )
    features.append(hog_8)

    # LBP for texture.
    lbp = local_binary_pattern(resized, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10), density=True)
    features.append(lbp_hist)

    # Intensity histogram.
    hist = cv2.calcHist([resized], [0], None, [32], [0, 256]).flatten()
    hist = hist / hist.sum()
    features.append(hist)

    # Zonal statistics (4x4 grid).
    zones: List[float] = []
    h, w = resized.shape
    for i in range(4):
        for j in range(4):
            zone = resized[i * h // 4 : (i + 1) * h // 4, j * w // 4 : (j + 1) * w // 4]
            zones.extend([zone.mean(), zone.std()])
    features.append(np.array(zones))

    # Global statistics.
    stats = np.array(
        [
            resized.mean(),
            resized.std(),
            np.median(resized),
            float(resized.min()),
            float(resized.max()),
            np.percentile(resized, 25),
            np.percentile(resized, 75),
        ]
    )
    features.append(stats)

    return np.concatenate(features)


def load_dataset(directory: str) -> Tuple[np.ndarray, np.ndarray]:
    """Extract features for every image in a ``NORMAL`` / ``PNEUMONIA`` directory.

    Args:
        directory: Path to a split directory containing ``NORMAL`` and
            ``PNEUMONIA`` subfolders.

    Returns:
        Tuple of (feature matrix, label vector).
    """
    features: List[np.ndarray] = []
    labels: List[int] = []

    for cls, label in CLASS_LABELS.items():
        cls_path = os.path.join(directory, cls)
        if not os.path.exists(cls_path):
            continue
        for img_name in sorted(os.listdir(cls_path)):
            if not img_name.lower().endswith(VALID_EXTENSIONS):
                continue
            img = cv2.imread(os.path.join(cls_path, img_name), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            features.append(extract_features(img))
            labels.append(label)

    return np.array(features), np.array(labels)
