"""Feature extraction package for classical ML models."""

from src.features.classical import (
    IMG_SIZE,
    preprocess,
    extract_features,
    load_dataset,
)

__all__ = ["IMG_SIZE", "preprocess", "extract_features", "load_dataset"]
