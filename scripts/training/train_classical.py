#!/usr/bin/env python3
"""
Train and Save Best Model Script
Trains the best performing model (Logistic Regression with HOG features) on the dataset and saves it.

Usage:
    .venv/bin/python3 train_save_best.py
"""

import sys
import logging
from pathlib import Path

# Add src to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import config first to ensure directories are created
from src.utils.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    DATASET_CONFIG,
)
from src.data.loader import load_chest_xray_kaggle
from src.data.preprocessing import (
    ImagePreprocessor,
    cache_preprocessed_images,
    load_cached_images,
)
from src.training.pipeline import train_final_model

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    logger.info("loading and auditing data...")
    data_dir = RAW_DATA_DIR / DATASET_CONFIG.DATASET_A_NAME
    audit = load_chest_xray_kaggle(data_dir)
    images_info = audit.images

    # Optional: Use the same subset limit if you are strictly debugging WSL OOM
    # For a real "best model", you'd want the full dataset if possible.
    # Uncomment lines below to limit:
    # MAX_SAMPLES = 1500
    # logger.info(f"Limiting to {MAX_SAMPLES} samples for safety...")
    # images_info = images_info[:MAX_SAMPLES]

    # Preprocessing
    logger.info("Preprocessing data...")
    preprocessor = ImagePreprocessor(target_size=(224, 224))

    # Check if cache exists or create it
    cache_dir = PROCESSED_DATA_DIR / "preprocessed_cache"
    # Note: Use a distinct cache name if you changed dataset size or logic
    cache_name = f"{DATASET_CONFIG.DATASET_A_NAME}_best_model_224x224"

    filepaths = [img.filepath for img in images_info]
    labels = [img.label for img in images_info]

    cache_preprocessed_images(
        filepaths=filepaths,
        labels=labels,
        preprocessor=preprocessor,
        cache_dir=cache_dir,
        cache_name=cache_name,
    )

    images, labels = load_cached_images(cache_dir=cache_dir, cache_name=cache_name)

    # Train and Save
    model_name = "logistic_regression"
    feature_type = "hog"
    save_path = MODELS_DIR / "classical" / f"{model_name}_{feature_type}.joblib"

    logger.info(f"Training final {model_name} model with {feature_type} features...")
    pipeline, _ = train_final_model(
        images=list(images),
        labels=labels,
        model_name=model_name,
        feature_type=feature_type,
        use_pca=False,
        cv_for_params=True,  # Perform CV to find best C param
        save_path=save_path,
    )

    logger.info(f"DONE! Model saved to: {save_path}")
    logger.info("You can now run inference using:")
    logger.info(
        f"python inference.py --image data/raw/input.jpg --model {save_path} --type sklearn"
    )


if __name__ == "__main__":
    main()
