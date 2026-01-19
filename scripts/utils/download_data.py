#!/usr/bin/env python3
"""
Download HuggingFace Chest X-Ray Datasets

Downloads the African Chest X-Ray dataset from HuggingFace and saves
images to local directory for training.

Usage:
    python download_hf_datasets.py
"""

import sys
from pathlib import Path
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def download_african_dataset():
    """
    Download the African Chest X-Ray dataset from HuggingFace.

    Dataset: electricsheepafrica/Multimodal-Chest-X-ray-dataset-for-Normal-and-Bacterial-Pneumonia-in-Africans
    - Total: 4,353 images
    - Labels: Normal (1,576), Pneumonia (2,777)
    """
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("Please install datasets: pip install datasets")
        sys.exit(1)

    output_dir = DATA_DIR / "chest_Xray_african"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create class directories
    normal_dir = output_dir / "NORMAL"
    pneumonia_dir = output_dir / "PNEUMONIA"
    normal_dir.mkdir(exist_ok=True)
    pneumonia_dir.mkdir(exist_ok=True)

    logger.info("Downloading African Chest X-Ray dataset from HuggingFace...")
    logger.info("This may take a few minutes...")

    try:
        dataset = load_dataset(
            "electricsheepafrica/Multimodal-Chest-X-ray-dataset-for-Normal-and-Bacterial-Pneumonia-in-Africans",
            split="train",
        )
    except Exception as e:
        logger.error(f"Failed to download dataset: {e}")
        sys.exit(1)

    logger.info(f"Downloaded {len(dataset)} samples")

    # Count existing files
    existing_normal = len(list(normal_dir.glob("*.png"))) + len(
        list(normal_dir.glob("*.jpg"))
    )
    existing_pneumonia = len(list(pneumonia_dir.glob("*.png"))) + len(
        list(pneumonia_dir.glob("*.jpg"))
    )

    if existing_normal + existing_pneumonia > 0:
        logger.info(
            f"Found existing files: {existing_normal} NORMAL, {existing_pneumonia} PNEUMONIA"
        )
        response = input("Files already exist. Overwrite? (y/N): ")
        if response.lower() != "y":
            logger.info("Skipping download. Using existing files.")
            return output_dir

    # Save images
    normal_count = 0
    pneumonia_count = 0

    for idx, sample in enumerate(tqdm(dataset, desc="Saving images")):
        try:
            # Get image and label
            image = sample.get("image")
            label = sample.get("label", sample.get("Label", None))

            if image is None:
                continue

            # Determine label (0=Normal, 1=Pneumonia or string labels)
            if isinstance(label, str):
                is_pneumonia = "pneumonia" in label.lower()
            else:
                is_pneumonia = label == 1

            # Save to appropriate directory
            if is_pneumonia:
                save_path = pneumonia_dir / f"african_{idx:05d}.png"
                pneumonia_count += 1
            else:
                save_path = normal_dir / f"african_{idx:05d}.png"
                normal_count += 1

            # Save image
            if hasattr(image, "save"):
                image.save(save_path)
            else:
                from PIL import Image

                Image.fromarray(image).save(save_path)

        except Exception as e:
            logger.warning(f"Error saving image {idx}: {e}")

    logger.info("\nDownload complete!")
    logger.info(f"  NORMAL: {normal_count} images")
    logger.info(f"  PNEUMONIA: {pneumonia_count} images")
    logger.info(f"  Total: {normal_count + pneumonia_count} images")
    logger.info(f"  Saved to: {output_dir}")

    return output_dir


def verify_dataset(data_dir: Path):
    """Verify the downloaded dataset."""
    normal_dir = data_dir / "NORMAL"
    pneumonia_dir = data_dir / "PNEUMONIA"

    normal_count = len(list(normal_dir.glob("*.png"))) + len(
        list(normal_dir.glob("*.jpg"))
    )
    pneumonia_count = len(list(pneumonia_dir.glob("*.png"))) + len(
        list(pneumonia_dir.glob("*.jpg"))
    )

    print(f"\n{'=' * 50}")
    print(f"DATASET VERIFICATION: {data_dir.name}")
    print(f"{'=' * 50}")
    print(f"  NORMAL: {normal_count} images")
    print(f"  PNEUMONIA: {pneumonia_count} images")
    print(f"  Total: {normal_count + pneumonia_count} images")

    if normal_count == 0 or pneumonia_count == 0:
        logger.warning("One or more classes have no images!")
        return False

    return True


if __name__ == "__main__":
    print("=" * 60)
    print("HuggingFace Chest X-Ray Dataset Downloader")
    print("=" * 60)

    # Download African dataset
    african_dir = download_african_dataset()

    # Verify
    verify_dataset(african_dir)

    print("\n" + "=" * 60)
    print("To train on combined datasets, use:")
    print("  python train_with_dashboard.py --dataset combined")
    print("=" * 60)
