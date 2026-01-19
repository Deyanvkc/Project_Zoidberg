"""
Data loading module for the CAD pneumonia detection pipeline.
Handles loading, auditing, and organizing chest X-ray datasets.
"""

import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from .config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SPLITS_DIR,
    DATASET_CONFIG,
)
from .utils_repro import compute_file_hash, set_all_seeds

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ImageInfo:
    """Information about a single image."""

    filepath: Path
    label: int
    label_name: str
    width: int
    height: int
    file_hash: str
    patient_id: Optional[str] = None
    dataset_name: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "filepath": str(self.filepath),
            "label": self.label,
            "label_name": self.label_name,
            "width": self.width,
            "height": self.height,
            "file_hash": self.file_hash,
            "patient_id": self.patient_id,
            "dataset_name": self.dataset_name,
        }


@dataclass
class DatasetAudit:
    """Audit results for a dataset."""

    dataset_name: str
    total_images: int
    class_distribution: Dict[str, int]
    resolution_stats: Dict[str, Any]
    duplicate_count: int
    corrupt_count: int
    missing_count: int
    images: List[ImageInfo]

    def summary(self) -> str:
        """Generate a summary string."""
        lines = [
            f"\n{'=' * 60}",
            f"DATASET AUDIT: {self.dataset_name}",
            f"{'=' * 60}",
            f"Total images: {self.total_images}",
            "\nClass distribution:",
        ]
        for label, count in self.class_distribution.items():
            pct = 100 * count / self.total_images if self.total_images > 0 else 0
            lines.append(f"  {label}: {count} ({pct:.1f}%)")

        lines.extend(
            [
                "\nResolution statistics:",
                f"  Min: {self.resolution_stats.get('min_width', 'N/A')}x{self.resolution_stats.get('min_height', 'N/A')}",
                f"  Max: {self.resolution_stats.get('max_width', 'N/A')}x{self.resolution_stats.get('max_height', 'N/A')}",
                f"  Mean: {self.resolution_stats.get('mean_width', 'N/A'):.0f}x{self.resolution_stats.get('mean_height', 'N/A'):.0f}",
                "\nData quality:",
                f"  Duplicates: {self.duplicate_count}",
                f"  Corrupt files: {self.corrupt_count}",
                f"  Missing files: {self.missing_count}",
                f"{'=' * 60}\n",
            ]
        )
        return "\n".join(lines)


def extract_patient_id_from_filename(filename: str) -> Optional[str]:
    """
    Extract patient ID from filename if possible.

    Different datasets have different naming conventions:
    - Kaggle chest_xray: person{ID}_{virus/bacteria}.jpeg
    - RSNA: patient ID in metadata
    - NIH: patient ID in metadata

    Args:
        filename: Image filename.

    Returns:
        Patient ID if extractable, None otherwise.
    """
    # Try to extract from common patterns
    name = Path(filename).stem

    # Pattern: person123_virus.jpeg or person123_bacteria.jpeg
    if name.startswith("person"):
        parts = name.split("_")
        if parts:
            # Extract numeric ID
            patient_id = "".join(filter(str.isdigit, parts[0]))
            if patient_id:
                return patient_id

    # Pattern: XXXXX_YYYYY (general ID pattern)
    if "_" in name:
        return name.split("_")[0]

    return None


def load_chest_xray_kaggle(
    data_dir: Path, compute_hashes: bool = True, max_per_class: Optional[int] = None
) -> DatasetAudit:
    """
    Load the Kaggle Chest X-Ray Images (Pneumonia) dataset.

    Expected structure:
    data_dir/
        train/
            NORMAL/
            PNEUMONIA/
        test/
            NORMAL/
            PNEUMONIA/
        val/
            NORMAL/
            PNEUMONIA/

    Args:
        data_dir: Root directory of the dataset.
        compute_hashes: Whether to compute file hashes for deduplication.
        max_per_class: Maximum images per class (for debugging).

    Returns:
        DatasetAudit object with all image information.
    """
    logger.info(f"Loading Kaggle Chest X-Ray dataset from {data_dir}")

    images: List[ImageInfo] = []
    class_counts = defaultdict(int)
    widths, heights = [], []
    corrupt_count = 0
    hash_to_files: Dict[str, List[str]] = defaultdict(list)

    # Label mapping (binary classification)
    label_map = DATASET_CONFIG.BINARY_LABELS

    # Process all splits
    for split in ["train", "val", "test"]:
        split_dir = data_dir / split
        if not split_dir.exists():
            logger.warning(f"Split directory not found: {split_dir}")
            continue

        for label_name in ["NORMAL", "PNEUMONIA"]:
            label_dir = split_dir / label_name
            if not label_dir.exists():
                logger.warning(f"Label directory not found: {label_dir}")
                continue

            label = label_map[label_name]

            # Get all image files
            image_files = []
            for ext in DATASET_CONFIG.VALID_EXTENSIONS:
                image_files.extend(label_dir.glob(f"*{ext}"))
                image_files.extend(label_dir.glob(f"*{ext.upper()}"))

            # Sort for reproducibility
            image_files = sorted(set(image_files))

            # Limit if specified
            if max_per_class is not None:
                image_files = image_files[:max_per_class]

            for img_path in tqdm(
                image_files, desc=f"Loading {split}/{label_name}", leave=False
            ):
                try:
                    # Load image to get dimensions
                    with Image.open(img_path) as img:
                        width, height = img.size

                    # Compute hash for deduplication
                    file_hash = ""
                    if compute_hashes:
                        file_hash = compute_file_hash(img_path)
                        hash_to_files[file_hash].append(str(img_path))

                    # Extract patient ID
                    patient_id = extract_patient_id_from_filename(img_path.name)

                    # Create image info
                    img_info = ImageInfo(
                        filepath=img_path,
                        label=label,
                        label_name=label_name,
                        width=width,
                        height=height,
                        file_hash=file_hash,
                        patient_id=patient_id,
                        dataset_name="chest_xray_kaggle",
                    )

                    images.append(img_info)
                    class_counts[label_name] += 1
                    widths.append(width)
                    heights.append(height)

                except Exception as e:
                    logger.warning(f"Error loading {img_path}: {e}")
                    corrupt_count += 1

    # Count duplicates
    duplicate_count = sum(
        len(files) - 1 for files in hash_to_files.values() if len(files) > 1
    )

    # Resolution statistics
    resolution_stats = {}
    if widths and heights:
        resolution_stats = {
            "min_width": min(widths),
            "max_width": max(widths),
            "mean_width": np.mean(widths),
            "std_width": np.std(widths),
            "min_height": min(heights),
            "max_height": max(heights),
            "mean_height": np.mean(heights),
            "std_height": np.std(heights),
        }

    audit = DatasetAudit(
        dataset_name="chest_xray_kaggle",
        total_images=len(images),
        class_distribution=dict(class_counts),
        resolution_stats=resolution_stats,
        duplicate_count=duplicate_count,
        corrupt_count=corrupt_count,
        missing_count=0,
        images=images,
    )

    logger.info(audit.summary())
    return audit


def load_dataset_from_folder(
    data_dir: Path,
    dataset_name: str,
    label_map: Dict[str, int],
    compute_hashes: bool = True,
    max_per_class: Optional[int] = None,
) -> DatasetAudit:
    """
    Generic loader for image classification datasets organized as folders.

    Expected structure:
    data_dir/
        class1/
            image1.jpg
            image2.jpg
        class2/
            image3.jpg
            ...

    Args:
        data_dir: Root directory of the dataset.
        dataset_name: Name for the dataset.
        label_map: Mapping from folder names to integer labels.
        compute_hashes: Whether to compute file hashes.
        max_per_class: Maximum images per class.

    Returns:
        DatasetAudit object.
    """
    logger.info(f"Loading dataset {dataset_name} from {data_dir}")

    images: List[ImageInfo] = []
    class_counts = defaultdict(int)
    widths, heights = [], []
    corrupt_count = 0
    hash_to_files: Dict[str, List[str]] = defaultdict(list)

    for label_name, label in label_map.items():
        label_dir = data_dir / label_name
        if not label_dir.exists():
            logger.warning(f"Directory not found: {label_dir}")
            continue

        # Get all image files
        image_files = []
        for ext in DATASET_CONFIG.VALID_EXTENSIONS:
            image_files.extend(label_dir.glob(f"*{ext}"))
            image_files.extend(label_dir.glob(f"*{ext.upper()}"))

        image_files = sorted(set(image_files))

        if max_per_class is not None:
            image_files = image_files[:max_per_class]

        for img_path in tqdm(image_files, desc=f"Loading {label_name}", leave=False):
            try:
                with Image.open(img_path) as img:
                    width, height = img.size

                file_hash = ""
                if compute_hashes:
                    file_hash = compute_file_hash(img_path)
                    hash_to_files[file_hash].append(str(img_path))

                patient_id = extract_patient_id_from_filename(img_path.name)

                img_info = ImageInfo(
                    filepath=img_path,
                    label=label,
                    label_name=label_name,
                    width=width,
                    height=height,
                    file_hash=file_hash,
                    patient_id=patient_id,
                    dataset_name=dataset_name,
                )

                images.append(img_info)
                class_counts[label_name] += 1
                widths.append(width)
                heights.append(height)

            except Exception as e:
                logger.warning(f"Error loading {img_path}: {e}")
                corrupt_count += 1

    duplicate_count = sum(
        len(files) - 1 for files in hash_to_files.values() if len(files) > 1
    )

    resolution_stats = {}
    if widths and heights:
        resolution_stats = {
            "min_width": min(widths),
            "max_width": max(widths),
            "mean_width": np.mean(widths),
            "std_width": np.std(widths),
            "min_height": min(heights),
            "max_height": max(heights),
            "mean_height": np.mean(heights),
            "std_height": np.std(heights),
        }

    audit = DatasetAudit(
        dataset_name=dataset_name,
        total_images=len(images),
        class_distribution=dict(class_counts),
        resolution_stats=resolution_stats,
        duplicate_count=duplicate_count,
        corrupt_count=corrupt_count,
        missing_count=0,
        images=images,
    )

    logger.info(audit.summary())
    return audit


def remove_duplicates(
    images: List[ImageInfo], by_hash: bool = True, by_patient: bool = False
) -> List[ImageInfo]:
    """
    Remove duplicate images from the dataset.

    Args:
        images: List of ImageInfo objects.
        by_hash: Remove duplicates based on file hash.
        by_patient: Keep only one image per patient.

    Returns:
        Deduplicated list of ImageInfo objects.
    """
    if by_hash:
        seen_hashes = set()
        unique_images = []

        for img in images:
            if img.file_hash not in seen_hashes:
                seen_hashes.add(img.file_hash)
                unique_images.append(img)

        removed = len(images) - len(unique_images)
        if removed > 0:
            logger.info(f"Removed {removed} duplicate images by hash")

        images = unique_images

    if by_patient:
        patient_images = defaultdict(list)
        no_patient_id = []

        for img in images:
            if img.patient_id:
                patient_images[img.patient_id].append(img)
            else:
                no_patient_id.append(img)

        # Keep one image per patient (the first one)
        unique_images = [imgs[0] for imgs in patient_images.values()]
        unique_images.extend(no_patient_id)

        removed = len(images) - len(unique_images)
        if removed > 0:
            logger.info(f"Removed {removed} duplicate images by patient")

        images = unique_images

    return images


def create_dataframe(images: List[ImageInfo]) -> pd.DataFrame:
    """
    Create a pandas DataFrame from image information.

    Args:
        images: List of ImageInfo objects.

    Returns:
        DataFrame with image information.
    """
    data = [img.to_dict() for img in images]
    df = pd.DataFrame(data)
    return df


def split_by_patient(
    images: List[ImageInfo],
    test_size: float = 0.2,
    val_size: float = 0.1,
    seed: int = 42,
    stratify: bool = True,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Split dataset by patient ID to prevent data leakage.

    Args:
        images: List of ImageInfo objects.
        test_size: Proportion of patients for test set.
        val_size: Proportion of patients for validation set.
        seed: Random seed.
        stratify: Whether to stratify by label.

    Returns:
        Tuple of (train_indices, val_indices, test_indices).
    """
    set_all_seeds(seed)

    # Group images by patient
    patient_images = defaultdict(list)
    no_patient = []

    for idx, img in enumerate(images):
        if img.patient_id:
            patient_images[img.patient_id].append(idx)
        else:
            no_patient.append(idx)

    patients = list(patient_images.keys())

    if stratify:
        # Get dominant label for each patient (for stratification)
        from collections import Counter

        patient_labels = {}
        for patient, indices in patient_images.items():
            labels = [images[i].label for i in indices]
            patient_labels[patient] = Counter(labels).most_common(1)[0][0]

        # Separate patients by label
        patients_by_label = defaultdict(list)
        for patient in patients:
            patients_by_label[patient_labels[patient]].append(patient)

        # Split each label group
        train_patients, val_patients, test_patients = [], [], []

        for label, label_patients in patients_by_label.items():
            np.random.shuffle(label_patients)

            n_test = max(1, int(len(label_patients) * test_size))
            n_val = max(1, int(len(label_patients) * val_size))

            test_patients.extend(label_patients[:n_test])
            val_patients.extend(label_patients[n_test : n_test + n_val])
            train_patients.extend(label_patients[n_test + n_val :])
    else:
        np.random.shuffle(patients)
        n_test = int(len(patients) * test_size)
        n_val = int(len(patients) * val_size)

        test_patients = patients[:n_test]
        val_patients = patients[n_test : n_test + n_val]
        train_patients = patients[n_test + n_val :]

    # Convert patient splits to image indices
    train_indices = []
    val_indices = []
    test_indices = []

    for patient in train_patients:
        train_indices.extend(patient_images[patient])
    for patient in val_patients:
        val_indices.extend(patient_images[patient])
    for patient in test_patients:
        test_indices.extend(patient_images[patient])

    # Handle images without patient ID (split randomly)
    if no_patient:
        np.random.shuffle(no_patient)
        n_test = int(len(no_patient) * test_size)
        n_val = int(len(no_patient) * val_size)

        test_indices.extend(no_patient[:n_test])
        val_indices.extend(no_patient[n_test : n_test + n_val])
        train_indices.extend(no_patient[n_test + n_val :])

    logger.info(
        f"Split by patient: train={len(train_indices)}, "
        f"val={len(val_indices)}, test={len(test_indices)}"
    )

    return train_indices, val_indices, test_indices


def split_stratified(
    images: List[ImageInfo],
    test_size: float = 0.2,
    val_size: float = 0.1,
    seed: int = 42,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Stratified split of dataset.

    Args:
        images: List of ImageInfo objects.
        test_size: Proportion for test set.
        val_size: Proportion for validation set.
        seed: Random seed.

    Returns:
        Tuple of (train_indices, val_indices, test_indices).
    """
    from sklearn.model_selection import train_test_split

    set_all_seeds(seed)

    indices = list(range(len(images)))
    labels = [img.label for img in images]

    # First split: train+val vs test
    train_val_idx, test_idx = train_test_split(
        indices, test_size=test_size, random_state=seed, stratify=labels
    )

    # Second split: train vs val
    train_val_labels = [labels[i] for i in train_val_idx]
    relative_val_size = val_size / (1 - test_size)

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=relative_val_size,
        random_state=seed,
        stratify=train_val_labels,
    )

    logger.info(
        f"Stratified split: train={len(train_idx)}, "
        f"val={len(val_idx)}, test={len(test_idx)}"
    )

    return train_idx, val_idx, test_idx


def save_split_indices(
    train_indices: List[int],
    val_indices: List[int],
    test_indices: List[int],
    split_name: str,
    save_dir: Path = SPLITS_DIR,
) -> Path:
    """
    Save split indices to disk for reproducibility.

    Args:
        train_indices: Training set indices.
        val_indices: Validation set indices.
        test_indices: Test set indices.
        split_name: Name for the split.
        save_dir: Directory to save splits.

    Returns:
        Path to saved file.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    split_data = {"train": train_indices, "val": val_indices, "test": test_indices}

    filepath = save_dir / f"{split_name}_split.json"
    with open(filepath, "w") as f:
        json.dump(split_data, f, indent=2)

    logger.info(f"Split indices saved to {filepath}")
    return filepath


def load_split_indices(
    split_name: str, load_dir: Path = SPLITS_DIR
) -> Tuple[List[int], List[int], List[int]]:
    """
    Load split indices from disk.

    Args:
        split_name: Name of the split.
        load_dir: Directory containing splits.

    Returns:
        Tuple of (train_indices, val_indices, test_indices).
    """
    filepath = Path(load_dir) / f"{split_name}_split.json"

    with open(filepath, "r") as f:
        split_data = json.load(f)

    logger.info(f"Split indices loaded from {filepath}")
    return split_data["train"], split_data["val"], split_data["test"]


def get_class_weights(labels: np.ndarray) -> Dict[int, float]:
    """
    Compute class weights for imbalanced datasets.

    Args:
        labels: Array of integer labels.

    Returns:
        Dictionary mapping class indices to weights.
    """
    from sklearn.utils.class_weight import compute_class_weight

    classes = np.unique(labels)
    weights = compute_class_weight("balanced", classes=classes, y=labels)

    return dict(zip(classes, weights))


def load_combined_datasets(
    kaggle_dir: Path = None, african_dir: Path = None, compute_hashes: bool = False
) -> DatasetAudit:
    """
    Load and combine multiple chest X-ray datasets.

    Combines:
    - Kaggle Chest X-Ray (5,856 images)
    - African Chest X-Ray from HuggingFace (4,353 images)

    Args:
        kaggle_dir: Path to Kaggle dataset (default: data/chest_Xray)
        african_dir: Path to African dataset (default: data/chest_Xray_african)
        compute_hashes: Whether to compute file hashes for deduplication

    Returns:
        DatasetAudit with combined images from all datasets.
    """
    # Default paths
    if kaggle_dir is None:
        kaggle_dir = RAW_DATA_DIR / "chest_Xray"
    if african_dir is None:
        african_dir = RAW_DATA_DIR / "chest_Xray_african"

    all_images = []
    total_class_counts = defaultdict(int)
    all_widths, all_heights = [], []
    total_duplicates = 0
    total_corrupt = 0

    # Load Kaggle dataset
    if kaggle_dir.exists():
        logger.info(f"Loading Kaggle dataset from {kaggle_dir}")
        kaggle_audit = load_chest_xray_kaggle(kaggle_dir, compute_hashes=compute_hashes)
        all_images.extend(kaggle_audit.images)
        for label, count in kaggle_audit.class_distribution.items():
            total_class_counts[label] += count
        total_duplicates += kaggle_audit.duplicate_count
        total_corrupt += kaggle_audit.corrupt_count
    else:
        logger.warning(f"Kaggle dataset not found: {kaggle_dir}")

    # Load African dataset
    if african_dir.exists():
        logger.info(f"Loading African dataset from {african_dir}")
        label_map = {"NORMAL": 0, "PNEUMONIA": 1}
        african_audit = load_dataset_from_folder(
            african_dir,
            dataset_name="chest_xray_african",
            label_map=label_map,
            compute_hashes=compute_hashes,
        )
        all_images.extend(african_audit.images)
        for label, count in african_audit.class_distribution.items():
            total_class_counts[label] += count
        total_duplicates += african_audit.duplicate_count
        total_corrupt += african_audit.corrupt_count
    else:
        logger.warning(f"African dataset not found: {african_dir}")
        logger.info("Run 'python download_hf_datasets.py' to download it.")

    # Compute resolution stats
    for img in all_images:
        all_widths.append(img.width)
        all_heights.append(img.height)

    resolution_stats = {}
    if all_widths and all_heights:
        resolution_stats = {
            "min_width": min(all_widths),
            "max_width": max(all_widths),
            "mean_width": np.mean(all_widths),
            "std_width": np.std(all_widths),
            "min_height": min(all_heights),
            "max_height": max(all_heights),
            "mean_height": np.mean(all_heights),
            "std_height": np.std(all_heights),
        }

    combined_audit = DatasetAudit(
        dataset_name="combined_chest_xray",
        total_images=len(all_images),
        class_distribution=dict(total_class_counts),
        resolution_stats=resolution_stats,
        duplicate_count=total_duplicates,
        corrupt_count=total_corrupt,
        missing_count=0,
        images=all_images,
    )

    logger.info(combined_audit.summary())
    return combined_audit


if __name__ == "__main__":
    # Example usage
    print("Data loading module")
    print(f"Raw data directory: {RAW_DATA_DIR}")
    print(f"Processed data directory: {PROCESSED_DATA_DIR}")
