"""
Preprocessing module for the CAD pneumonia detection pipeline.
Handles image preprocessing, normalization, and augmentation.
"""

import logging
from pathlib import Path
from typing import Tuple, Optional, List, Callable, Any
import numpy as np
from PIL import Image
import cv2

from .config import PREPROCESS_CONFIG

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ImagePreprocessor:
    """
    Image preprocessing pipeline for chest X-ray images.
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = PREPROCESS_CONFIG.IMAGE_SIZE,
        normalize: bool = True,
        grayscale: bool = PREPROCESS_CONFIG.CONVERT_TO_GRAYSCALE,
        apply_clahe: bool = PREPROCESS_CONFIG.APPLY_CLAHE,
        clahe_clip_limit: float = PREPROCESS_CONFIG.CLAHE_CLIP_LIMIT,
        clahe_grid_size: Tuple[int, int] = PREPROCESS_CONFIG.CLAHE_TILE_GRID_SIZE,
    ):
        """
        Initialize the preprocessor.

        Args:
            target_size: Target size (width, height) for resizing.
            normalize: Whether to normalize pixel values.
            grayscale: Whether to convert to grayscale.
            apply_clahe: Whether to apply CLAHE for contrast enhancement.
            clahe_clip_limit: CLAHE clip limit.
            clahe_grid_size: CLAHE tile grid size.
        """
        self.target_size = target_size
        self.normalize = normalize
        self.grayscale = grayscale
        self.apply_clahe = apply_clahe
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_grid_size = clahe_grid_size

        # CLAHE object
        if apply_clahe:
            self.clahe = cv2.createCLAHE(
                clipLimit=clahe_clip_limit, tileGridSize=clahe_grid_size
            )

    def load_image(self, filepath: Path) -> np.ndarray:
        """
        Load an image from disk.

        Args:
            filepath: Path to the image file.

        Returns:
            Image as numpy array.
        """
        img = Image.open(filepath)

        # Convert to RGB if needed
        if img.mode != "RGB":
            img = img.convert("RGB")

        return np.array(img)

    def resize(self, img: np.ndarray) -> np.ndarray:
        """
        Resize image to target size.

        Args:
            img: Input image array.

        Returns:
            Resized image.
        """
        # Use PIL for high-quality resize
        pil_img = Image.fromarray(img)
        pil_img = pil_img.resize(self.target_size, Image.LANCZOS)
        return np.array(pil_img)

    def to_grayscale(self, img: np.ndarray) -> np.ndarray:
        """
        Convert image to grayscale.

        Args:
            img: Input RGB image array.

        Returns:
            Grayscale image.
        """
        if len(img.shape) == 3 and img.shape[2] == 3:
            return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return img

    def apply_clahe_enhancement(self, img: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE contrast enhancement.

        Args:
            img: Input image array.

        Returns:
            Enhanced image.
        """
        if not self.apply_clahe:
            return img

        if len(img.shape) == 3:
            # Apply to each channel or convert to LAB
            lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
            lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            return self.clahe.apply(img)

    def normalize_image(self, img: np.ndarray, mode: str = "standard") -> np.ndarray:
        """
        Normalize image pixel values.

        Args:
            img: Input image array.
            mode: Normalization mode ('standard', 'imagenet', 'minmax').

        Returns:
            Normalized image as float32.
        """
        img = img.astype(np.float32)

        if mode == "minmax":
            # Scale to [0, 1]
            img = img / 255.0

        elif mode == "standard":
            # Zero mean, unit variance
            img = img / 255.0
            if len(img.shape) == 3:
                mean = PREPROCESS_CONFIG.IMAGENET_MEAN
                std = PREPROCESS_CONFIG.IMAGENET_STD
                for i in range(3):
                    img[:, :, i] = (img[:, :, i] - mean[i]) / std[i]
            else:
                img = (
                    img - PREPROCESS_CONFIG.GRAYSCALE_MEAN
                ) / PREPROCESS_CONFIG.GRAYSCALE_STD

        elif mode == "imagenet":
            # ImageNet normalization
            img = img / 255.0
            mean = np.array(PREPROCESS_CONFIG.IMAGENET_MEAN)
            std = np.array(PREPROCESS_CONFIG.IMAGENET_STD)
            img = (img - mean) / std

        return img.astype(np.float32)

    def __call__(self, filepath: Path, normalize_mode: str = "minmax") -> np.ndarray:
        """
        Apply full preprocessing pipeline.

        Args:
            filepath: Path to the image file.
            normalize_mode: Normalization mode.

        Returns:
            Preprocessed image.
        """
        # Load
        img = self.load_image(filepath)

        # Resize
        img = self.resize(img)

        # Optional CLAHE
        if self.apply_clahe:
            img = self.apply_clahe_enhancement(img)

        # Optional grayscale conversion
        if self.grayscale:
            img = self.to_grayscale(img)

        # Normalize
        if self.normalize:
            img = self.normalize_image(img, mode=normalize_mode)

        return img


class DataAugmenter:
    """
    Data augmentation for training images.
    Only applied during training, not validation/test.
    """

    def __init__(
        self,
        rotation_range: int = PREPROCESS_CONFIG.ROTATION_RANGE,
        width_shift: float = PREPROCESS_CONFIG.WIDTH_SHIFT_RANGE,
        height_shift: float = PREPROCESS_CONFIG.HEIGHT_SHIFT_RANGE,
        horizontal_flip: bool = PREPROCESS_CONFIG.HORIZONTAL_FLIP,
        brightness_range: Tuple[float, float] = PREPROCESS_CONFIG.BRIGHTNESS_RANGE,
        zoom_range: float = PREPROCESS_CONFIG.ZOOM_RANGE,
        seed: int = 42,
    ):
        """
        Initialize augmenter.

        Args:
            rotation_range: Maximum rotation in degrees.
            width_shift: Maximum width shift as fraction.
            height_shift: Maximum height shift as fraction.
            horizontal_flip: Whether to apply horizontal flip.
            brightness_range: Brightness adjustment range.
            zoom_range: Maximum zoom as fraction.
            seed: Random seed.
        """
        self.rotation_range = rotation_range
        self.width_shift = width_shift
        self.height_shift = height_shift
        self.horizontal_flip = horizontal_flip
        self.brightness_range = brightness_range
        self.zoom_range = zoom_range
        self.rng = np.random.RandomState(seed)

    def rotate(self, img: np.ndarray) -> np.ndarray:
        """Apply random rotation."""
        if self.rotation_range == 0:
            return img

        angle = self.rng.uniform(-self.rotation_range, self.rotation_range)
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    def shift(self, img: np.ndarray) -> np.ndarray:
        """Apply random translation."""
        h, w = img.shape[:2]
        dx = int(self.rng.uniform(-self.width_shift, self.width_shift) * w)
        dy = int(self.rng.uniform(-self.height_shift, self.height_shift) * h)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    def flip(self, img: np.ndarray) -> np.ndarray:
        """Apply random horizontal flip."""
        if self.horizontal_flip and self.rng.random() > 0.5:
            return cv2.flip(img, 1)
        return img

    def adjust_brightness(self, img: np.ndarray) -> np.ndarray:
        """Apply random brightness adjustment."""
        factor = self.rng.uniform(*self.brightness_range)
        return np.clip(img * factor, 0, 255).astype(img.dtype)

    def zoom(self, img: np.ndarray) -> np.ndarray:
        """Apply random zoom."""
        if self.zoom_range == 0:
            return img

        zoom_factor = self.rng.uniform(1 - self.zoom_range, 1 + self.zoom_range)
        h, w = img.shape[:2]

        # Calculate new dimensions
        new_h, new_w = int(h * zoom_factor), int(w * zoom_factor)

        # Resize
        resized = cv2.resize(img, (new_w, new_h))

        # Crop or pad to original size
        if zoom_factor > 1:
            # Crop center
            start_h = (new_h - h) // 2
            start_w = (new_w - w) // 2
            return resized[start_h : start_h + h, start_w : start_w + w]
        else:
            # Pad
            pad_h = (h - new_h) // 2
            pad_w = (w - new_w) // 2
            padded = np.zeros_like(img)
            padded[pad_h : pad_h + new_h, pad_w : pad_w + new_w] = resized
            return padded

    def __call__(self, img: np.ndarray) -> np.ndarray:
        """
        Apply all augmentations.

        Args:
            img: Input image.

        Returns:
            Augmented image.
        """
        # Store original dtype
        # original_dtype = img.dtype

        # Convert to uint8 for augmentation if normalized
        if img.dtype == np.float32 and img.max() <= 1.0:
            img = (img * 255).astype(np.uint8)
            was_normalized = True
        else:
            was_normalized = False

        # Apply augmentations
        img = self.rotate(img)
        img = self.shift(img)
        img = self.flip(img)
        img = self.adjust_brightness(img)
        img = self.zoom(img)

        # Convert back if needed
        if was_normalized:
            img = img.astype(np.float32) / 255.0

        return img


def get_pytorch_transforms(
    train: bool = True, image_size: Tuple[int, int] = PREPROCESS_CONFIG.IMAGE_SIZE
):
    """
    Get PyTorch transforms for data loading.

    Args:
        train: Whether these are training transforms (with augmentation).
        image_size: Target image size.

    Returns:
        Composed transforms.
    """
    try:
        import torch  # noqa: F401
        from torchvision import transforms
    except ImportError:
        raise ImportError("PyTorch and torchvision required for this function")

    # ImageNet normalization
    normalize = transforms.Normalize(
        mean=list(PREPROCESS_CONFIG.IMAGENET_MEAN),
        std=list(PREPROCESS_CONFIG.IMAGENET_STD),
    )

    if train:
        # Training transforms with augmentation
        return transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.RandomRotation(PREPROCESS_CONFIG.ROTATION_RANGE),
                transforms.RandomAffine(
                    degrees=0,
                    translate=(
                        PREPROCESS_CONFIG.WIDTH_SHIFT_RANGE,
                        PREPROCESS_CONFIG.HEIGHT_SHIFT_RANGE,
                    ),
                ),
                transforms.RandomHorizontalFlip()
                if PREPROCESS_CONFIG.HORIZONTAL_FLIP
                else transforms.Lambda(lambda x: x),
                transforms.ColorJitter(
                    brightness=(
                        PREPROCESS_CONFIG.BRIGHTNESS_RANGE[0] - 1,
                        PREPROCESS_CONFIG.BRIGHTNESS_RANGE[1] - 1,
                    )
                ),
                transforms.ToTensor(),
                normalize,
            ]
        )
    else:
        # Validation/test transforms (no augmentation)
        return transforms.Compose(
            [transforms.Resize(image_size), transforms.ToTensor(), normalize]
        )


def preprocess_batch(
    images: List[np.ndarray],
    preprocessor: ImagePreprocessor,
    augmenter: Optional[DataAugmenter] = None,
    is_training: bool = True,
) -> np.ndarray:
    """
    Preprocess a batch of images.

    Args:
        images: List of image arrays.
        preprocessor: ImagePreprocessor instance.
        augmenter: Optional DataAugmenter instance.
        is_training: Whether this is training data.

    Returns:
        Batch of preprocessed images.
    """
    processed = []

    for img in images:
        # Apply augmentation only during training
        if is_training and augmenter is not None:
            img = augmenter(img)

        # Ensure correct shape
        if len(img.shape) == 2:
            img = np.expand_dims(img, axis=-1)

        processed.append(img)

    return np.array(processed)


def cache_preprocessed_images(
    filepaths: List[Path],
    labels: List[int],
    preprocessor: ImagePreprocessor,
    cache_dir: Path,
    cache_name: str,
) -> Tuple[Path, Path]:
    """
    Preprocess and cache images to disk for faster loading.

    Args:
        filepaths: List of image file paths.
        labels: List of labels.
        preprocessor: ImagePreprocessor instance.
        cache_dir: Directory to save cache.
        cache_name: Name for the cache files.

    Returns:
        Paths to cached images and labels.
    """
    from tqdm import tqdm

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    images_cache = cache_dir / f"{cache_name}_images.npy"
    labels_cache = cache_dir / f"{cache_name}_labels.npy"

    # Check if cache exists
    if images_cache.exists() and labels_cache.exists():
        logger.info(f"Cache already exists: {cache_name}")
        return images_cache, labels_cache

    # Process images
    processed_images = []
    valid_labels = []

    for filepath, label in tqdm(
        zip(filepaths, labels), total=len(filepaths), desc=f"Caching {cache_name}"
    ):
        try:
            img = preprocessor(filepath)
            processed_images.append(img)
            valid_labels.append(label)
        except Exception as e:
            logger.warning(f"Error processing {filepath}: {e}")

    # Save to disk
    images_array = np.array(processed_images)
    labels_array = np.array(valid_labels)

    np.save(images_cache, images_array)
    np.save(labels_cache, labels_array)

    logger.info(f"Cached {len(images_array)} images to {images_cache}")

    return images_cache, labels_cache


def load_cached_images(
    cache_dir: Path, cache_name: str
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load preprocessed images from cache.

    Args:
        cache_dir: Directory containing cache.
        cache_name: Name of the cache files.

    Returns:
        Tuple of (images, labels) arrays.
    """
    cache_dir = Path(cache_dir)
    images_cache = cache_dir / f"{cache_name}_images.npy"
    labels_cache = cache_dir / f"{cache_name}_labels.npy"

    if not images_cache.exists() or not labels_cache.exists():
        raise FileNotFoundError(f"Cache not found: {cache_name}")

    images = np.load(images_cache)
    labels = np.load(labels_cache)

    logger.info(f"Loaded {len(images)} images from cache")

    return images, labels


class ChestXRayDataset:
    """
    Dataset class for chest X-ray images (for PyTorch compatibility).
    """

    def __init__(
        self,
        filepaths: List[Path],
        labels: List[int],
        transform: Optional[Callable] = None,
        preprocessor: Optional[ImagePreprocessor] = None,
    ):
        """
        Initialize dataset.

        Args:
            filepaths: List of image file paths.
            labels: List of labels.
            transform: Optional transform function (for PyTorch).
            preprocessor: Optional preprocessor (for numpy).
        """
        self.filepaths = filepaths
        self.labels = labels
        self.transform = transform
        self.preprocessor = preprocessor

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, idx: int) -> Tuple[Any, int]:
        filepath = self.filepaths[idx]
        label = self.labels[idx]

        # Load image
        img = Image.open(filepath).convert("RGB")

        # Apply transform (PyTorch) or preprocessor (numpy)
        if self.transform is not None:
            img = self.transform(img)
        elif self.preprocessor is not None:
            img = self.preprocessor(filepath)

        return img, label


if __name__ == "__main__":
    # Example usage
    print("Preprocessing module")

    # Create preprocessor
    preprocessor = ImagePreprocessor(
        target_size=(224, 224), normalize=True, grayscale=False, apply_clahe=False
    )

    print(f"Target size: {preprocessor.target_size}")
    print(f"Normalize: {preprocessor.normalize}")
    print(f"Grayscale: {preprocessor.grayscale}")
    print(f"CLAHE: {preprocessor.apply_clahe}")
