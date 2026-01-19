"""
Configuration module for the CAD pneumonia detection pipeline.
Contains all paths, seeds, model configurations, and hyperparameters.
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# =============================================================================
# PATH CONFIGURATION
# =============================================================================

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent.parent.absolute()

# Data directories
DATA_DIR = PROJECT_ROOT / "data"

# In this project we currently store the Kaggle chest X-ray dataset
# directly under `data/chest_Xray` (no intermediate `raw/` folder).
# To make the rest of the code work out-of-the-box with this layout,
# we point `RAW_DATA_DIR` to `DATA_DIR` instead of `DATA_DIR / "raw"`.
RAW_DATA_DIR = DATA_DIR

PROCESSED_DATA_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"

# Artifacts directories
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
FIGURES_DIR = ARTIFACTS_DIR / "figures"

# Reports directory
REPORTS_DIR = PROJECT_ROOT / "reports"

# Notebooks directory
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Create directories if they don't exist
for dir_path in [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SPLITS_DIR,
    MODELS_DIR,
    METRICS_DIR,
    FIGURES_DIR,
    REPORTS_DIR,
]:
    dir_path.mkdir(parents=True, exist_ok=True)

# =============================================================================
# REPRODUCIBILITY CONFIGURATION
# =============================================================================


@dataclass
class ReproducibilityConfig:
    """Configuration for reproducibility settings."""

    # Master random seed
    SEED: int = 42

    # Additional seeds for different components
    NUMPY_SEED: int = 42
    TORCH_SEED: int = 42
    TF_SEED: int = 42

    # Deterministic settings
    DETERMINISTIC_ALGORITHMS: bool = True
    BENCHMARK_CUDNN: bool = False  # Set False for reproducibility

    # Number of dataloader workers
    NUM_WORKERS: int = 4

    # Pin memory for GPU transfer
    PIN_MEMORY: bool = True


REPRO_CONFIG = ReproducibilityConfig()

# =============================================================================
# DATASET CONFIGURATION
# =============================================================================


@dataclass
class DatasetConfig:
    """Configuration for dataset handling."""

    # Dataset names and roles
    # Dataset A: Tuning (hyperparameter search, model selection, CV)
    # Dataset B: Training/secondary validation (transfer check)
    # Dataset C: External held-out test (never used during tuning)

    # NOTE: Folder name is case-sensitive on Linux/WSL.
    # The current dataset is placed in `data/chest_Xray`, so we match that.
    DATASET_A_NAME: str = "chest_Xray"  # Kaggle Chest X-Ray dataset location
    DATASET_B_NAME: str = "rsna_pneumonia"  # RSNA Pneumonia Detection
    DATASET_C_NAME: str = "nih_chest_xray"  # NIH ChestX-ray8

    # Expected subdirectory structure for Kaggle chest_xray dataset
    CHEST_XRAY_SUBDIRS: Dict[str, str] = field(
        default_factory=lambda: {"train": "train", "val": "val", "test": "test"}
    )

    # Label mappings
    BINARY_LABELS: Dict[str, int] = field(
        default_factory=lambda: {"NORMAL": 0, "PNEUMONIA": 1}
    )

    MULTICLASS_LABELS: Dict[str, int] = field(
        default_factory=lambda: {"NORMAL": 0, "VIRUS": 1, "BACTERIA": 2}
    )

    # Supported image extensions
    VALID_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")

    # Maximum images to load per class (for debugging/quick runs, None = all)
    MAX_IMAGES_PER_CLASS: Optional[int] = None


DATASET_CONFIG = DatasetConfig()

# =============================================================================
# PREPROCESSING CONFIGURATION
# =============================================================================


@dataclass
class PreprocessConfig:
    """Configuration for image preprocessing."""

    # Target image size
    IMAGE_SIZE: Tuple[int, int] = (224, 224)  # For pretrained CNNs
    SMALL_IMAGE_SIZE: Tuple[int, int] = (64, 64)  # For classical ML
    TINY_IMAGE_SIZE: Tuple[int, int] = (32, 32)  # For raw pixel baseline

    # Normalization settings
    # ImageNet statistics for pretrained models
    IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

    # Grayscale normalization
    GRAYSCALE_MEAN: float = 0.5
    GRAYSCALE_STD: float = 0.5

    # CLAHE (Contrast Limited Adaptive Histogram Equalization)
    APPLY_CLAHE: bool = False  # Experiment flag
    CLAHE_CLIP_LIMIT: float = 2.0
    CLAHE_TILE_GRID_SIZE: Tuple[int, int] = (8, 8)

    # Color mode
    CONVERT_TO_GRAYSCALE: bool = False  # Keep RGB for pretrained models

    # Data augmentation (training only)
    AUGMENTATION_ENABLED: bool = True
    ROTATION_RANGE: int = 15
    WIDTH_SHIFT_RANGE: float = 0.1
    HEIGHT_SHIFT_RANGE: float = 0.1
    HORIZONTAL_FLIP: bool = True
    BRIGHTNESS_RANGE: Tuple[float, float] = (0.9, 1.1)
    ZOOM_RANGE: float = 0.1


PREPROCESS_CONFIG = PreprocessConfig()

# =============================================================================
# FEATURE EXTRACTION CONFIGURATION
# =============================================================================


@dataclass
class FeatureConfig:
    """Configuration for feature extraction (classical ML)."""

    # HOG (Histogram of Oriented Gradients)
    HOG_ORIENTATIONS: int = 9
    HOG_PIXELS_PER_CELL: Tuple[int, int] = (8, 8)
    HOG_CELLS_PER_BLOCK: Tuple[int, int] = (2, 2)
    HOG_BLOCK_NORM: str = "L2-Hys"

    # LBP (Local Binary Pattern)
    LBP_NUM_POINTS: int = 24
    LBP_RADIUS: int = 3
    LBP_METHOD: str = "uniform"

    # PCA configuration
    PCA_N_COMPONENTS: Optional[int] = None  # None = auto-select
    PCA_VARIANCE_THRESHOLD: float = 0.95  # Keep 95% variance
    PCA_MAX_COMPONENTS: int = 100  # Maximum components to consider

    # Feature caching
    CACHE_FEATURES: bool = True
    CACHE_DIR: Path = PROCESSED_DATA_DIR / "feature_cache"


FEATURE_CONFIG = FeatureConfig()
FEATURE_CONFIG.CACHE_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# CLASSICAL ML MODEL CONFIGURATION
# =============================================================================


@dataclass
class ClassicalMLConfig:
    """Configuration for classical ML models."""

    # Logistic Regression
    LR_C_VALUES: List[float] = field(
        default_factory=lambda: [0.001, 0.01, 0.1, 1.0, 10.0]
    )
    LR_MAX_ITER: int = 1000
    LR_SOLVER: str = "lbfgs"

    # SVM
    SVM_C_VALUES: List[float] = field(default_factory=lambda: [0.01, 0.1, 1.0, 10.0])
    SVM_KERNEL: str = "linear"  # Keep linear for interpretability

    # Random Forest
    RF_N_ESTIMATORS: List[int] = field(default_factory=lambda: [50, 100, 200])
    RF_MAX_DEPTH: List[Optional[int]] = field(default_factory=lambda: [None, 10, 20])

    # Gradient Boosting
    GB_N_ESTIMATORS: List[int] = field(default_factory=lambda: [50, 100])
    GB_LEARNING_RATE: List[float] = field(default_factory=lambda: [0.01, 0.1])
    GB_MAX_DEPTH: List[int] = field(default_factory=lambda: [3, 5])


CLASSICAL_ML_CONFIG = ClassicalMLConfig()

# =============================================================================
# DEEP LEARNING MODEL CONFIGURATION
# =============================================================================


@dataclass
class DeepLearningConfig:
    """Configuration for deep learning models."""

    # Model architecture
    BACKBONE: str = (
        "resnet18"  # Options: resnet18, resnet50, densenet121, efficientnet_b0
    )
    PRETRAINED: bool = True
    NUM_CLASSES: int = 2  # Binary classification (can be 3 for multiclass)

    # Training hyperparameters
    BATCH_SIZE: int = 32
    LEARNING_RATE: float = 1e-4
    WEIGHT_DECAY: float = 1e-4
    EPOCHS: int = 30

    # Learning rate scheduling
    LR_SCHEDULER: str = "reduce_on_plateau"  # Options: step, cosine, reduce_on_plateau
    LR_STEP_SIZE: int = 10
    LR_GAMMA: float = 0.1
    LR_PATIENCE: int = 5
    LR_FACTOR: float = 0.5

    # Early stopping
    EARLY_STOPPING_PATIENCE: int = 10
    EARLY_STOPPING_METRIC: str = "val_auc"  # Options: val_loss, val_auc

    # Training phases
    PHASE1_EPOCHS: int = 10  # Frozen backbone
    PHASE2_EPOCHS: int = 20  # Fine-tuning
    UNFREEZE_LAYERS: int = 20  # Number of layers to unfreeze in phase 2

    # Dropout
    DROPOUT_RATE: float = 0.5

    # Class weights for imbalanced data
    USE_CLASS_WEIGHTS: bool = True

    # Mixed precision training
    USE_AMP: bool = True  # Automatic Mixed Precision

    # Gradient clipping
    GRAD_CLIP_NORM: float = 1.0


DL_CONFIG = DeepLearningConfig()

# =============================================================================
# CROSS-VALIDATION CONFIGURATION
# =============================================================================


@dataclass
class CVConfig:
    """Configuration for cross-validation."""

    # K-Fold settings
    N_FOLDS: int = 5
    STRATIFIED: bool = True
    SHUFFLE: bool = True

    # Simple train/test split
    TEST_SIZE: float = 0.2
    VAL_SIZE: float = 0.1  # From training set

    # Bootstrap for confidence intervals
    N_BOOTSTRAP: int = 1000
    BOOTSTRAP_CI: float = 0.95


CV_CONFIG = CVConfig()

# =============================================================================
# EVALUATION CONFIGURATION
# =============================================================================


@dataclass
class EvalConfig:
    """Configuration for evaluation metrics and thresholds."""

    # Primary metrics
    PRIMARY_METRIC: str = "roc_auc"

    # Threshold selection strategy
    # Options: youden_j, sensitivity_target, specificity_target, f1_optimal
    THRESHOLD_STRATEGY: str = "youden_j"

    # Target sensitivity for medical screening (minimize false negatives)
    TARGET_SENSITIVITY: float = 0.90

    # Calibration
    N_CALIBRATION_BINS: int = 10

    # Visualization settings
    FIGURE_DPI: int = 150
    FIGURE_FORMAT: str = "png"


EVAL_CONFIG = EvalConfig()

# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================


@dataclass
class LoggingConfig:
    """Configuration for logging and experiment tracking."""

    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    # Experiment tracking
    EXPERIMENT_NAME: str = "pneumonia_detection"
    RUN_NAME: Optional[str] = None  # Auto-generated if None

    # Logging directories
    LOG_DIR: Path = PROJECT_ROOT / "logs"


LOGGING_CONFIG = LoggingConfig()
LOGGING_CONFIG.LOG_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================


def get_device() -> str:
    """Get the best available device for PyTorch."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def print_config_summary():
    """Print a summary of the current configuration."""
    print("=" * 60)
    print("CONFIGURATION SUMMARY")
    print("=" * 60)
    print(f"\nProject Root: {PROJECT_ROOT}")
    print(f"Random Seed: {REPRO_CONFIG.SEED}")
    print(f"\nImage Size: {PREPROCESS_CONFIG.IMAGE_SIZE}")
    print(f"Batch Size: {DL_CONFIG.BATCH_SIZE}")
    print(f"CV Folds: {CV_CONFIG.N_FOLDS}")
    print(f"\nPrimary Metric: {EVAL_CONFIG.PRIMARY_METRIC}")
    print(f"Threshold Strategy: {EVAL_CONFIG.THRESHOLD_STRATEGY}")
    print("=" * 60)


if __name__ == "__main__":
    print_config_summary()
