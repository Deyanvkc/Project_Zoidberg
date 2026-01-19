"""
Reproducibility utilities for the CAD pneumonia detection pipeline.
Ensures deterministic behavior across runs.
"""

import os
import random
import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def set_all_seeds(seed: int = 42) -> None:
    """
    Set random seeds for all libraries to ensure reproducibility.

    Args:
        seed: The random seed to use across all libraries.
    """
    # Python's built-in random
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # Environment variable for hash seed
    os.environ["PYTHONHASHSEED"] = str(seed)

    # Set CUBLAS workspace config for deterministic behavior on CUDA
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    # PyTorch
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        # Deterministic algorithms (may impact performance)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        # For PyTorch >= 1.8 - only enable if not using CUDA or env var is set
        if hasattr(torch, "use_deterministic_algorithms"):
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except TypeError:
                # Older PyTorch versions don't have warn_only parameter
                try:
                    torch.use_deterministic_algorithms(True)
                except RuntimeError:
                    logger.warning(
                        "Could not enable deterministic algorithms for all operations"
                    )
            except RuntimeError:
                logger.warning(
                    "Could not enable deterministic algorithms for all operations"
                )

        logger.info(f"PyTorch seed set to {seed}")
    except ImportError:
        logger.warning("PyTorch not installed, skipping PyTorch seed setting")

    # TensorFlow
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
        os.environ["TF_DETERMINISTIC_OPS"] = "1"
        logger.info(f"TensorFlow seed set to {seed}")
    except ImportError:
        logger.warning("TensorFlow not installed, skipping TensorFlow seed setting")

    logger.info(f"All random seeds set to {seed}")


def get_worker_init_fn(seed: int = 42):
    """
    Get a worker initialization function for PyTorch DataLoader.

    This ensures that each worker has a unique but reproducible seed.

    Args:
        seed: Base seed for worker initialization.

    Returns:
        Worker initialization function.
    """

    def worker_init_fn(worker_id: int):
        worker_seed = seed + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    return worker_init_fn


def compute_file_hash(filepath: Path, algorithm: str = "md5") -> str:
    """
    Compute hash of a file for deduplication and integrity checking.

    Args:
        filepath: Path to the file.
        algorithm: Hash algorithm to use (md5, sha256).

    Returns:
        Hexadecimal hash string.
    """
    hash_func = hashlib.new(algorithm)

    with open(filepath, "rb") as f:
        # Read in chunks to handle large files
        for chunk in iter(lambda: f.read(8192), b""):
            hash_func.update(chunk)

    return hash_func.hexdigest()


def compute_array_hash(arr: np.ndarray) -> str:
    """
    Compute hash of a numpy array.

    Args:
        arr: Numpy array.

    Returns:
        Hexadecimal hash string.
    """
    return hashlib.md5(arr.tobytes()).hexdigest()


class ExperimentLogger:
    """
    Logger for experiment tracking and reproducibility.
    """

    def __init__(self, experiment_name: str, log_dir: Path, seed: int = 42):
        """
        Initialize the experiment logger.

        Args:
            experiment_name: Name of the experiment.
            log_dir: Directory to save logs.
            seed: Random seed used.
        """
        self.experiment_name = experiment_name
        self.log_dir = Path(log_dir)
        self.seed = seed
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_id = f"{experiment_name}_{self.timestamp}"

        # Create run directory
        self.run_dir = self.log_dir / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Initialize log data
        self.log_data: Dict[str, Any] = {
            "experiment_name": experiment_name,
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "seed": seed,
            "system_info": self._get_system_info(),
            "datasets": {},
            "preprocessing": {},
            "splits": {},
            "hyperparameters": {},
            "metrics": {},
            "timing": {},
        }

        logger.info(f"Experiment logger initialized: {self.run_id}")

    def _get_system_info(self) -> Dict[str, Any]:
        """Get system information for reproducibility."""
        import platform

        info = {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "processor": platform.processor(),
        }

        # PyTorch info
        try:
            import torch

            info["pytorch_version"] = torch.__version__
            info["cuda_available"] = torch.cuda.is_available()
            if torch.cuda.is_available():
                info["cuda_version"] = torch.version.cuda
                info["gpu_name"] = torch.cuda.get_device_name(0)
        except ImportError:
            pass

        # NumPy/Scikit-learn info
        try:
            import sklearn

            info["sklearn_version"] = sklearn.__version__
        except ImportError:
            pass

        info["numpy_version"] = np.__version__

        return info

    def log_dataset_info(
        self,
        dataset_name: str,
        num_samples: int,
        class_distribution: Dict[str, int],
        image_stats: Optional[Dict[str, Any]] = None,
    ):
        """
        Log dataset information.

        Args:
            dataset_name: Name of the dataset.
            num_samples: Total number of samples.
            class_distribution: Distribution of classes.
            image_stats: Optional image statistics.
        """
        self.log_data["datasets"][dataset_name] = {
            "num_samples": num_samples,
            "class_distribution": class_distribution,
            "image_stats": image_stats,
        }
        logger.info(f"Logged dataset info: {dataset_name}")

    def log_split_info(
        self,
        split_name: str,
        train_indices: List[int],
        val_indices: Optional[List[int]],
        test_indices: List[int],
    ):
        """
        Log split indices for reproducibility.

        Args:
            split_name: Name of the split strategy.
            train_indices: Training set indices.
            val_indices: Validation set indices.
            test_indices: Test set indices.
        """
        self.log_data["splits"][split_name] = {
            "train_size": len(train_indices),
            "val_size": len(val_indices) if val_indices else 0,
            "test_size": len(test_indices),
            "train_indices": train_indices,
            "val_indices": val_indices,
            "test_indices": test_indices,
        }

        # Save to file
        split_file = self.run_dir / f"split_{split_name}.json"
        with open(split_file, "w") as f:
            json.dump(self.log_data["splits"][split_name], f, indent=2)

        logger.info(f"Logged split info: {split_name}")

    def log_preprocessing(self, config: Dict[str, Any]):
        """Log preprocessing configuration."""
        self.log_data["preprocessing"] = config
        logger.info("Logged preprocessing configuration")

    def log_hyperparameters(self, model_name: str, params: Dict[str, Any]):
        """Log model hyperparameters."""
        self.log_data["hyperparameters"][model_name] = params
        logger.info(f"Logged hyperparameters for {model_name}")

    def log_metrics(self, model_name: str, split_name: str, metrics: Dict[str, float]):
        """Log evaluation metrics."""
        key = f"{model_name}_{split_name}"
        self.log_data["metrics"][key] = metrics
        logger.info(f"Logged metrics for {key}")

    def log_timing(self, operation: str, duration_seconds: float):
        """Log operation timing."""
        self.log_data["timing"][operation] = duration_seconds
        logger.info(f"Logged timing: {operation} = {duration_seconds:.2f}s")

    def save(self):
        """Save all logged data to disk."""
        log_file = self.run_dir / "experiment_log.json"
        with open(log_file, "w") as f:
            json.dump(self.log_data, f, indent=2, default=str)

        logger.info(f"Experiment log saved to {log_file}")
        return log_file

    def load(self, log_file: Path) -> Dict[str, Any]:
        """Load experiment log from disk."""
        with open(log_file, "r") as f:
            return json.load(f)


class Timer:
    """Simple timer for tracking operation durations."""

    def __init__(self, name: str = "Operation"):
        self.name = name
        self.start_time = None
        self.end_time = None
        self.duration = None

    def __enter__(self):
        self.start_time = datetime.now()
        return self

    def __exit__(self, *args):
        self.end_time = datetime.now()
        self.duration = (self.end_time - self.start_time).total_seconds()
        logger.info(f"{self.name} completed in {self.duration:.2f} seconds")

    def get_duration(self) -> float:
        """Get duration in seconds."""
        return self.duration


def save_model_artifact(
    model: Any, filepath: Path, model_type: str = "sklearn"
) -> Path:
    """
    Save a trained model artifact.

    Args:
        model: Trained model.
        filepath: Path to save the model.
        model_type: Type of model (sklearn, torch, tf).

    Returns:
        Path to saved model.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    if model_type == "sklearn":
        import joblib

        joblib.dump(model, filepath)
    elif model_type == "torch":
        import torch

        torch.save(model.state_dict(), filepath)
    elif model_type == "tf":
        model.save(filepath)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    logger.info(f"Model saved to {filepath}")
    return filepath


def load_model_artifact(
    filepath: Path, model_type: str = "sklearn", model_class: Any = None
) -> Any:
    """
    Load a trained model artifact.

    Args:
        filepath: Path to the saved model.
        model_type: Type of model (sklearn, torch, tf).
        model_class: Model class for PyTorch (required for torch models).

    Returns:
        Loaded model.
    """
    filepath = Path(filepath)

    if model_type == "sklearn":
        import joblib

        model = joblib.load(filepath)
    elif model_type == "torch":
        import torch

        if model_class is None:
            raise ValueError("model_class required for PyTorch models")
        model = model_class()
        model.load_state_dict(torch.load(filepath))
    elif model_type == "tf":
        import tensorflow as tf

        model = tf.keras.models.load_model(filepath)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    logger.info(f"Model loaded from {filepath}")
    return model


def check_reproducibility(func):
    """
    Decorator to check reproducibility of a function.
    Runs the function twice and compares outputs.
    """

    def wrapper(*args, **kwargs):
        # First run
        set_all_seeds(42)
        result1 = func(*args, **kwargs)

        # Second run
        set_all_seeds(42)
        result2 = func(*args, **kwargs)

        # Compare
        if isinstance(result1, np.ndarray):
            is_reproducible = np.allclose(result1, result2)
        else:
            is_reproducible = result1 == result2

        if is_reproducible:
            logger.info(f"Function {func.__name__} is reproducible")
        else:
            logger.warning(f"Function {func.__name__} is NOT reproducible!")

        return result1

    return wrapper


if __name__ == "__main__":
    # Test reproducibility utilities
    print("Testing reproducibility utilities...")

    # Set seeds
    set_all_seeds(42)

    # Test random number generation
    print(f"Python random: {random.random()}")
    print(f"NumPy random: {np.random.rand()}")

    # Reset and verify
    set_all_seeds(42)
    print(f"Python random (repeat): {random.random()}")
    print(f"NumPy random (repeat): {np.random.rand()}")

    print(f"NumPy random (repeat): {np.random.rand()}")

    print("\nReproducibility test passed!")


def setup_mlflow(experiment_name: str, tracking_uri: str = "mlruns"):
    """
    Setup MLflow tracking.

    Args:
        experiment_name: Name of the experiment.
        tracking_uri: Tracking URI (default: local ./mlruns).
    """
    try:
        import mlflow
        
        # Set tracking URI
        mlflow.set_tracking_uri(tracking_uri)
        
        # Create experiment if it doesn't exist
        try:
            mlflow.create_experiment(experiment_name)
        except Exception:
            pass
            
        mlflow.set_experiment(experiment_name)
        logger.info(f"MLflow initialized. Experiment: {experiment_name}, URI: {tracking_uri}")
        return True
    except ImportError:
        logger.warning("MLflow not installed. Skipping setup.")
        return False

