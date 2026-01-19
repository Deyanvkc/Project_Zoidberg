"""
Training module for the CAD pneumonia detection pipeline.
Implements training procedures for both classical ML and deep learning models.
"""

import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import json
import time
from dataclasses import dataclass, asdict

from sklearn.model_selection import StratifiedKFold, train_test_split

from src.utils.config import (
    CV_CONFIG,
    REPRO_CONFIG,
    PREPROCESS_CONFIG,
)
from src.utils.reproducibility import set_all_seeds
from src.models.features import HOGExtractor, LBPExtractor, RawPixelExtractor, PCAReducer
from src.models.classical import ClassicalMLPipeline
from src.training.evaluation import calculate_all_metrics

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class CVResult:
    """Result from cross-validation."""

    model_name: str
    feature_type: str
    fold_metrics: List[Dict[str, float]]
    mean_metrics: Dict[str, float]
    std_metrics: Dict[str, float]
    best_params: Optional[Dict[str, Any]] = None
    training_time: float = 0.0

    def to_dict(self) -> Dict:
        return asdict(self)

    def summary(self) -> str:
        lines = [
            f"\n{'=' * 60}",
            f"Cross-Validation Results: {self.model_name} ({self.feature_type})",
            f"{'=' * 60}",
            f"Training time: {self.training_time:.1f}s",
        ]

        if self.best_params:
            lines.append(f"Best parameters: {self.best_params}")

        lines.append("\nMetrics (mean ± std):")
        for metric in ["roc_auc", "accuracy", "f1", "precision", "recall"]:
            if metric in self.mean_metrics:
                mean = self.mean_metrics[metric]
                std = self.std_metrics[metric]
                lines.append(f"  {metric}: {mean:.4f} ± {std:.4f}")

        lines.append(f"{'=' * 60}\n")
        return "\n".join(lines)


@dataclass
class TrainTestResult:
    """Result from simple train/test split."""

    model_name: str
    feature_type: str
    train_metrics: Dict[str, float]
    test_metrics: Dict[str, float]
    best_params: Optional[Dict[str, Any]] = None
    training_time: float = 0.0

    def to_dict(self) -> Dict:
        return asdict(self)


def prepare_features(
    images: List[np.ndarray],
    feature_type: str = "hog",
    pca_reducer: Optional[PCAReducer] = None,
    fit_pca: bool = False,
) -> Tuple[np.ndarray, Optional[PCAReducer]]:
    """
    Extract features from images.

    Args:
        images: List of preprocessed images.
        feature_type: Type of features ('hog', 'lbp', 'raw', 'combined').
        pca_reducer: Optional fitted PCA reducer.
        fit_pca: Whether to fit PCA on this data.

    Returns:
        Tuple of (feature matrix, PCA reducer).
    """
    # Select extractor
    if feature_type == "hog":
        extractor = HOGExtractor()
    elif feature_type == "lbp":
        extractor = LBPExtractor()
    elif feature_type == "raw":
        extractor = RawPixelExtractor(target_size=PREPROCESS_CONFIG.TINY_IMAGE_SIZE)
    else:
        raise ValueError(f"Unknown feature type: {feature_type}")

    # Extract features
    features = extractor.extract_batch(images)

    # Apply PCA if needed
    if pca_reducer is not None:
        if fit_pca:
            features = pca_reducer.fit_transform(features)
        else:
            features = pca_reducer.transform(features)

    return features, pca_reducer


def run_cross_validation(
    images: List[np.ndarray],
    labels: np.ndarray,
    model_name: str = "logistic_regression",
    feature_type: str = "hog",
    n_folds: int = CV_CONFIG.N_FOLDS,
    use_pca: bool = False,
    scoring: str = "roc_auc",
    seed: int = REPRO_CONFIG.SEED,
) -> CVResult:
    """
    Run stratified K-fold cross-validation.

    Args:
        images: List of preprocessed images.
        labels: Array of labels.
        model_name: Name of the model.
        feature_type: Type of features.
        n_folds: Number of folds.
        use_pca: Whether to use PCA.
        scoring: Scoring metric.
        seed: Random seed.

    Returns:
        CVResult object.
    """
    set_all_seeds(seed)

    logger.info(
        f"\nRunning {n_folds}-fold CV for {model_name} with {feature_type} features"
    )

    # Initialize cross-validator
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    fold_metrics = []
    best_params = None
    start_time = time.time()

    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(images, labels)):
        logger.info(f"\nFold {fold_idx + 1}/{n_folds}")

        # Split data
        train_images = [images[i] for i in train_idx]
        val_images = [images[i] for i in val_idx]
        train_labels = labels[train_idx]
        val_labels = labels[val_idx]

        # Extract features
        pca = PCAReducer() if use_pca else None
        train_features, pca = prepare_features(
            train_images, feature_type, pca, fit_pca=True
        )
        val_features, _ = prepare_features(val_images, feature_type, pca, fit_pca=False)

        # Train model
        pipeline = ClassicalMLPipeline(
            model_name=model_name,
            use_scaler=True,
            use_pca=False,  # We handle PCA separately
            random_state=seed,
        )

        # Simple fit (no nested CV)
        pipeline.fit(train_features, train_labels)

        if pipeline.best_params_ is not None and fold_idx == 0:
            best_params = pipeline.best_params_

        # Evaluate
        val_proba = pipeline.predict_proba(val_features)[:, 1]
        val_preds = pipeline.predict(val_features)

        metrics = calculate_all_metrics(val_labels, val_preds, val_proba)
        fold_metrics.append(metrics)

        logger.info(
            f"Fold {fold_idx + 1} - AUC: {metrics['roc_auc']:.4f}, "
            f"Accuracy: {metrics['accuracy']:.4f}"
        )

    training_time = time.time() - start_time

    # Calculate mean and std
    metric_names = list(fold_metrics[0].keys())
    mean_metrics = {}
    std_metrics = {}

    for metric in metric_names:
        values = [fm[metric] for fm in fold_metrics]
        mean_metrics[metric] = float(np.mean(values))
        std_metrics[metric] = float(np.std(values))

    result = CVResult(
        model_name=model_name,
        feature_type=feature_type,
        fold_metrics=fold_metrics,
        mean_metrics=mean_metrics,
        std_metrics=std_metrics,
        best_params=best_params,
        training_time=training_time,
    )

    logger.info(result.summary())

    return result


def run_train_test_split(
    images: List[np.ndarray],
    labels: np.ndarray,
    model_name: str = "logistic_regression",
    feature_type: str = "hog",
    test_size: float = CV_CONFIG.TEST_SIZE,
    use_pca: bool = False,
    seed: int = REPRO_CONFIG.SEED,
) -> Tuple[TrainTestResult, ClassicalMLPipeline]:
    """
    Run simple train/test split evaluation.

    Args:
        images: List of preprocessed images.
        labels: Array of labels.
        model_name: Name of the model.
        feature_type: Type of features.
        test_size: Proportion for test set.
        use_pca: Whether to use PCA.
        seed: Random seed.

    Returns:
        Tuple of (TrainTestResult, fitted pipeline).
    """
    set_all_seeds(seed)

    logger.info(
        f"\nRunning train/test split for {model_name} with {feature_type} features"
    )

    # Split data
    indices = np.arange(len(images))
    train_idx, test_idx = train_test_split(
        indices, test_size=test_size, stratify=labels, random_state=seed
    )

    train_images = [images[i] for i in train_idx]
    test_images = [images[i] for i in test_idx]
    train_labels = labels[train_idx]
    test_labels = labels[test_idx]

    start_time = time.time()

    # Extract features
    pca = PCAReducer() if use_pca else None
    train_features, pca = prepare_features(
        train_images, feature_type, pca, fit_pca=True
    )
    test_features, _ = prepare_features(test_images, feature_type, pca, fit_pca=False)

    # Train model
    pipeline = ClassicalMLPipeline(
        model_name=model_name, use_scaler=True, use_pca=False, random_state=seed
    )
    pipeline.fit(train_features, train_labels)

    training_time = time.time() - start_time

    # Evaluate on train
    train_proba = pipeline.predict_proba(train_features)[:, 1]
    train_preds = pipeline.predict(train_features)
    train_metrics = calculate_all_metrics(train_labels, train_preds, train_proba)

    # Evaluate on test
    test_proba = pipeline.predict_proba(test_features)[:, 1]
    test_preds = pipeline.predict(test_features)
    test_metrics = calculate_all_metrics(test_labels, test_preds, test_proba)

    result = TrainTestResult(
        model_name=model_name,
        feature_type=feature_type,
        train_metrics=train_metrics,
        test_metrics=test_metrics,
        best_params=pipeline.best_params_,
        training_time=training_time,
    )

    logger.info(
        f"Train AUC: {train_metrics['roc_auc']:.4f}, "
        f"Test AUC: {test_metrics['roc_auc']:.4f}"
    )

    return result, pipeline


def train_final_model(
    images: List[np.ndarray],
    labels: np.ndarray,
    model_name: str = "logistic_regression",
    feature_type: str = "hog",
    use_pca: bool = False,
    cv_for_params: bool = True,
    save_path: Optional[Path] = None,
    seed: int = REPRO_CONFIG.SEED,
) -> Tuple[ClassicalMLPipeline, PCAReducer]:
    """
    Train final model on all data.

    Args:
        images: All training images.
        labels: All labels.
        model_name: Model name.
        feature_type: Feature type.
        use_pca: Whether to use PCA.
        cv_for_params: Whether to use CV for hyperparameter selection.
        save_path: Path to save model.
        seed: Random seed.

    Returns:
        Tuple of (fitted pipeline, PCA reducer).
    """
    set_all_seeds(seed)

    logger.info(f"\nTraining final {model_name} model on all data")

    # Extract features
    pca = PCAReducer() if use_pca else None
    features, pca = prepare_features(images, feature_type, pca, fit_pca=True)

    # Train model
    pipeline = ClassicalMLPipeline(
        model_name=model_name, use_scaler=True, use_pca=False, random_state=seed
    )

    if cv_for_params:
        pipeline.fit_with_cv(features, labels, cv=CV_CONFIG.N_FOLDS)
    else:
        pipeline.fit(features, labels)

    # Save model
    if save_path is not None:
        pipeline.save(save_path)
        if pca is not None:
            pca.save(save_path.with_suffix(".pca.joblib"))

    return pipeline, pca


def compare_methods(
    images: List[np.ndarray], labels: np.ndarray, seed: int = REPRO_CONFIG.SEED
) -> Dict[str, Any]:
    """
    Compare multiple methods with both CV and train/test split.

    Args:
        images: Preprocessed images.
        labels: Labels.
        seed: Random seed.

    Returns:
        Dictionary of results.
    """
    results = {"cv_results": {}, "train_test_results": {}, "comparison": []}

    # Define methods to compare
    methods = [
        ("majority", "raw", False),
        ("logistic_regression", "hog", False),
        ("logistic_regression", "hog", True),  # With PCA
        ("logistic_regression", "lbp", False),
        ("linear_svm", "hog", False),
        ("random_forest", "hog", False),
    ]

    for model_name, feature_type, use_pca in methods:
        key = f"{model_name}_{feature_type}"
        if use_pca:
            key += "_pca"

        logger.info(f"\n{'=' * 60}")
        logger.info(f"Evaluating: {key}")
        logger.info(f"{'=' * 60}")

        # Cross-validation
        cv_result = run_cross_validation(
            images,
            labels,
            model_name=model_name,
            feature_type=feature_type,
            use_pca=use_pca,
            seed=seed,
        )
        results["cv_results"][key] = cv_result.to_dict()

        # Train/test split
        tt_result, _ = run_train_test_split(
            images,
            labels,
            model_name=model_name,
            feature_type=feature_type,
            use_pca=use_pca,
            seed=seed,
        )
        results["train_test_results"][key] = tt_result.to_dict()

        # Add to comparison
        results["comparison"].append(
            {
                "method": key,
                "cv_auc_mean": cv_result.mean_metrics.get("roc_auc", 0),
                "cv_auc_std": cv_result.std_metrics.get("roc_auc", 0),
                "tt_test_auc": tt_result.test_metrics.get("roc_auc", 0),
                "training_time": cv_result.training_time,
            }
        )

    # Sort comparison by CV AUC
    results["comparison"] = sorted(
        results["comparison"], key=lambda x: x["cv_auc_mean"], reverse=True
    )

    # Print comparison table
    logger.info("\n" + "=" * 80)
    logger.info("METHOD COMPARISON")
    logger.info("=" * 80)
    logger.info(f"{'Method':<35} {'CV AUC':<20} {'Test AUC':<15} {'Time (s)':<10}")
    logger.info("-" * 80)

    for row in results["comparison"]:
        cv_auc = f"{row['cv_auc_mean']:.4f} ± {row['cv_auc_std']:.4f}"
        logger.info(
            f"{row['method']:<35} {cv_auc:<20} "
            f"{row['tt_test_auc']:.4f}{'':<10} {row['training_time']:.1f}"
        )

    logger.info("=" * 80)

    return results


def bootstrap_confidence_interval(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    metric_fn: callable,
    n_bootstrap: int = CV_CONFIG.N_BOOTSTRAP,
    ci: float = CV_CONFIG.BOOTSTRAP_CI,
    seed: int = REPRO_CONFIG.SEED,
) -> Tuple[float, float, float]:
    """
    Calculate bootstrap confidence interval for a metric.

    Args:
        y_true: True labels.
        y_pred_proba: Predicted probabilities.
        metric_fn: Function to calculate metric.
        n_bootstrap: Number of bootstrap samples.
        ci: Confidence level.
        seed: Random seed.

    Returns:
        Tuple of (point estimate, lower bound, upper bound).
    """
    set_all_seeds(seed)

    n = len(y_true)
    scores = []

    for _ in range(n_bootstrap):
        # Bootstrap sample
        idx = np.random.choice(n, size=n, replace=True)
        score = metric_fn(y_true[idx], y_pred_proba[idx])
        scores.append(score)

    scores = np.array(scores)
    point_estimate = metric_fn(y_true, y_pred_proba)

    # Calculate confidence interval
    alpha = (1 - ci) / 2
    lower = np.percentile(scores, alpha * 100)
    upper = np.percentile(scores, (1 - alpha) * 100)

    return point_estimate, lower, upper


def save_training_results(results: Dict[str, Any], filepath: Path) -> Path:
    """Save training results to JSON."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, "w") as f:
        json.dump(results, f, indent=2, default=str)

    logger.info(f"Results saved to {filepath}")
    return filepath


if __name__ == "__main__":
    # Example usage
    print("Training module")

    # Create dummy data
    np.random.seed(42)
    n_samples = 100
    img_size = 64

    images = [
        np.random.randint(0, 256, (img_size, img_size, 3), dtype=np.uint8)
        for _ in range(n_samples)
    ]
    labels = np.random.randint(0, 2, n_samples)

    # Test cross-validation
    cv_result = run_cross_validation(
        images, labels, model_name="logistic_regression", feature_type="raw", n_folds=3
    )

    print(cv_result.summary())
