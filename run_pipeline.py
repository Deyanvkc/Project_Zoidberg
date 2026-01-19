#!/usr/bin/env python3
"""
Complete Pipeline Script for Pneumonia Detection CAD System
Runs the entire workflow from data loading to model evaluation without Jupyter.

Usage:
    python run_pipeline.py [--skip-dl] [--max-samples N] [--quick]

Options:
    --skip-dl      Skip deep learning training (classical ML only)
    --max-samples  Limit dataset size (default: 1500 for WSL, None for full dataset)
    --quick        Quick run with minimal models (for testing)
"""

import sys
import argparse
import logging
from pathlib import Path
import pandas as pd
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# Add src to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import project modules
from src.config import (
    PROJECT_ROOT,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    METRICS_DIR,
    REPRO_CONFIG,
    DATASET_CONFIG,
    CV_CONFIG,
    print_config_summary,
    get_device,
)

from src.utils_repro import set_all_seeds, ExperimentLogger, Timer

from src.data_loading import (
    load_chest_xray_kaggle,
    create_dataframe,
    split_stratified,
    save_split_indices,
    get_class_weights,
)

from src.preprocess import (
    ImagePreprocessor,
    cache_preprocessed_images,
    load_cached_images,
)

from src.train import compare_methods, train_final_model


# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run complete pneumonia detection pipeline"
    )

    # General options
    parser.add_argument(
        "--skip-dl",
        action="store_true",
        help="Skip deep learning training (classical ML only)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=1500,
        help="Limit dataset size (default: 1500, use 0 for full dataset)",
    )
    parser.add_argument(
        "--full-dataset",
        action="store_true",
        help="Use full dataset (overrides --max-samples)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick run with minimal models (for testing)",
    )

    # Deep Learning options
    parser.add_argument(
        "--gpu-memory",
        type=float,
        default=0.9,
        help="Fraction of GPU memory to use (default: 0.9 = 90%%)",
    )
    parser.add_argument(
        "--dl-epochs",
        type=int,
        default=20,
        help="Number of deep learning training epochs (default: 20)",
    )
    parser.add_argument(
        "--dl-batch-size",
        type=int,
        default=32,
        help="Deep learning batch size (default: 32)",
    )
    parser.add_argument(
        "--dl-lr",
        type=float,
        default=1e-4,
        help="Deep learning learning rate (default: 0.0001)",
    )
    parser.add_argument(
        "--dl-patience",
        type=int,
        default=5,
        help="Early stopping patience (default: 5)",
    )
    parser.add_argument(
        "--dl-only",
        action="store_true",
        help="Skip classical ML, only run deep learning",
    )

    return parser.parse_args()


def step_1_setup(args):
    """Step 1: Setup and Configuration"""
    logger.info("=" * 60)
    logger.info("STEP 1: Setup and Configuration")
    logger.info("=" * 60)

    # Set reproducibility seeds
    SEED = REPRO_CONFIG.SEED
    set_all_seeds(SEED)
    logger.info(f"Random seed set to: {SEED}")

    # Initialize experiment logger
    experiment_logger = ExperimentLogger(
        experiment_name="pneumonia_cad_pipeline",
        log_dir=PROJECT_ROOT / "logs",
        seed=SEED,
    )

    # Print configuration summary
    print_config_summary()

    # Check device
    device = get_device()
    logger.info(f"Compute Device: {device}")

    if args.skip_dl:
        logger.info("Deep learning training will be skipped")

    if args.full_dataset:
        args.max_samples = 0
        logger.info("Using full dataset")
    elif args.max_samples > 0:
        logger.info(f"Dataset will be limited to {args.max_samples} samples")
    else:
        logger.info("Using full dataset")

    return experiment_logger, device


def step_2_data_audit(args):
    """Step 2: Data Audit & Exploration"""
    logger.info("\n" + "=" * 60)
    logger.info("STEP 2: Data Audit & Exploration")
    logger.info("=" * 60)

    # Load Dataset A (Kaggle Chest X-Ray)
    data_dir = RAW_DATA_DIR / DATASET_CONFIG.DATASET_A_NAME
    logger.info(f"Loading dataset from: {data_dir}")

    audit = load_chest_xray_kaggle(data_dir)
    images_info = audit.images

    # Create DataFrame for exploration
    images_df = create_dataframe(images_info)

    # Limit dataset size if specified
    if args.max_samples > 0 and len(images_info) > args.max_samples:
        logger.info(
            f"Limiting dataset from {len(images_info)} to {args.max_samples} samples"
        )
        images_info = images_info[: args.max_samples]
        images_df = images_df.iloc[: args.max_samples].reset_index(drop=True)
    else:
        logger.info(f"Using full dataset: {len(images_info)} samples")

    # Extract filepaths and labels
    filepaths_subset = [img.filepath for img in images_info]
    labels_subset = [img.label for img in images_info]

    # Log statistics
    logger.info("\nDataset Statistics:")
    logger.info(f"  Total images: {len(images_info)}")
    logger.info("\nClass distribution:")
    class_counts = images_df["label_name"].value_counts()
    for label, count in class_counts.items():
        logger.info(f"  {label}: {count} ({100 * count / len(images_df):.1f}%)")

    logger.info("\nImage resolution summary:")
    logger.info(
        f"  Mean: {images_df['width'].mean():.0f}x{images_df['height'].mean():.0f}"
    )
    logger.info(
        f"  Min:  {images_df['width'].min():.0f}x{images_df['height'].min():.0f}"
    )
    logger.info(
        f"  Max:  {images_df['width'].max():.0f}x{images_df['height'].max():.0f}"
    )

    return images_info, filepaths_subset, labels_subset


def step_3_preprocessing(filepaths_subset, labels_subset):
    """Step 3: Preprocessing Pipeline"""
    logger.info("\n" + "=" * 60)
    logger.info("STEP 3: Preprocessing Pipeline")
    logger.info("=" * 60)

    # Create preprocessor
    preprocessor = ImagePreprocessor()
    logger.info("Preprocessor configuration:")
    logger.info(f"  target_size: {preprocessor.target_size}")
    logger.info(f"  normalize: {preprocessor.normalize}")
    logger.info(f"  grayscale: {preprocessor.grayscale}")
    logger.info(f"  apply_clahe: {preprocessor.apply_clahe}")

    # Cache preprocessed images
    cache_dir = PROCESSED_DATA_DIR / "preprocessed_cache"
    cache_name = f"{DATASET_CONFIG.DATASET_A_NAME}_224x224"

    logger.info("\nCaching preprocessed images...")
    cache_preprocessed_images(
        filepaths=filepaths_subset,
        labels=labels_subset,
        preprocessor=preprocessor,
        cache_dir=cache_dir,
        cache_name=cache_name,
    )

    # Load from cache
    logger.info("Loading preprocessed images from cache...")
    images, labels = load_cached_images(cache_dir=cache_dir, cache_name=cache_name)

    logger.info(f"Loaded preprocessed images: {images.shape}")
    logger.info(f"Labels shape: {labels.shape}")

    return images, labels


def step_4_train_test_split(images_info, images, labels):
    """Step 4: Train/Val/Test Split Strategy"""
    logger.info("\n" + "=" * 60)
    logger.info("STEP 4: Train/Val/Test Split Strategy")
    logger.info("=" * 60)

    # Create stratified split
    train_idx, val_idx, test_idx = split_stratified(
        images=[images_info[i] for i in range(len(images_info))],
        test_size=CV_CONFIG.TEST_SIZE,
        val_size=CV_CONFIG.VAL_SIZE,
        seed=REPRO_CONFIG.SEED,
    )

    logger.info("Split sizes:")
    logger.info(
        f"  Train: {len(train_idx)} ({100 * len(train_idx) / len(images_info):.1f}%)"
    )
    logger.info(
        f"  Val:   {len(val_idx)} ({100 * len(val_idx) / len(images_info):.1f}%)"
    )
    logger.info(
        f"  Test:  {len(test_idx)} ({100 * len(test_idx) / len(images_info):.1f}%)"
    )

    # Save split indices for reproducibility
    split_name = f"{DATASET_CONFIG.DATASET_A_NAME}_stratified_seed{REPRO_CONFIG.SEED}"
    split_path = save_split_indices(train_idx, val_idx, test_idx, split_name=split_name)
    logger.info(f"Split indices saved to: {split_path}")

    # Create numpy arrays for each split
    X_train, y_train = images[train_idx], labels[train_idx]
    X_val, y_val = images[val_idx], labels[val_idx]
    X_test, y_test = images[test_idx], labels[test_idx]

    logger.info("\nSplit shapes:")
    logger.info(f"  X_train: {X_train.shape}, y_train: {y_train.shape}")
    logger.info(f"  X_val:   {X_val.shape}, y_val:   {y_val.shape}")
    logger.info(f"  X_test:  {X_test.shape}, y_test:  {y_test.shape}")

    # Compute class weights
    class_weights = get_class_weights(y_train)
    logger.info(f"\nClass weights (train split): {class_weights}")

    return train_idx, val_idx, test_idx, X_train, y_train, X_val, y_val, X_test, y_test


def step_5_classical_models(images, labels, args):
    """Step 5: Classical Baseline Models"""
    logger.info("\n" + "=" * 60)
    logger.info("STEP 5: Classical Baseline Models (Cross-Validation)")
    logger.info("=" * 60)

    # Convert to list format for compare_methods
    all_images_list = list(images)
    all_labels_array = labels.astype(int)

    logger.info("Running cross-validation comparison for classical ML models...")
    logger.info("This may take several minutes...")

    with Timer() as timer:
        results = compare_methods(all_images_list, all_labels_array)

    # Timer stores the duration on exit; use .duration or .get_duration()
    duration = timer.get_duration()
    if duration is not None:
        logger.info(f"Classical ML evaluation completed in {duration:.2f} seconds")
    else:
        logger.info("Classical ML evaluation completed (duration not recorded)")

    # Display results
    comparison_df = pd.DataFrame(results["comparison"])
    logger.info("\nClassical methods comparison (sorted by CV AUC):")
    logger.info("\n" + comparison_df.to_string(index=False))

    # Save results
    results_path = METRICS_DIR / "classical_ml_comparison.csv"
    comparison_df.to_csv(results_path, index=False)
    logger.info(f"\nResults saved to: {results_path}")

    return results, comparison_df


def step_6_train_best_classical(images, labels, comparison_df):
    """Step 6: Train and Save Best Classical Model"""
    logger.info("\n" + "=" * 60)
    logger.info("STEP 6: Train and Save Best Classical Model")
    logger.info("=" * 60)

    # Find best model from comparison (use highest CV AUC)
    # Columns come from src.train.compare_methods: method, cv_auc_mean, cv_auc_std, tt_test_auc, training_time
    if (
        "cv_auc_mean" not in comparison_df.columns
        or "method" not in comparison_df.columns
    ):
        raise ValueError(
            f"Unexpected comparison columns: {list(comparison_df.columns)}"
        )

    best_row = comparison_df.loc[comparison_df["cv_auc_mean"].idxmax()]

    # Parse method key, e.g. "logistic_regression_hog_pca" -> model_name="logistic_regression", feature_type="hog_pca"
    method_key = best_row["method"]
    parts = method_key.split("_")
    if len(parts) < 2:
        raise ValueError(f"Unexpected method format: {method_key}")

    model_name = (
        "_".join(parts[:-1]) if method_key.endswith("_pca") else "_".join(parts[:-1])
    )
    feature_type = (
        parts[-1] if not method_key.endswith("_pca") else "_".join(parts[-2:])
    )

    logger.info(
        f"Best model: {method_key} -> {model_name} with {feature_type} features"
    )
    logger.info(f"  CV AUC (mean): {best_row['cv_auc_mean']:.4f}")
    logger.info(f"  Test AUC (train/test): {best_row['tt_test_auc']:.4f}")

    # Train final model
    save_path = MODELS_DIR / "classical" / f"{model_name}_{feature_type}.joblib"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"\nTraining final model and saving to: {save_path}")

    pipeline, _ = train_final_model(
        images=list(images),
        labels=labels,
        model_name=model_name,
        feature_type=feature_type,
        use_pca=False,
        cv_for_params=True,
        save_path=save_path,
    )

    logger.info("Model saved successfully!")
    return save_path


def step_7_deep_learning(args, device, images_info, train_idx, val_idx, test_idx):
    """Step 7: Deep Learning Training (Optional)"""
    if args.skip_dl:
        logger.info("\n" + "=" * 60)
        logger.info("STEP 7: Deep Learning Training (SKIPPED)")
        logger.info("=" * 60)
        logger.info("Skipping deep learning training (--skip-dl flag)")
        return None

    logger.info("\n" + "=" * 60)
    logger.info("STEP 7: Deep Learning Training (GPU)")
    logger.info("=" * 60)

    # Import the training function
    try:
        from train_with_dashboard import train_deep_learning
    except ImportError as e:
        logger.error(f"Could not import DL training module: {e}")
        logger.info("Run separately with: python train_with_dashboard.py")
        return None

    if device == "cpu":
        logger.warning("=" * 60)
        logger.warning("WARNING: No CUDA GPU detected!")
        logger.warning("Deep learning training will be VERY slow on CPU.")
        logger.warning("=" * 60)
        logger.info("Skipping DL training. To force CPU training, run:")
        logger.info("  python train_with_dashboard.py")
        return None

    # GPU is available
    logger.info(f"Using device: {device}")
    logger.info(f"GPU Memory Allocation: {args.gpu_memory * 100:.0f}%")
    logger.info("")
    logger.info("TIP: For live visualization, run in a separate terminal:")
    logger.info("  streamlit run dashboard.py")
    logger.info("")

    # Train deep learning model
    try:
        dl_save_path = train_deep_learning(
            max_samples=args.max_samples if args.max_samples > 0 else None,
            epochs=args.dl_epochs,
            batch_size=args.dl_batch_size,
            learning_rate=args.dl_lr,
            memory_fraction=args.gpu_memory,
            patience=args.dl_patience,
        )

        logger.info(f"\nDeep Learning model saved to: {dl_save_path}")
        return dl_save_path

    except Exception as e:
        logger.error(f"Deep learning training failed: {e}")
        logger.info("You can retry with: python train_with_dashboard.py")
        return None


def step_8_evaluation(X_test, y_test, save_path):
    """Step 8: Final Model Evaluation"""
    logger.info("\n" + "=" * 60)
    logger.info("STEP 8: Final Model Evaluation")
    logger.info("=" * 60)

    if save_path is None or not save_path.exists():
        logger.warning("No trained model found. Skipping evaluation.")
        return None

    logger.info(f"Evaluating model: {save_path}")

    # Load model and evaluate
    # Note: This is a simplified evaluation - you may need to adapt based on your evaluate module
    logger.info("Evaluation functionality can be extended here.")
    logger.info("For now, use inference.py to test the model on new images.")

    return None


def main():
    """Main pipeline execution"""
    args = parse_args()

    logger.info("=" * 60)
    logger.info("PNEUMONIA DETECTION CAD PIPELINE")
    logger.info("=" * 60)
    logger.info(f"Project Root: {PROJECT_ROOT}")
    logger.info(f"Python Version: {sys.version.split()[0]}")

    try:
        # Step 1: Setup
        experiment_logger, device = step_1_setup(args)

        # Step 2: Data Audit
        images_info, filepaths_subset, labels_subset = step_2_data_audit(args)

        # Step 3: Preprocessing
        images, labels = step_3_preprocessing(filepaths_subset, labels_subset)

        # Step 4: Train/Val/Test Split
        train_idx, val_idx, test_idx, X_train, y_train, X_val, y_val, X_test, y_test = (
            step_4_train_test_split(images_info, images, labels)
        )

        # Step 5: Classical Models
        results, comparison_df = step_5_classical_models(images, labels, args)

        # Step 6: Train Best Classical Model
        save_path = step_6_train_best_classical(images, labels, comparison_df)

        # Step 7: Deep Learning (Optional)
        step_7_deep_learning(args, device, images_info, train_idx, val_idx, test_idx)

        # Step 8: Evaluation
        step_8_evaluation(X_test, y_test, save_path)

        logger.info("\n" + "=" * 60)
        logger.info("PIPELINE COMPLETED SUCCESSFULLY!")
        logger.info("=" * 60)
        logger.info("\nNext steps:")
        logger.info(f"  1. Check results in: {METRICS_DIR}")
        logger.info(f"  2. Check saved model: {save_path}")
        logger.info(
            f"  3. Run inference: python inference.py --image <path> --model {save_path} --type sklearn"
        )

    except Exception as e:
        logger.error(f"\nPipeline failed with error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
