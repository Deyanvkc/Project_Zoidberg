"""
Evaluation module for the CAD pneumonia detection pipeline.
Implements comprehensive metrics, visualization, and error analysis.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
import numpy as np
import json
from dataclasses import dataclass

from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    brier_score_loss,
    log_loss,
)

from src.utils.config import EVAL_CONFIG
# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Container for evaluation results."""

    model_name: str
    dataset_name: str
    metrics: Dict[str, float]
    confusion_matrix: np.ndarray
    roc_curve: Dict[str, np.ndarray]
    pr_curve: Dict[str, np.ndarray]
    threshold_used: float
    predictions: np.ndarray
    probabilities: np.ndarray
    true_labels: np.ndarray

    def to_dict(self) -> Dict:
        return {
            "model_name": self.model_name,
            "dataset_name": self.dataset_name,
            "metrics": self.metrics,
            "confusion_matrix": self.confusion_matrix.tolist(),
            "threshold_used": self.threshold_used,
        }

    def summary(self) -> str:
        lines = [
            f"\n{'=' * 60}",
            f"Evaluation Results: {self.model_name} on {self.dataset_name}",
            f"{'=' * 60}",
            f"Threshold: {self.threshold_used:.4f}",
            "\nClassification Metrics:",
            f"  ROC-AUC:     {self.metrics.get('roc_auc', 0):.4f}",
            f"  PR-AUC:      {self.metrics.get('pr_auc', 0):.4f}",
            f"  Accuracy:    {self.metrics.get('accuracy', 0):.4f}",
            f"  Precision:   {self.metrics.get('precision', 0):.4f}",
            f"  Recall:      {self.metrics.get('recall', 0):.4f}",
            f"  Specificity: {self.metrics.get('specificity', 0):.4f}",
            f"  F1-Score:    {self.metrics.get('f1', 0):.4f}",
            "\nConfusion Matrix:",
            f"  TN: {self.confusion_matrix[0, 0]:<6} FP: {self.confusion_matrix[0, 1]}",
            f"  FN: {self.confusion_matrix[1, 0]:<6} TP: {self.confusion_matrix[1, 1]}",
            f"{'=' * 60}\n",
        ]
        return "\n".join(lines)


def calculate_all_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray
) -> Dict[str, float]:
    """
    Calculate all classification metrics.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        y_proba: Predicted probabilities for positive class.

    Returns:
        Dictionary of metrics.
    """
    metrics = {}

    # Basic metrics
    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    metrics["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    metrics["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
    metrics["f1"] = float(f1_score(y_true, y_pred, zero_division=0))

    # Specificity (True Negative Rate)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics["specificity"] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    # AUC metrics
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    except ValueError:
        metrics["roc_auc"] = 0.5

    try:
        metrics["pr_auc"] = float(average_precision_score(y_true, y_proba))
    except ValueError:
        metrics["pr_auc"] = 0.0

    # Calibration metrics
    try:
        metrics["brier_score"] = float(brier_score_loss(y_true, y_proba))
    except ValueError:
        metrics["brier_score"] = 1.0

    try:
        metrics["log_loss"] = float(log_loss(y_true, y_proba))
    except ValueError:
        metrics["log_loss"] = 10.0

    return metrics


def find_optimal_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    strategy: str = EVAL_CONFIG.THRESHOLD_STRATEGY,
    target_sensitivity: float = EVAL_CONFIG.TARGET_SENSITIVITY,
) -> float:
    """
    Find optimal classification threshold.

    Args:
        y_true: True labels.
        y_proba: Predicted probabilities.
        strategy: Threshold selection strategy.
        target_sensitivity: Target sensitivity for sensitivity_target strategy.

    Returns:
        Optimal threshold.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)

    if strategy == "youden_j":
        # Maximize Youden's J = Sensitivity + Specificity - 1 = TPR - FPR
        j_scores = tpr - fpr
        optimal_idx = np.argmax(j_scores)

    elif strategy == "sensitivity_target":
        # Find threshold that achieves target sensitivity
        valid_idx = np.where(tpr >= target_sensitivity)[0]
        if len(valid_idx) > 0:
            # Choose the one with highest specificity (lowest FPR)
            optimal_idx = valid_idx[np.argmin(fpr[valid_idx])]
        else:
            optimal_idx = np.argmax(tpr)

    elif strategy == "specificity_target":
        # Find threshold that achieves target specificity
        target_specificity = target_sensitivity  # Reuse parameter
        valid_idx = np.where((1 - fpr) >= target_specificity)[0]
        if len(valid_idx) > 0:
            optimal_idx = valid_idx[np.argmax(tpr[valid_idx])]
        else:
            optimal_idx = np.argmin(fpr)

    elif strategy == "f1_optimal":
        # Find threshold that maximizes F1 score
        precision_vals, recall_vals, pr_thresholds = precision_recall_curve(
            y_true, y_proba
        )
        f1_scores = (
            2 * (precision_vals * recall_vals) / (precision_vals + recall_vals + 1e-10)
        )
        optimal_idx = np.argmax(f1_scores[:-1])  # Last value is always recall=0
        return float(pr_thresholds[optimal_idx])

    else:
        return 0.5

    return float(thresholds[optimal_idx])


def evaluate_model(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    model_name: str = "model",
    dataset_name: str = "dataset",
    threshold: Optional[float] = None,
    threshold_strategy: str = EVAL_CONFIG.THRESHOLD_STRATEGY,
) -> EvaluationResult:
    """
    Comprehensive model evaluation.

    Args:
        y_true: True labels.
        y_proba: Predicted probabilities for positive class.
        model_name: Name of the model.
        dataset_name: Name of the dataset.
        threshold: Classification threshold (None = auto-select).
        threshold_strategy: Strategy for threshold selection.

    Returns:
        EvaluationResult object.
    """
    y_true = np.array(y_true)
    y_proba = np.array(y_proba)

    # Find optimal threshold
    if threshold is None:
        threshold = find_optimal_threshold(y_true, y_proba, threshold_strategy)

    # Get predictions
    y_pred = (y_proba >= threshold).astype(int)

    # Calculate metrics
    metrics = calculate_all_metrics(y_true, y_pred, y_proba)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    # ROC curve
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_proba)
    roc_data = {"fpr": fpr, "tpr": tpr, "thresholds": roc_thresholds}

    # Precision-Recall curve
    precision, recall, pr_thresholds = precision_recall_curve(y_true, y_proba)
    pr_data = {"precision": precision, "recall": recall, "thresholds": pr_thresholds}

    result = EvaluationResult(
        model_name=model_name,
        dataset_name=dataset_name,
        metrics=metrics,
        confusion_matrix=cm,
        roc_curve=roc_data,
        pr_curve=pr_data,
        threshold_used=threshold,
        predictions=y_pred,
        probabilities=y_proba,
        true_labels=y_true,
    )

    logger.info(result.summary())

    return result


def plot_roc_curve(
    results: Union[EvaluationResult, List[EvaluationResult]],
    save_path: Optional[Path] = None,
    title: str = "ROC Curve",
) -> Any:
    """
    Plot ROC curve(s).

    Args:
        results: Single result or list of results.
        save_path: Path to save figure.
        title: Plot title.

    Returns:
        Matplotlib figure.
    """
    import matplotlib.pyplot as plt

    if isinstance(results, EvaluationResult):
        results = [results]

    fig, ax = plt.subplots(figsize=(8, 6))

    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))

    for result, color in zip(results, colors):
        fpr = result.roc_curve["fpr"]
        tpr = result.roc_curve["tpr"]
        auc_score = result.metrics["roc_auc"]

        ax.plot(
            fpr,
            tpr,
            color=color,
            lw=2,
            label=f"{result.model_name} (AUC = {auc_score:.4f})",
        )

    # Diagonal line
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC = 0.50)")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=EVAL_CONFIG.FIGURE_DPI, bbox_inches="tight")
        logger.info(f"ROC curve saved to {save_path}")

    return fig


def plot_precision_recall_curve(
    results: Union[EvaluationResult, List[EvaluationResult]],
    save_path: Optional[Path] = None,
    title: str = "Precision-Recall Curve",
) -> Any:
    """
    Plot Precision-Recall curve(s).

    Args:
        results: Single result or list of results.
        save_path: Path to save figure.
        title: Plot title.

    Returns:
        Matplotlib figure.
    """
    import matplotlib.pyplot as plt

    if isinstance(results, EvaluationResult):
        results = [results]

    fig, ax = plt.subplots(figsize=(8, 6))

    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))

    for result, color in zip(results, colors):
        precision = result.pr_curve["precision"]
        recall = result.pr_curve["recall"]
        ap_score = result.metrics["pr_auc"]

        ax.plot(
            recall,
            precision,
            color=color,
            lw=2,
            label=f"{result.model_name} (AP = {ap_score:.4f})",
        )

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall (Sensitivity)", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=EVAL_CONFIG.FIGURE_DPI, bbox_inches="tight")
        logger.info(f"PR curve saved to {save_path}")

    return fig


def plot_confusion_matrix(
    result: EvaluationResult,
    save_path: Optional[Path] = None,
    normalize: bool = True,
    class_names: List[str] = None,
) -> Any:
    """
    Plot confusion matrix.

    Args:
        result: Evaluation result.
        save_path: Path to save figure.
        normalize: Whether to normalize the matrix.
        class_names: Names for classes.

    Returns:
        Matplotlib figure.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = result.confusion_matrix.astype(float)

    if normalize:
        cm = cm / cm.sum(axis=1, keepdims=True)

    if class_names is None:
        class_names = ["Normal", "Pneumonia"]

    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt=".2%" if normalize else ".0f",
        cmap="Blues",
        ax=ax,
        xticklabels=class_names,
        yticklabels=class_names,
    )

    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(f"Confusion Matrix: {result.model_name}", fontsize=14)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=EVAL_CONFIG.FIGURE_DPI, bbox_inches="tight")
        logger.info(f"Confusion matrix saved to {save_path}")

    return fig


def plot_calibration_curve(
    result: EvaluationResult,
    n_bins: int = EVAL_CONFIG.N_CALIBRATION_BINS,
    save_path: Optional[Path] = None,
) -> Any:
    """
    Plot calibration curve (reliability diagram).

    Args:
        result: Evaluation result.
        n_bins: Number of bins.
        save_path: Path to save figure.

    Returns:
        Matplotlib figure.
    """
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve

    y_true = result.true_labels
    y_proba = result.probabilities

    # Calculate calibration curve
    prob_true, prob_pred = calibration_curve(y_true, y_proba, n_bins=n_bins)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Reliability diagram
    ax1 = axes[0]
    ax1.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    ax1.plot(prob_pred, prob_true, "s-", label=result.model_name)
    ax1.set_xlabel("Mean Predicted Probability", fontsize=12)
    ax1.set_ylabel("Fraction of Positives", fontsize=12)
    ax1.set_title("Calibration Curve", fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Histogram of predictions
    ax2 = axes[1]
    ax2.hist(
        y_proba,
        bins=30,
        range=(0, 1),
        alpha=0.7,
        edgecolor="black",
        label="Predicted probabilities",
    )
    ax2.set_xlabel("Predicted Probability", fontsize=12)
    ax2.set_ylabel("Count", fontsize=12)
    ax2.set_title("Distribution of Predictions", fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=EVAL_CONFIG.FIGURE_DPI, bbox_inches="tight")
        logger.info(f"Calibration curve saved to {save_path}")

    return fig


def analyze_errors(
    result: EvaluationResult,
    image_paths: Optional[List[Path]] = None,
    n_examples: int = 5,
) -> Dict[str, Any]:
    """
    Analyze classification errors.

    Args:
        result: Evaluation result.
        image_paths: Optional paths to images.
        n_examples: Number of examples to show.

    Returns:
        Dictionary with error analysis.
    """
    y_true = result.true_labels
    y_pred = result.predictions
    y_proba = result.probabilities

    # Find false positives and false negatives
    fp_mask = (y_pred == 1) & (y_true == 0)
    fn_mask = (y_pred == 0) & (y_true == 1)

    fp_indices = np.where(fp_mask)[0]
    fn_indices = np.where(fn_mask)[0]

    # Sort by confidence (for FP: high prob, for FN: low prob)
    fp_probs = y_proba[fp_indices]
    fn_probs = y_proba[fn_indices]

    fp_sorted = fp_indices[np.argsort(-fp_probs)][:n_examples]
    fn_sorted = fn_indices[np.argsort(fn_probs)][:n_examples]

    analysis = {
        "n_false_positives": int(np.sum(fp_mask)),
        "n_false_negatives": int(np.sum(fn_mask)),
        "fp_rate": float(np.mean(fp_mask)),
        "fn_rate": float(np.mean(fn_mask)),
        "top_fp_indices": fp_sorted.tolist(),
        "top_fp_probs": y_proba[fp_sorted].tolist() if len(fp_sorted) > 0 else [],
        "top_fn_indices": fn_sorted.tolist(),
        "top_fn_probs": y_proba[fn_sorted].tolist() if len(fn_sorted) > 0 else [],
    }

    if image_paths is not None:
        analysis["top_fp_paths"] = [str(image_paths[i]) for i in fp_sorted]
        analysis["top_fn_paths"] = [str(image_paths[i]) for i in fn_sorted]

    logger.info(f"\nError Analysis for {result.model_name}:")
    logger.info(
        f"  False Positives: {analysis['n_false_positives']} ({analysis['fp_rate']:.2%})"
    )
    logger.info(
        f"  False Negatives: {analysis['n_false_negatives']} ({analysis['fn_rate']:.2%})"
    )

    return analysis


def plot_error_examples(
    result: EvaluationResult,
    images: List[np.ndarray],
    n_examples: int = 3,
    save_path: Optional[Path] = None,
) -> Any:
    """
    Plot examples of classification errors.

    Args:
        result: Evaluation result.
        images: List of images.
        n_examples: Number of examples per error type.
        save_path: Path to save figure.

    Returns:
        Matplotlib figure.
    """
    import matplotlib.pyplot as plt

    y_true = result.true_labels
    y_pred = result.predictions
    y_proba = result.probabilities

    # Find errors
    fp_mask = (y_pred == 1) & (y_true == 0)
    fn_mask = (y_pred == 0) & (y_true == 1)

    fp_indices = np.where(fp_mask)[0][:n_examples]
    fn_indices = np.where(fn_mask)[0][:n_examples]

    n_fp = len(fp_indices)
    n_fn = len(fn_indices)
    n_total = n_fp + n_fn

    if n_total == 0:
        logger.info("No errors to plot!")
        return None

    fig, axes = plt.subplots(2, max(n_examples, 1), figsize=(4 * n_examples, 8))

    # False Positives
    for i in range(n_examples):
        ax = axes[0, i] if n_examples > 1 else axes[0]
        if i < n_fp:
            idx = fp_indices[i]
            img = images[idx]
            if len(img.shape) == 2:
                ax.imshow(img, cmap="gray")
            else:
                ax.imshow(img)
            ax.set_title(f"FP: P={y_proba[idx]:.3f}", color="red")
        ax.axis("off")

    # False Negatives
    for i in range(n_examples):
        ax = axes[1, i] if n_examples > 1 else axes[1]
        if i < n_fn:
            idx = fn_indices[i]
            img = images[idx]
            if len(img.shape) == 2:
                ax.imshow(img, cmap="gray")
            else:
                ax.imshow(img)
            ax.set_title(f"FN: P={y_proba[idx]:.3f}", color="orange")
        ax.axis("off")

    fig.suptitle(
        "Classification Errors\nTop: False Positives, Bottom: False Negatives",
        fontsize=14,
    )
    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=EVAL_CONFIG.FIGURE_DPI, bbox_inches="tight")
        logger.info(f"Error examples saved to {save_path}")

    return fig


def create_results_table(results: List[EvaluationResult]) -> str:
    """
    Create a formatted results table.

    Args:
        results: List of evaluation results.

    Returns:
        Formatted table string.
    """
    headers = [
        "Model",
        "Dataset",
        "ROC-AUC",
        "PR-AUC",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "Threshold",
    ]

    rows = []
    for r in results:
        row = [
            r.model_name,
            r.dataset_name,
            f"{r.metrics.get('roc_auc', 0):.4f}",
            f"{r.metrics.get('pr_auc', 0):.4f}",
            f"{r.metrics.get('accuracy', 0):.4f}",
            f"{r.metrics.get('precision', 0):.4f}",
            f"{r.metrics.get('recall', 0):.4f}",
            f"{r.metrics.get('f1', 0):.4f}",
            f"{r.threshold_used:.4f}",
        ]
        rows.append(row)

    # Calculate column widths
    widths = [
        max(len(str(row[i])) for row in [headers] + rows) + 2
        for i in range(len(headers))
    ]

    # Format table
    separator = "+" + "+".join("-" * w for w in widths) + "+"

    def format_row(row):
        return "|" + "|".join(str(cell).center(w) for cell, w in zip(row, widths)) + "|"

    lines = [
        separator,
        format_row(headers),
        separator,
    ]

    for row in rows:
        lines.append(format_row(row))

    lines.append(separator)

    return "\n".join(lines)


def explain_roc_auc() -> str:
    """
    Generate explanation of ROC-AUC metric.

    Returns:
        Explanation string.
    """
    explanation = """
    ================================================================================
    UNDERSTANDING ROC-AUC (Receiver Operating Characteristic - Area Under Curve)
    ================================================================================
    
    WHAT IT MEASURES:
    -----------------
    ROC-AUC measures the probability that a randomly chosen positive sample 
    (pneumonia case) will be ranked higher than a randomly chosen negative sample 
    (normal case) by the classifier. It quantifies the model's ability to 
    discriminate between classes across all possible classification thresholds.
    
    INTERPRETATION:
    ---------------
    • AUC = 1.0:  Perfect classifier (complete separation of classes)
    • AUC = 0.5:  Random classifier (no discriminative ability)
    • AUC < 0.5:  Worse than random (model has learned inverse relationship)
    
    Typical interpretation scale:
    • 0.90 - 1.00: Excellent
    • 0.80 - 0.90: Good
    • 0.70 - 0.80: Fair
    • 0.60 - 0.70: Poor
    • 0.50 - 0.60: Fail
    
    ADVANTAGES:
    -----------
    1. Threshold-independent: Evaluates all possible operating points
    2. Robust to class imbalance: Unlike accuracy, not biased by class proportions
    3. Probabilistic interpretation: Meaningful probability statement
    4. Comparable: Easy to compare different models
    5. Comprehensive: Considers both sensitivity and specificity
    
    LIMITATIONS:
    ------------
    1. May be optimistic when class imbalance is severe
       → Use PR-AUC (Precision-Recall AUC) as complement
    2. Treats all errors equally
       → In medical screening, false negatives may be more costly
    3. Doesn't directly measure clinical utility
       → Consider decision curve analysis for clinical applications
    
    FOR PNEUMONIA DETECTION:
    ------------------------
    In medical screening, we often prioritize high sensitivity (recall) to avoid 
    missing true cases (false negatives). The ROC curve helps us understand the 
    trade-off between sensitivity and specificity at different thresholds. For 
    screening applications, we might choose a lower threshold to achieve higher 
    sensitivity at the cost of more false positives.
    
    ================================================================================
    """
    return explanation


def save_evaluation_results(results: List[EvaluationResult], filepath: Path) -> Path:
    """
    Save evaluation results to JSON.

    Args:
        results: List of evaluation results.
        filepath: Path to save file.

    Returns:
        Path to saved file.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    data = [r.to_dict() for r in results]

    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)

    logger.info(f"Evaluation results saved to {filepath}")
    return filepath


if __name__ == "__main__":
    # Example usage
    print("Evaluation module")

    # Create dummy data
    np.random.seed(42)
    n = 100
    y_true = np.random.randint(0, 2, n)
    y_proba = np.random.rand(n)

    # Evaluate
    result = evaluate_model(
        y_true, y_proba, model_name="DummyModel", dataset_name="TestData"
    )

    print(result.summary())
    print(explain_roc_auc())
