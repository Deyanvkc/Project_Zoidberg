"""
Classical ML models for the CAD pneumonia detection pipeline.
Implements Logistic Regression, SVM, Random Forest, and ensemble methods.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
import numpy as np
import joblib
from dataclasses import dataclass

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.base import BaseEstimator, ClassifierMixin

from .config import CLASSICAL_ML_CONFIG

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configuration for a classical ML model."""

    name: str
    model_class: Any
    param_grid: Dict[str, List]
    use_scaler: bool = True
    use_pca: bool = False
    pca_components: Optional[int] = None


class MajorityClassifier(BaseEstimator, ClassifierMixin):
    """
    Sanity baseline: always predicts the majority class.
    """

    def __init__(self):
        self.majority_class_ = None
        self.class_distribution_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MajorityClassifier":
        """Fit by finding the majority class."""
        unique, counts = np.unique(y, return_counts=True)
        self.majority_class_ = unique[np.argmax(counts)]
        self.class_distribution_ = dict(zip(unique, counts))
        logger.info(
            f"Majority class: {self.majority_class_} "
            f"(count: {max(counts)}/{sum(counts)})"
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict majority class for all samples."""
        return np.full(len(X), self.majority_class_)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return constant probabilities based on class distribution."""
        total = sum(self.class_distribution_.values())
        n_classes = len(self.class_distribution_)

        proba = np.zeros((len(X), n_classes))
        for cls, count in self.class_distribution_.items():
            proba[:, int(cls)] = count / total

        return proba

    def get_params(self, deep: bool = True) -> Dict:
        return {}

    def set_params(self, **params) -> "MajorityClassifier":
        return self


class ClassicalMLPipeline:
    """
    Pipeline for classical ML models with optional preprocessing.
    """

    def __init__(
        self,
        model_name: str = "logistic_regression",
        use_scaler: bool = True,
        use_pca: bool = False,
        pca_components: Optional[int] = None,
        random_state: int = 42,
    ):
        """
        Initialize the ML pipeline.

        Args:
            model_name: Name of the model to use.
            use_scaler: Whether to apply standard scaling.
            use_pca: Whether to apply PCA dimensionality reduction.
            pca_components: Number of PCA components (None = auto).
            random_state: Random seed.
        """
        self.model_name = model_name
        self.use_scaler = use_scaler
        self.use_pca = use_pca
        self.pca_components = pca_components
        self.random_state = random_state

        self.pipeline = None
        self.best_params_ = None
        self.cv_results_ = None

    def _get_base_model(self) -> BaseEstimator:
        """Get the base model instance."""
        models = {
            "majority": MajorityClassifier(),
            "logistic_regression": LogisticRegression(
                max_iter=CLASSICAL_ML_CONFIG.LR_MAX_ITER,
                solver=CLASSICAL_ML_CONFIG.LR_SOLVER,
                random_state=self.random_state,
            ),
            "svm": SVC(probability=True, random_state=self.random_state),
            "linear_svm": LinearSVC(max_iter=5000, random_state=self.random_state),
            "random_forest": RandomForestClassifier(
                random_state=self.random_state, n_jobs=-1
            ),
            "gradient_boosting": GradientBoostingClassifier(
                random_state=self.random_state
            ),
        }

        if self.model_name not in models:
            raise ValueError(
                f"Unknown model: {self.model_name}. Available: {list(models.keys())}"
            )

        return models[self.model_name]

    def _get_param_grid(self) -> Dict[str, List]:
        """Get the hyperparameter grid for the model."""
        param_grids = {
            "majority": {},
            "logistic_regression": {"classifier__C": CLASSICAL_ML_CONFIG.LR_C_VALUES},
            "svm": {
                "classifier__C": CLASSICAL_ML_CONFIG.SVM_C_VALUES,
                "classifier__kernel": ["linear", "rbf"],
            },
            "linear_svm": {"classifier__C": CLASSICAL_ML_CONFIG.SVM_C_VALUES},
            "random_forest": {
                "classifier__n_estimators": CLASSICAL_ML_CONFIG.RF_N_ESTIMATORS,
                "classifier__max_depth": CLASSICAL_ML_CONFIG.RF_MAX_DEPTH,
            },
            "gradient_boosting": {
                "classifier__n_estimators": CLASSICAL_ML_CONFIG.GB_N_ESTIMATORS,
                "classifier__learning_rate": CLASSICAL_ML_CONFIG.GB_LEARNING_RATE,
                "classifier__max_depth": CLASSICAL_ML_CONFIG.GB_MAX_DEPTH,
            },
        }

        return param_grids.get(self.model_name, {})

    def _build_pipeline(self) -> Pipeline:
        """Build the sklearn pipeline."""
        from sklearn.decomposition import PCA

        steps = []

        # Add scaler
        if self.use_scaler:
            steps.append(("scaler", StandardScaler()))

        # Add PCA
        if self.use_pca:
            n_components = self.pca_components or 0.95  # 95% variance
            steps.append(
                ("pca", PCA(n_components=n_components, random_state=self.random_state))
            )

        # Add classifier
        steps.append(("classifier", self._get_base_model()))

        return Pipeline(steps)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ClassicalMLPipeline":
        """
        Fit the pipeline on training data.

        Args:
            X: Feature matrix.
            y: Labels.

        Returns:
            Self.
        """
        self.pipeline = self._build_pipeline()
        self.pipeline.fit(X, y)

        logger.info(f"Fitted {self.model_name} pipeline")
        return self

    def fit_with_cv(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cv: int = 5,
        scoring: str = "roc_auc",
        n_iter: Optional[int] = None,
    ) -> "ClassicalMLPipeline":
        """
        Fit with cross-validation for hyperparameter tuning.

        Args:
            X: Feature matrix.
            y: Labels.
            cv: Number of CV folds.
            scoring: Scoring metric.
            n_iter: Number of iterations for randomized search (None = grid search).

        Returns:
            Self.
        """
        self.pipeline = self._build_pipeline()
        param_grid = self._get_param_grid()

        if not param_grid:
            # No hyperparameters to tune
            self.pipeline.fit(X, y)
            logger.info(f"Fitted {self.model_name} (no hyperparameters to tune)")
            return self

        # Choose search strategy
        if n_iter is not None:
            search = RandomizedSearchCV(
                self.pipeline,
                param_grid,
                n_iter=n_iter,
                cv=cv,
                scoring=scoring,
                random_state=self.random_state,
                n_jobs=-1,
                verbose=1,
            )
        else:
            search = GridSearchCV(
                self.pipeline, param_grid, cv=cv, scoring=scoring, n_jobs=-1, verbose=1
            )

        search.fit(X, y)

        self.pipeline = search.best_estimator_
        self.best_params_ = search.best_params_
        self.cv_results_ = search.cv_results_

        logger.info(f"Best params for {self.model_name}: {self.best_params_}")
        logger.info(f"Best CV score: {search.best_score_:.4f}")

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        if self.pipeline is None:
            raise RuntimeError("Pipeline not fitted. Call fit() first.")
        return self.pipeline.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if self.pipeline is None:
            raise RuntimeError("Pipeline not fitted. Call fit() first.")

        # LinearSVC doesn't have predict_proba
        if hasattr(self.pipeline, "predict_proba"):
            return self.pipeline.predict_proba(X)
        else:
            # Use decision function as proxy

            logger.warning("Using decision function for probability estimation")
            decision = self.pipeline.decision_function(X)
            # Convert to probabilities using sigmoid
            proba = 1 / (1 + np.exp(-decision))
            return np.column_stack([1 - proba, proba])

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """Get feature importance if available."""
        if self.pipeline is None:
            return None

        classifier = self.pipeline.named_steps.get("classifier")

        if hasattr(classifier, "feature_importances_"):
            return classifier.feature_importances_
        elif hasattr(classifier, "coef_"):
            return np.abs(classifier.coef_).ravel()

        return None

    def save(self, filepath: Path) -> Path:
        """Save the fitted pipeline."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        save_data = {
            "pipeline": self.pipeline,
            "model_name": self.model_name,
            "use_scaler": self.use_scaler,
            "use_pca": self.use_pca,
            "pca_components": self.pca_components,
            "best_params": self.best_params_,
        }

        joblib.dump(save_data, filepath)
        logger.info(f"Model saved to {filepath}")
        return filepath

    def load(self, filepath: Path) -> "ClassicalMLPipeline":
        """Load a fitted pipeline."""
        filepath = Path(filepath)
        data = joblib.load(filepath)

        self.pipeline = data["pipeline"]
        self.model_name = data["model_name"]
        self.use_scaler = data["use_scaler"]
        self.use_pca = data["use_pca"]
        self.pca_components = data["pca_components"]
        self.best_params_ = data.get("best_params")

        logger.info(f"Model loaded from {filepath}")
        return self


def create_model_configs() -> List[ModelConfig]:
    """Create configurations for all classical ML models to evaluate."""
    configs = [
        # Sanity baseline
        ModelConfig(
            name="majority",
            model_class=MajorityClassifier,
            param_grid={},
            use_scaler=False,
            use_pca=False,
        ),
        # Logistic Regression
        ModelConfig(
            name="logistic_regression",
            model_class=LogisticRegression,
            param_grid={"C": CLASSICAL_ML_CONFIG.LR_C_VALUES},
            use_scaler=True,
            use_pca=False,
        ),
        # Logistic Regression with PCA
        ModelConfig(
            name="logistic_regression_pca",
            model_class=LogisticRegression,
            param_grid={"C": CLASSICAL_ML_CONFIG.LR_C_VALUES},
            use_scaler=True,
            use_pca=True,
            pca_components=50,
        ),
        # Linear SVM
        ModelConfig(
            name="linear_svm",
            model_class=LinearSVC,
            param_grid={"C": CLASSICAL_ML_CONFIG.SVM_C_VALUES},
            use_scaler=True,
            use_pca=False,
        ),
        # Random Forest
        ModelConfig(
            name="random_forest",
            model_class=RandomForestClassifier,
            param_grid={
                "n_estimators": CLASSICAL_ML_CONFIG.RF_N_ESTIMATORS,
                "max_depth": CLASSICAL_ML_CONFIG.RF_MAX_DEPTH,
            },
            use_scaler=False,  # Tree-based models don't need scaling
            use_pca=False,
        ),
    ]

    return configs


def train_all_classical_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cv: int = 5,
    save_dir: Optional[Path] = None,
) -> Dict[str, ClassicalMLPipeline]:
    """
    Train all classical ML models and return the fitted pipelines.

    Args:
        X_train: Training features.
        y_train: Training labels.
        X_val: Validation features.
        y_val: Validation labels.
        cv: Number of CV folds for hyperparameter tuning.
        save_dir: Directory to save models.

    Returns:
        Dictionary of model name to fitted pipeline.
    """
    configs = create_model_configs()
    models = {}

    for config in configs:
        logger.info(f"\nTraining {config.name}...")

        pipeline = ClassicalMLPipeline(
            model_name=config.name.split("_pca")[0],  # Remove _pca suffix
            use_scaler=config.use_scaler,
            use_pca=config.use_pca,
            pca_components=config.pca_components,
        )

        # Fit with CV for hyperparameter tuning
        pipeline.fit_with_cv(X_train, y_train, cv=cv)

        # Evaluate on validation set
        val_proba = pipeline.predict_proba(X_val)[:, 1]
        from sklearn.metrics import roc_auc_score

        val_auc = roc_auc_score(y_val, val_proba)
        logger.info(f"{config.name} validation AUC: {val_auc:.4f}")

        models[config.name] = pipeline

        # Save model
        if save_dir is not None:
            save_path = Path(save_dir) / f"{config.name}.joblib"
            pipeline.save(save_path)

    return models


if __name__ == "__main__":
    # Example usage
    print("Classical ML models module")

    # Create dummy data
    np.random.seed(42)
    X = np.random.randn(100, 50)
    y = np.random.randint(0, 2, 100)

    # Test majority classifier
    majority = MajorityClassifier()
    majority.fit(X, y)
    preds = majority.predict(X[:5])
    proba = majority.predict_proba(X[:5])
    print(f"Majority predictions: {preds}")
    print(f"Majority probabilities: {proba}")

    # Test pipeline
    pipeline = ClassicalMLPipeline(model_name="logistic_regression")
    pipeline.fit(X, y)
    print(f"Pipeline predictions: {pipeline.predict(X[:5])}")
