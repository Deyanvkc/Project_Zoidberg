"""K-Fold Cross-Validation stratifiee + utilitaire ``run_cv``.

API :

    from src.cross_validation import run_cv

    def make_baseline():
        return BaselineModel()

    folds, agg = run_cv(
        model_factory=make_baseline,
        X=X, y=y,
        k=5, seed=42,
        fit_kwargs={"epochs": 30, "learning_rate": 0.005},
    )
    # folds = [{"accuracy": ..., "f1_macro": ..., "roc_auc": ..., ...}, ...]
    # agg   = {"accuracy_mean": ..., "accuracy_std": ..., ...}

Le ``model_factory`` doit etre une callable sans argument qui produit un
modele frais (poids reinitialises). Il doit exposer :

- ``train(X, y, **fit_kwargs)`` — entrainement
- ``evaluate(X, y) -> dict`` — rapport classification (cf. src.metrics)

Le K-Fold est stratifie via ``src.dataset.splits.stratified_kfold`` —
chaque fold preserve le ratio des classes.
"""
from __future__ import annotations

import math
import time
from typing import Callable, Sequence

from src.dataset.splits import stratified_kfold


# Liste des metriques scalaires qu'on aggregra (mean / std).
_AGGREGATED_METRICS = (
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_precision",
    "weighted_recall",
    "weighted_f1",
    "recall_pneumonia",
    "roc_auc",
    "average_precision",
    "duration_sec",
)


def _flatten_report(report: dict) -> dict[str, float]:
    """Aplatit un classification_report en metriques scalaires.

    Renvoie un dict ``{nom_metrique: valeur}`` pour faciliter l'aggregation.
    Les valeurs ``None`` (ex. ROC-AUC en multi-classes) sont remplacees par
    ``float('nan')``.
    """
    macro = report.get("macro_avg", {})
    weighted = report.get("weighted_avg", {})
    per_class = report.get("per_class", {})
    auc = report.get("roc_auc")
    ap = report.get("average_precision")
    return {
        "accuracy": float(report.get("accuracy", 0.0)),
        "macro_precision": float(macro.get("precision", 0.0)),
        "macro_recall": float(macro.get("recall", 0.0)),
        "macro_f1": float(macro.get("f1", 0.0)),
        "weighted_precision": float(weighted.get("precision", 0.0)),
        "weighted_recall": float(weighted.get("recall", 0.0)),
        "weighted_f1": float(weighted.get("f1", 0.0)),
        "recall_pneumonia": float(per_class.get(1, {}).get("recall", 0.0)),
        "roc_auc": float(auc) if auc is not None else float("nan"),
        "average_precision": float(ap) if ap is not None else float("nan"),
    }


def _mean_std(values: list[float]) -> tuple[float, float]:
    """Calcule (mean, std) d'une liste de floats, en ignorant les NaN."""
    valid = [v for v in values if not math.isnan(v)]
    if not valid:
        return (float("nan"), float("nan"))
    mean = sum(valid) / len(valid)
    if len(valid) < 2:
        return (mean, 0.0)
    var = sum((v - mean) ** 2 for v in valid) / (len(valid) - 1)
    return (mean, math.sqrt(var))


def run_cv(
    model_factory: Callable[[], object],
    X: Sequence,
    y: Sequence[int],
    k: int = 5,
    seed: int = 42,
    fit_kwargs: dict | None = None,
    verbose: bool = True,
) -> tuple[list[dict], dict]:
    """Lance une K-Fold stratifiee sur ``X``, ``y``.

    Args:
        model_factory: callable () -> modele neuf et entrainable.
        X: liste des features.
        y: labels (entiers).
        k: nombre de folds (>= 2).
        seed: seed du shuffle stratifie.
        fit_kwargs: kwargs passes a ``model.train(X_train, y_train, **fit_kwargs)``.
        verbose: si True, log a chaque fold.

    Returns:
        (per_fold_metrics, aggregated_metrics) :
            per_fold_metrics : liste de dicts (un par fold) avec accuracy,
                              macro_*, weighted_*, roc_auc, average_precision,
                              duration_sec.
            aggregated_metrics : dict {metric_mean, metric_std} pour chacune.
    """
    fit_kwargs = fit_kwargs or {}
    per_fold: list[dict] = []

    for fold_i, (train_idx, val_idx) in enumerate(stratified_kfold(list(y), k=k, seed=seed)):
        X_train = [X[i] for i in train_idx]
        y_train = [y[i] for i in train_idx]
        X_val = [X[i] for i in val_idx]
        y_val = [y[i] for i in val_idx]

        model = model_factory()
        t0 = time.monotonic()
        model.train(X_train, y_train, **fit_kwargs)
        train_duration = time.monotonic() - t0

        report = model.evaluate(X_val, y_val)
        scalars = _flatten_report(report)
        scalars["duration_sec"] = train_duration
        scalars["fold"] = fold_i

        per_fold.append({
            "scalars": scalars,
            "report": report,
        })

        if verbose:
            print(
                f"[cv fold {fold_i + 1}/{k}] acc={scalars['accuracy']*100:.2f}% "
                f"f1_macro={scalars['macro_f1']:.3f} "
                f"auc={scalars['roc_auc']:.3f} "
                f"duration={train_duration:.1f}s"
            )

    # Aggregation : mean +/- std sur les metriques scalaires
    aggregated: dict[str, float] = {}
    for m in _AGGREGATED_METRICS:
        values = [f["scalars"].get(m, float("nan")) for f in per_fold]
        mean, std = _mean_std(values)
        aggregated[f"{m}_mean"] = mean
        aggregated[f"{m}_std"] = std

    return per_fold, aggregated
