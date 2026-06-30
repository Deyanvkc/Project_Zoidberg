"""Tracking minimaliste des experiments d'entrainement.

Au lieu de jongler avec mlflow ou wandb, on garde un simple CSV append-only
``experiments/runs.csv``. Chaque ligne = un run, avec hyperparametres,
metriques finales, chemin du checkpoint.

API :

    from src.experiments import log_run

    log_run({
        "algo": "cnn",
        "dataset": "pneumonia",
        "seed": 42,
        "epochs": 30,
        "lr": 0.001,
        "batch_size": 16,
        "image_size": 64,
        "train_limit": None,
        "test_limit": None,
        "val_ratio": 0.15,
        "backend": "python",
        "n_classes": 2,
        "augment": True,
        "balance": "oversample",
        "accuracy": 0.91,
        "recall_pneumonia": 0.93,
        "f1_macro": 0.92,
        "auc": 0.96,
        "duration_sec": 3600,
        "checkpoint_path": "checkpoints/cnn/run_42.json",
    })

Le CSV est cree au premier appel et complete a chaque run.
"""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Any


# Colonnes officielles — ordre stable pour faciliter la lecture humaine.
COLUMNS = [
    "date",
    "algo",
    "dataset",
    "seed",
    "epochs",
    "lr",
    "batch_size",
    "image_size",
    "train_limit",
    "test_limit",
    "val_ratio",
    "backend",
    "n_classes",
    "activation",
    "hidden",
    "augment",
    "balance",
    "accuracy",
    "recall_pneumonia",
    "f1_macro",
    "auc",
    "duration_sec",
    "checkpoint_path",
    "notes",
]


def _resolve_csv_path() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    csv_path = repo_root / "experiments" / "runs.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    return csv_path


def log_run(record: dict[str, Any], csv_path: Path | None = None) -> Path:
    """Ajoute une ligne au CSV des experiments.

    Args:
        record: dict avec les champs (cf. ``COLUMNS``). Les champs absents
            sont laisses vides ; les champs en trop sont ignores.
        csv_path: surcharge optionnelle (utile pour les tests).

    Returns:
        Le Path du CSV ecrit.
    """
    csv_path = csv_path or _resolve_csv_path()
    is_new = not csv_path.exists()

    record = dict(record)
    record.setdefault("date", datetime.utcnow().isoformat(timespec="seconds"))

    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if is_new:
            writer.writeheader()
        writer.writerow({c: record.get(c, "") for c in COLUMNS})

    return csv_path


def list_runs(csv_path: Path | None = None) -> list[dict]:
    """Lit toutes les lignes du CSV des experiments.

    Returns:
        Liste de dicts, vide si le CSV n'existe pas encore.
    """
    csv_path = csv_path or _resolve_csv_path()
    if not csv_path.exists():
        return []
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)
