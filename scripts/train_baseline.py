"""Entrainement CLI de la regression logistique sur Chest X-Ray Pneumonia."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.dataset.loader import PneumoniaDataset  # noqa: E402
from src.experiments import log_run  # noqa: E402
from src.models.baseline import BaselineModel  # noqa: E402


def _resolve_dataset_root(split: str) -> Path:
    for name in ("chest_Xray", "chest_xray"):
        candidate = _REPO_ROOT / "data" / name / split
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Dataset introuvable pour le split '{split}'")


def _limit_stratified(X: list, y: list[int], limit: int | None, seed: int) -> tuple[list, list[int]]:
    if limit is None or limit >= len(X):
        return X, y

    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {}
    for idx, label in enumerate(y):
        by_class.setdefault(label, []).append(idx)

    per_class = max(1, limit // len(by_class))
    keep: list[int] = []
    for indices in by_class.values():
        shuffled = list(indices)
        rng.shuffle(shuffled)
        keep.extend(shuffled[:per_class])
    rng.shuffle(keep)
    return [X[i] for i in keep], [y[i] for i in keep]


def _load_split(split: str, image_size: int, limit: int | None, seed: int) -> tuple[list, list[int]]:
    ds = PneumoniaDataset(
        root=_resolve_dataset_root(split),
        image_size=image_size,
        output_format="flat",
        n_classes=2,
        seed=seed,
        verbose=False,
    )
    X, y = ds.load()
    return _limit_stratified(X, y, limit, seed)


def _save_baseline(model: BaselineModel, output_path: str) -> Path:
    path = Path(output_path).with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump({"W": model.w, "B": model.b}, f)
    return path


def train_baseline(
    epochs: int,
    learning_rate: float,
    image_size: int,
    train_limit: int | None,
    test_limit: int | None,
    output_path: str,
    seed: int,
) -> dict:
    random.seed(seed)
    X_train, y_train = _load_split("train", image_size, train_limit, seed)
    X_test, y_test = _load_split("test", image_size, test_limit, seed)

    model = BaselineModel()
    start = time.monotonic()
    model.train(X_train, y_train, epochs=epochs, learning_rate=learning_rate)
    duration = time.monotonic() - start

    report = model.evaluate(X_test, y_test)
    checkpoint = _save_baseline(model, output_path)
    log_run({
        "algo": "baseline_lr",
        "dataset": "pneumonia",
        "seed": seed,
        "epochs": epochs,
        "lr": learning_rate,
        "batch_size": 1,
        "image_size": image_size,
        "train_limit": train_limit,
        "test_limit": test_limit,
        "val_ratio": "",
        "backend": "python",
        "n_classes": 2,
        "activation": "sigmoid",
        "hidden": "",
        "augment": False,
        "balance": "none",
        "accuracy": report["accuracy"],
        "recall_pneumonia": report["per_class"][1]["recall"],
        "f1_macro": report["macro_avg"]["f1"],
        "auc": report["roc_auc"],
        "duration_sec": round(duration, 3),
        "checkpoint_path": str(checkpoint),
    })
    print(f"[done] accuracy={report['accuracy'] * 100:.2f}% checkpoint={checkpoint}")
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", "--learning-rate", dest="learning_rate", type=float, default=0.005)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--output", type=str, default="checkpoints/baseline/baseline_lr")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    train_baseline(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        image_size=args.image_size,
        train_limit=args.train_limit,
        test_limit=args.test_limit,
        output_path=args.output,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
