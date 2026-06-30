"""Train a self-organizing map classifier on the pneumonia dataset."""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.dataset.loader import PneumoniaDataset  # noqa: E402
from src.experiments import log_run  # noqa: E402
from src.models.som import SelfOrganizingMap  # noqa: E402


def _resolve_dataset_root(split: str) -> Path:
    for name in ("chest_xray", "chest_Xray"):
        candidate = _REPO_ROOT / "data" / name / split
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Dataset pneumonie introuvable pour le split {split}.")


def _load_split(split: str, image_size: int, limit: int | None, seed: int):
    dataset = PneumoniaDataset(
        root=_resolve_dataset_root(split),
        image_size=image_size,
        output_format="flat",
        n_classes=2,
        seed=seed,
        verbose=False,
    )
    X, y = dataset.load()
    if limit is not None and limit < len(X):
        by_class: dict[int, list[int]] = {}
        for index, label in enumerate(y):
            by_class.setdefault(label, []).append(index)
        rng = random.Random(seed)
        keep: list[int] = []
        per_class = max(1, limit // len(by_class))
        for indices in by_class.values():
            rng.shuffle(indices)
            keep.extend(indices[:per_class])
        rng.shuffle(keep)
        X = [X[i] for i in keep]
        y = [y[i] for i in keep]
    return X, y


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--height", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.3)
    parser.add_argument("--sigma", type=float, default=None)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="checkpoints/som/som_pneumonia")
    args = parser.parse_args(argv)

    X_train, y_train = _load_split("train", args.image_size, args.train_limit, args.seed)
    X_test, y_test = _load_split("test", args.image_size, args.test_limit, args.seed)

    model = SelfOrganizingMap(
        width=args.width,
        height=args.height,
        learning_rate=args.lr,
        sigma=args.sigma,
        seed=args.seed,
    )
    started = time.monotonic()
    model.train(X_train, epochs=args.epochs)
    model.fit_labels(X_train, y_train)
    duration = time.monotonic() - started
    report = model.evaluate(X_test, y_test)
    checkpoint = model.save(_REPO_ROOT / args.output)

    log_run({
        "algo": "som",
        "dataset": "pneumonia",
        "seed": args.seed,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": "",
        "image_size": args.image_size,
        "train_limit": args.train_limit,
        "test_limit": args.test_limit,
        "val_ratio": "",
        "backend": "python",
        "n_classes": 2,
        "activation": "",
        "hidden": f"{args.width}x{args.height}",
        "augment": False,
        "balance": "",
        "accuracy": report["accuracy"],
        "recall_pneumonia": report["per_class"][1]["recall"],
        "f1_macro": report["macro_avg"]["f1"],
        "auc": "",
        "duration_sec": duration,
        "checkpoint_path": str(checkpoint),
        "notes": f"map={args.width}x{args.height}; image_size={args.image_size}",
    })
    print(f"[done] accuracy={report['accuracy'] * 100:.2f}% checkpoint={checkpoint}")


if __name__ == "__main__":
    main()
