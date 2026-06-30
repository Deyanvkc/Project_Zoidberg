"""Entrainement CLI du MLP sur Chest X-Ray Pneumonia."""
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

from scripts.train_baseline import _limit_stratified, _resolve_dataset_root  # noqa: E402
from src.dataset.loader import PneumoniaDataset  # noqa: E402
from src.experiments import log_run  # noqa: E402
from src.models.mlp import MLP  # noqa: E402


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


def _save_mlp(model: MLP, output_path: str) -> Path:
    path = Path(output_path).with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "W1": model.W1,
        "B1": model.B1,
        "W2": model.W2,
        "B2": model.B2,
        "hidden_activation": model.hidden_activation,
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f)
    return path


def train_mlp(
    hidden: int,
    epochs: int,
    learning_rate: float,
    activation: str,
    image_size: int,
    train_limit: int | None,
    test_limit: int | None,
    output_path: str,
    seed: int,
) -> dict:
    random.seed(seed)
    X_train, y_train = _load_split("train", image_size, train_limit, seed)
    X_test, y_test = _load_split("test", image_size, test_limit, seed)

    model = MLP(
        neurones=hidden,
        epochs=epochs,
        learning_rate=learning_rate,
        hidden_activation=activation,
    )
    start = time.monotonic()
    model.train(X_train, y_train)
    duration = time.monotonic() - start

    report = model.evaluate(X_test, y_test)
    checkpoint = _save_mlp(model, output_path)
    log_run({
        "algo": f"mlp_{hidden}_{activation}",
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
        "activation": activation,
        "hidden": hidden,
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
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", "--learning-rate", dest="learning_rate", type=float, default=0.005)
    parser.add_argument("--activation", choices=["sigmoid", "relu"], default="sigmoid")
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--output", type=str, default="checkpoints/mlp/mlp")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    train_mlp(
        hidden=args.hidden,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        activation=args.activation,
        image_size=args.image_size,
        train_limit=args.train_limit,
        test_limit=args.test_limit,
        output_path=args.output,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
