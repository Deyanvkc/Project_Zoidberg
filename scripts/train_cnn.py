"""Entrainement CNN sur le dataset Chest X-Ray Pneumonia.

Calque sur train_mnist.py mais consomme le pipeline data unifie
(src.dataset.loader.PneumoniaDataset). Compatible Python pur ou Numba/CUDA.

Usage typique :

    # Smoke test — 50 images, 3 epochs (verifier que ca tourne)
    python scripts/train_cnn.py --train-limit 50 --test-limit 30 --epochs 3 --backend python

    # Run reel
    python scripts/train_cnn.py --epochs 30 --batch-size 16 --lr 0.001 \\
        --backend numba --augment --balance oversample \\
        --output checkpoints/cnn/cnn_pneumonia_aug_balance

Architecture par defaut pour 64x64 :
    Conv(16,5x5) -> ReLU -> Pool(2x2)   -> (16, 30, 30)
    Conv(32,3x3) -> ReLU -> Pool(2x2)   -> (32, 14, 14)
    Conv(64,3x3) -> ReLU -> Pool(2x2)   -> (64,  6,  6)
    Flatten + FC(2304 -> 128) + ReLU
    FC(128 -> 2) + Softmax (MULTI_CLASS, equivalent binaire 2 sorties)
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import train_mnist  # noqa: E402 — reuse load_backend, compute_fc_input_size, etc.
from model_io import save_training_state  # noqa: E402
from src.dataset.loader import PneumoniaDataset  # noqa: E402


# Specs par defaut adaptees a 64x64. La taille FC est calculee par
# compute_fc_input_size — pas d'arithmetique manuelle a maintenir.
DEFAULT_CONV_POOL_SPECS_64 = [
    {"type": "conv", "nb_filters": 16, "filter_size": 5},   # 64 -> 60
    {"type": "pool", "stride": 2},                           # 60 -> 30
    {"type": "conv", "nb_filters": 32, "filter_size": 3},   # 30 -> 28
    {"type": "pool", "stride": 2},                           # 28 -> 14
    {"type": "conv", "nb_filters": 64, "filter_size": 3},   # 14 -> 12
    {"type": "pool", "stride": 2},                           # 12 ->  6
]


# --- Construction du reseau --------------------------------------------

def build_pneumonia_network(backend, image_size: int = 64, n_classes: int = 2):
    """Construit un CNN adapte a `image_size`x`image_size` -> n_classes sorties.

    Reutilise les couches du backend selectionne (python pur ou numba).
    """
    ConvolutionalLayer = backend["ConvolutionalLayer"]
    PoolingLayer = backend["PoolingLayer"]
    FlattenLayer = backend["FlattenLayer"]
    FullyConnectedLayer = backend["FullyConnectedLayer"]
    ReLULayer = backend["ReLULayer"]
    NeuralNetwork = backend["NeuralNetwork"]
    ProblemType = backend["ProblemType"]

    fc_input_size = train_mnist.compute_fc_input_size(
        (1, image_size, image_size), DEFAULT_CONV_POOL_SPECS_64
    )

    layers = [
        ConvolutionalLayer(nb_filters=16, filter_size=5, input_depth=1),
        ReLULayer(),
        PoolingLayer(pool_size=2, stride=2, pooling_mode="max", padding=False),

        ConvolutionalLayer(nb_filters=32, filter_size=3, input_depth=16),
        ReLULayer(),
        PoolingLayer(pool_size=2, stride=2, pooling_mode="max", padding=False),

        ConvolutionalLayer(nb_filters=64, filter_size=3, input_depth=32),
        ReLULayer(),
        PoolingLayer(pool_size=2, stride=2, pooling_mode="max", padding=False),

        FlattenLayer(),
        FullyConnectedLayer(input_size=fc_input_size, output_size=128),
        ReLULayer(),
        FullyConnectedLayer(input_size=128, output_size=n_classes),
    ]

    # output=2 + softmax (MULTI_CLASS) = equivalent binaire mais code plus
    # generique (extensible a 3 classes pour le bonus virus/bacteria).
    return NeuralNetwork(layers=layers, problem_type=ProblemType.MULTI_CLASS)


# --- Preparation des donnees -------------------------------------------

def _one_hot(label: int, n_classes: int) -> list[float]:
    v = [0.0] * n_classes
    v[label] = 1.0
    return v


def _resolve_dataset_root(split: str) -> Path:
    """Trouve data/chest_xray ou data/chest_Xray (les deux orthographes acceptees)."""
    for name in ("chest_Xray", "chest_xray"):
        candidate = _REPO_ROOT / "data" / name / split
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Dataset introuvable pour le split '{split}' — "
        f"voir docs/INSTALL.md §5"
    )


def load_pneumonia_split(
    split: str,
    image_size: int = 64,
    n_classes: int = 2,
    augment: bool = False,
    balance: str | None = None,
    limit: int | None = None,
    seed: int = 42,
    verbose: bool = True,
):
    """Charge un split pneumonie pret a etre passe au CNN.

    Returns:
        (X, y_onehot, y_raw) :
            X         = list de tenseurs (1, H, W)
            y_onehot  = list de vecteurs one-hot de longueur n_classes
            y_raw     = list d'entiers (utile pour evaluate_accuracy)
    """
    root = _resolve_dataset_root(split)

    # Augmentations par defaut pour le mode --augment
    augmentations: list = []
    if augment:
        augmentations = [
            ("rotation",    {"max_angle": 10,             "p": 0.7}),
            ("translation", {"max_shift": 4,              "p": 0.5}),
            ("brightness",  {"factor_range": (0.85, 1.15), "p": 0.6}),
            ("contrast",    {"factor_range": (0.85, 1.15), "p": 0.6}),
            ("blur",        {"max_radius": 0.6,           "p": 0.3}),
        ]

    ds = PneumoniaDataset(
        root=root,
        image_size=image_size,
        output_format="tensor3d",
        n_classes=n_classes,
        augmentations=augmentations,
        balance_strategy=balance,
        seed=seed,
        verbose=verbose,
    )

    X, y_raw = ds.load()

    # Limit optionnel pour smoke / convergence tests
    if limit is not None and limit < len(X):
        # Echantillonnage stratifie pour preserver le ratio des classes meme avec un petit budget
        rng = random.Random(seed)
        idx_by_class: dict[int, list[int]] = {}
        for i, lab in enumerate(y_raw):
            idx_by_class.setdefault(lab, []).append(i)
        per_class = max(1, limit // len(idx_by_class))
        keep: list[int] = []
        for lab, indices in idx_by_class.items():
            rng.shuffle(indices)
            keep.extend(indices[:per_class])
        rng.shuffle(keep)
        X = [X[i] for i in keep]
        y_raw = [y_raw[i] for i in keep]
        if verbose:
            print(f"[limit] echantillonne {len(X)} images (ratio classes preserve)")

    y_onehot = [_one_hot(lab, n_classes) for lab in y_raw]
    return X, y_onehot, y_raw


# --- Training principal ------------------------------------------------

def train_pneumonia(
    epochs: int = 30,
    learning_rate: float = 0.001,
    batch_size: int = 16,
    image_size: int = 64,
    n_classes: int = 2,
    backend_name: str = "python",
    augment: bool = False,
    balance: str | None = None,
    train_limit: int | None = None,
    test_limit: int | None = None,
    output_path: str | None = None,
    seed: int = 42,
    early_stop_patience: int = 5,
    on_step=None,
    on_epoch_end=None,
):
    """Boucle d'entrainement complete.

    Returns:
        (network, test_accuracy)
    """
    random.seed(seed)
    backend = train_mnist.load_backend(use_numba=(backend_name == "numba"))

    print(
        f"[setup] backend={backend['name']} image_size={image_size} "
        f"epochs={epochs} batch={batch_size} lr={learning_rate} "
        f"augment={augment} balance={balance}"
    )

    print("[load] train ...")
    tr_X, tr_y, tr_raw = load_pneumonia_split(
        "train",
        image_size=image_size, n_classes=n_classes,
        augment=augment, balance=balance,
        limit=train_limit, seed=seed,
    )
    print(f"[load] train: {len(tr_X)} images")

    print("[load] test ...")
    te_X, _, te_raw = load_pneumonia_split(
        "test",
        image_size=image_size, n_classes=n_classes,
        augment=False, balance=None,  # jamais d'aug ni de balancing sur le test
        limit=test_limit, seed=seed,
    )
    print(f"[load] test : {len(te_X)} images")

    print("[build] reseau ...")
    network = build_pneumonia_network(backend, image_size=image_size, n_classes=n_classes)

    # --- Early stopping local -----------------------------------------
    state = {
        "best_loss": float("inf"),
        "patience_counter": 0,
        "epoch_losses": [],
        "epoch_accuracies": [],
    }

    def _on_epoch_end(epoch: int, mean_loss: float, lr: float):
        acc = train_mnist.evaluate_accuracy(network, te_X, te_raw)
        state["epoch_losses"].append(float(mean_loss))
        state["epoch_accuracies"].append(float(acc))
        print(f"[epoch {epoch + 1}/{epochs}] mean_loss={mean_loss:.4f} test_acc={acc * 100:.2f}%")

        if on_epoch_end is not None:
            cb_lr = on_epoch_end(epoch, mean_loss, lr, acc)
            if cb_lr is None:
                return None
            lr = cb_lr

        if early_stop_patience > 0:
            if mean_loss < state["best_loss"]:
                state["best_loss"] = mean_loss
                state["patience_counter"] = 0
            else:
                state["patience_counter"] += 1
                if state["patience_counter"] >= early_stop_patience:
                    print(f"[early-stop] {state['patience_counter']} epochs sans amelioration -> arret")
                    return None
        return lr

    print("[train] go...")
    t0 = time.monotonic()
    network.train(
        dataset=tr_X,
        true_labels=tr_y,
        epochs=epochs,
        learning_rate=learning_rate,
        on_step=on_step,
        on_epoch_end=_on_epoch_end,
        batch_size=batch_size,
        shuffle=True,
    )
    elapsed = time.monotonic() - t0
    print(f"[train] termine en {elapsed:.1f}s")

    # Final eval
    acc = train_mnist.evaluate_accuracy(network, te_X, te_raw)
    print(f"[done] test accuracy finale = {acc * 100:.2f}%")

    if output_path:
        meta = {
            "epoch_losses": state["epoch_losses"],
            "epoch_accuracies": state["epoch_accuracies"],
            "completed_epochs": len(state["epoch_losses"]),
            "backend_name": backend["name"],
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "augment": augment,
            "balance": balance,
            "image_size": image_size,
            "n_classes": n_classes,
        }
        save_training_state(network, output_path, training_meta=meta)
        print(f"[save] checkpoint ecrit dans {output_path}.json")

    return network, acc


# --- CLI ---------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Entrainement CNN sur chest_xray.")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", "--learning-rate", dest="learning_rate", type=float, default=0.001)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--n-classes", type=int, default=2, choices=[2, 3])
    p.add_argument("--backend", choices=["python", "numba"], default="python")
    p.add_argument("--augment", action="store_true",
                   help="active le pipeline d'augmentation par defaut.")
    p.add_argument("--balance", choices=["oversample", "undersample", "class_weight"], default=None)
    p.add_argument("--train-limit", type=int, default=None,
                   help="limite le nombre d'images train (smoke / convergence test).")
    p.add_argument("--test-limit", type=int, default=None)
    p.add_argument("--output", type=str, default=None,
                   help="chemin de sauvegarde (sans extension). Ex: checkpoints/cnn/cnn_pneumonia_v1")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--early-stop-patience", type=int, default=5)
    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    train_pneumonia(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        image_size=args.image_size,
        n_classes=args.n_classes,
        backend_name=args.backend,
        augment=args.augment,
        balance=args.balance,
        train_limit=args.train_limit,
        test_limit=args.test_limit,
        output_path=args.output,
        seed=args.seed,
        early_stop_patience=args.early_stop_patience,
    )


if __name__ == "__main__":
    main()
