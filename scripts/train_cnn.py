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
from typing import Callable


_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import train_mnist  # noqa: E402 — reuse load_backend, compute_fc_input_size, etc.
from model_io import save_training_state  # noqa: E402
from src.dataset.balancing import compute_class_weights, oversample_minority, undersample_majority  # noqa: E402
from src.dataset.loader import PneumoniaDataset  # noqa: E402
from src.dataset.splits import stratified_train_val_split  # noqa: E402
from src.experiments import log_run  # noqa: E402
from src.metrics import classification_report  # noqa: E402

ProgressCallback = Callable[[str, int, int], None]


# Specs par defaut adaptees a 64x64. La taille FC est calculee par
# compute_fc_input_size — pas d'arithmetique manuelle a maintenir.
DEFAULT_CNN_ARCHITECTURE = "compact"
CNN_ARCHITECTURES = ("compact", "deep")

DEFAULT_CONV_POOL_SPECS_64 = [
    {"type": "conv", "nb_filters": 16, "filter_size": 5},   # 64 -> 60
    {"type": "pool", "stride": 2},                           # 60 -> 30
    {"type": "conv", "nb_filters": 32, "filter_size": 3},   # 30 -> 28
    {"type": "pool", "stride": 2},                           # 28 -> 14
    {"type": "conv", "nb_filters": 64, "filter_size": 3},   # 14 -> 12
    {"type": "pool", "stride": 2},                           # 12 ->  6
    {"type": "conv", "nb_filters": 128, "filter_size": 3},  # 6 -> 4
    {"type": "pool", "stride": 2},                           # 4 -> 2
]

DEEP_CONV_POOL_SPECS_64 = [
    {"type": "conv", "nb_filters": 32, "filter_size": 3},    # 64 -> 62
    {"type": "conv", "nb_filters": 32, "filter_size": 3},    # 62 -> 60
    {"type": "pool", "stride": 2},                           # 60 -> 30
    {"type": "conv", "nb_filters": 64, "filter_size": 3},    # 30 -> 28
    {"type": "conv", "nb_filters": 64, "filter_size": 3},    # 28 -> 26
    {"type": "pool", "stride": 2},                           # 26 -> 13
    {"type": "conv", "nb_filters": 128, "filter_size": 3},   # 13 -> 11
    {"type": "conv", "nb_filters": 128, "filter_size": 3},   # 11 -> 9
    {"type": "pool", "stride": 2},                           # 9 -> 4
    {"type": "conv", "nb_filters": 256, "filter_size": 3},   # 4 -> 2
]


def normalize_cnn_architecture(architecture: str | None) -> str:
    architecture = (architecture or DEFAULT_CNN_ARCHITECTURE).strip().lower()
    if architecture not in CNN_ARCHITECTURES:
        allowed = ", ".join(CNN_ARCHITECTURES)
        raise ValueError(f"Architecture CNN inconnue: {architecture!r}. Valeurs: {allowed}.")
    return architecture


def get_pneumonia_conv_pool_specs(architecture: str | None = None) -> list[dict]:
    architecture = normalize_cnn_architecture(architecture)
    if architecture == "deep":
        return DEEP_CONV_POOL_SPECS_64
    return DEFAULT_CONV_POOL_SPECS_64


def validate_pneumonia_image_size(image_size: int, architecture: str | None = None) -> int:
    """Validate the CNN spatial stack for the requested input size."""
    image_size = int(image_size)
    train_mnist.compute_fc_input_size(
        (1, image_size, image_size), get_pneumonia_conv_pool_specs(architecture)
    )
    return image_size


# --- Construction du reseau --------------------------------------------

def build_pneumonia_network(
    backend,
    image_size: int = 64,
    n_classes: int = 2,
    architecture: str | None = None,
):
    """Construit un CNN adapte a `image_size`x`image_size` -> n_classes sorties.

    Reutilise les couches du backend selectionne (python pur ou numba).
    """
    ConvolutionalLayer = backend["ConvolutionalLayer"]
    PoolingLayer = backend["PoolingLayer"]
    GlobalAveragePoolingLayer = backend["GlobalAveragePoolingLayer"]
    FullyConnectedLayer = backend["FullyConnectedLayer"]
    ReLULayer = backend["ReLULayer"]
    NeuralNetwork = backend["NeuralNetwork"]
    ProblemType = backend["ProblemType"]

    architecture = normalize_cnn_architecture(architecture)
    validate_pneumonia_image_size(image_size, architecture)

    if architecture == "deep":
        layers = [
            ConvolutionalLayer(nb_filters=32, filter_size=3, input_depth=1),
            ReLULayer(),
            ConvolutionalLayer(nb_filters=32, filter_size=3, input_depth=32),
            ReLULayer(),
            PoolingLayer(pool_size=2, stride=2, pooling_mode="max", padding=False),

            ConvolutionalLayer(nb_filters=64, filter_size=3, input_depth=32),
            ReLULayer(),
            ConvolutionalLayer(nb_filters=64, filter_size=3, input_depth=64),
            ReLULayer(),
            PoolingLayer(pool_size=2, stride=2, pooling_mode="max", padding=False),

            ConvolutionalLayer(nb_filters=128, filter_size=3, input_depth=64),
            ReLULayer(),
            ConvolutionalLayer(nb_filters=128, filter_size=3, input_depth=128),
            ReLULayer(),
            PoolingLayer(pool_size=2, stride=2, pooling_mode="max", padding=False),

            ConvolutionalLayer(nb_filters=256, filter_size=3, input_depth=128),
            ReLULayer(),
            GlobalAveragePoolingLayer(),
            FullyConnectedLayer(input_size=256, output_size=64),
            ReLULayer(),
            FullyConnectedLayer(input_size=64, output_size=n_classes),
        ]
    else:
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

            ConvolutionalLayer(nb_filters=128, filter_size=3, input_depth=64),
            ReLULayer(),
            PoolingLayer(pool_size=2, stride=2, pooling_mode="max", padding=False),

            GlobalAveragePoolingLayer(),
            FullyConnectedLayer(input_size=128, output_size=64),
            ReLULayer(),
            FullyConnectedLayer(input_size=64, output_size=n_classes),
        ]

    # output=2 + softmax (MULTI_CLASS) = equivalent binaire mais code plus
    # generique (extensible a 3 classes pour le bonus virus/bacteria).
    return NeuralNetwork(layers=layers, problem_type=ProblemType.MULTI_CLASS)


# --- Preparation des donnees -------------------------------------------

def _one_hot(label: int, n_classes: int) -> list[float]:
    v = [0.0] * n_classes
    v[label] = 1.0
    return v


def _n_classes_for_label_mode(label_mode: str) -> int:
    return 3 if label_mode == "trinary" else 2


def _subset_for_label_mode(label_mode: str) -> str:
    return "pneumonia_only" if label_mode == "subtype" else "all"


def _class_names_for_label_mode(label_mode: str) -> list[str]:
    if label_mode == "normal_virus":
        return ["NORMAL", "VIRUS"]
    if label_mode == "normal_bacteria":
        return ["NORMAL", "BACTERIA"]
    if label_mode == "subtype":
        return ["VIRUS", "BACTERIA"]
    if label_mode == "trinary":
        return ["NORMAL", "VIRUS", "BACTERIA"]
    return ["NORMAL", "PNEUMONIA"]


def _default_augmentations(augment: bool) -> list:
    if not augment:
        return []
    return [
        ("rotation", {"max_angle": 10, "p": 0.5}),
        ("zoom", {"scale_min": 0.9, "scale_max": 1.1, "p": 0.5}),
        ("brightness", {"factor_range": [0.8, 1.2], "p": 0.4}),
        ("contrast", {"factor_range": [0.8, 1.2], "p": 0.4})
    ]


def _resolve_dataset_root(split: str, dataset_root: str | Path | None = None) -> Path:
    """Trouve data/chest_xray ou data/chest_Xray (les deux orthographes acceptees)."""
    if dataset_root is not None:
        candidate = Path(dataset_root)
        if not candidate.is_absolute():
            candidate = _REPO_ROOT / candidate
        split_candidate = candidate / split
        if split_candidate.exists():
            return split_candidate
        raise FileNotFoundError(
            f"Dataset introuvable pour le split '{split}' dans {candidate}"
        )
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
    label_mode: str = "binary",
    augment: bool = False,
    balance: str | None = None,
    limit: int | None = None,
    seed: int = 42,
    verbose: bool = True,
    progress_callback: ProgressCallback | None = None,
    dataset_root: str | Path | None = None,
):
    """Charge un split pneumonie pret a etre passe au CNN.

    Returns:
        (X, y_onehot, y_raw) :
            X         = list de tenseurs (1, H, W)
            y_onehot  = list de vecteurs one-hot de longueur n_classes
            y_raw     = list d'entiers (utile pour evaluate_accuracy)
    """
    root = _resolve_dataset_root(split, dataset_root)

    # Augmentations par defaut pour le mode --augment
    augmentations = _default_augmentations(augment)

    ds = PneumoniaDataset(
        root=root,
        image_size=image_size,
        output_format="tensor3d",
        n_classes=_n_classes_for_label_mode(label_mode),
        label_mode=label_mode,
        subset=_subset_for_label_mode(label_mode),
        augmentations=augmentations,
        balance_strategy=balance,
        seed=seed,
        verbose=verbose,
        progress_callback=(
            (lambda done, total, _path, _label: progress_callback(split, done, total))
            if progress_callback is not None else None
        ),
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

    y_onehot = [_one_hot(lab, _n_classes_for_label_mode(label_mode)) for lab in y_raw]
    return X, y_onehot, y_raw


def _load_indices(
    ds: PneumoniaDataset,
    indices: list[int],
    phase: str,
    progress_callback: ProgressCallback | None = None,
) -> tuple[list, list[int]]:
    X: list = []
    y: list[int] = []
    total = len(indices)
    for done, idx in enumerate(indices, start=1):
        xi, yi = ds[idx]
        X.append(xi)
        y.append(yi)
        if progress_callback is not None:
            progress_callback(phase, done, total)
    return X, y


def _limit_indices_stratified(
    indices: list[int],
    labels: list[int],
    limit: int | None,
    seed: int,
) -> list[int]:
    if limit is None or limit >= len(indices):
        return list(indices)

    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {}
    for idx in indices:
        by_class.setdefault(labels[idx], []).append(idx)

    per_class = max(1, limit // len(by_class))
    keep: list[int] = []
    for class_indices in by_class.values():
        shuffled = list(class_indices)
        rng.shuffle(shuffled)
        keep.extend(shuffled[:per_class])
    rng.shuffle(keep)
    return keep


def load_pneumonia_train_val(
    image_size: int = 64,
    label_mode: str = "binary",
    augment: bool = False,
    balance: str | None = None,
    train_limit: int | None = None,
    val_ratio: float = 0.15,
    seed: int = 42,
    verbose: bool = True,
    progress_callback: ProgressCallback | None = None,
    dataset_root: str | Path | None = None,
):
    """Charge `train/` en sous-ensembles train et validation stratifies.

    Le split est fait avant augmentation et balancing pour eviter toute fuite
    de donnees vers la validation. L'augmentation et le balancing ne
    s'appliquent qu'au sous-ensemble d'entrainement.
    """
    root = _resolve_dataset_root("train", dataset_root)

    index_ds = PneumoniaDataset(
        root=root,
        image_size=image_size,
        output_format="tensor3d",
        n_classes=_n_classes_for_label_mode(label_mode),
        label_mode=label_mode,
        subset=_subset_for_label_mode(label_mode),
        augmentations=[],
        balance_strategy=None,
        seed=seed,
        verbose=False,
    )
    labels = [label for _, label in index_ds._file_index]
    train_idx, val_idx = stratified_train_val_split(labels, val_ratio=val_ratio, seed=seed)
    train_idx = _limit_indices_stratified(train_idx, labels, train_limit, seed)

    train_ds = PneumoniaDataset(
        root=root,
        image_size=image_size,
        output_format="tensor3d",
        n_classes=_n_classes_for_label_mode(label_mode),
        label_mode=label_mode,
        subset=_subset_for_label_mode(label_mode),
        augmentations=_default_augmentations(augment),
        balance_strategy=None,
        seed=seed,
        verbose=False,
    )
    val_ds = PneumoniaDataset(
        root=root,
        image_size=image_size,
        output_format="tensor3d",
        n_classes=_n_classes_for_label_mode(label_mode),
        label_mode=label_mode,
        subset=_subset_for_label_mode(label_mode),
        augmentations=[],
        balance_strategy=None,
        seed=seed,
        verbose=False,
    )

    tr_X, tr_raw = _load_indices(train_ds, train_idx, "train", progress_callback)
    va_X, va_raw = _load_indices(val_ds, val_idx, "validation", progress_callback)

    if balance == "oversample":
        tr_X, tr_raw = oversample_minority(tr_X, tr_raw, seed=seed, verbose=verbose)
    elif balance == "undersample":
        tr_X, tr_raw = undersample_majority(tr_X, tr_raw, seed=seed, verbose=verbose)
    elif balance == "class_weight":
        weights = compute_class_weights(tr_raw)
        if verbose:
            print(f"[loader] class_weights = {weights}")
    elif balance is not None:
        raise ValueError(f"balance_strategy invalide : {balance}")

    if verbose:
        print(
            f"[split] train={len(tr_X)} validation={len(va_X)} "
            f"val_ratio={val_ratio}"
        )

    n_classes = _n_classes_for_label_mode(label_mode)
    tr_y = [_one_hot(lab, n_classes) for lab in tr_raw]
    va_y = [_one_hot(lab, n_classes) for lab in va_raw]
    return tr_X, tr_y, tr_raw, va_X, va_y, va_raw


def _classification_report_for_network(network, X: list, y: list[int], label_mode: str) -> dict:
    y_pred: list[int] = []
    n_classes = _n_classes_for_label_mode(label_mode)
    y_proba: list[float] | None = [] if n_classes == 2 else None
    for sample in X:
        out = network.predict(sample)
        pred = train_mnist.argmax(out)
        y_pred.append(pred)
        if y_proba is not None:
            y_proba.append(float(out[1]))
            
    class_names = _class_names_for_label_mode(label_mode)
    
    return classification_report(
        y,
        y_pred,
        y_proba=y_proba,
        n_classes=n_classes,
        class_names=class_names,
    )


# --- Training principal ------------------------------------------------

def train_pneumonia(
    epochs: int = 30,
    learning_rate: float = 0.001,
    batch_size: int = 16,
    image_size: int = 64,
    label_mode: str = "binary",
    backend_name: str = "python",
    augment: bool = False,
    balance: str | None = None,
    train_limit: int | None = None,
    test_limit: int | None = None,
    val_ratio: float = 0.15,
    output_path: str | None = None,
    seed: int = 42,
    early_stop_patience: int = 5,
    architecture: str = DEFAULT_CNN_ARCHITECTURE,
    on_step=None,
    on_epoch_end=None,
):
    """Boucle d'entrainement complete.

    Returns:
        (network, test_accuracy)
    """
    random.seed(seed)
    architecture = normalize_cnn_architecture(architecture)
    validate_pneumonia_image_size(image_size, architecture)
    backend = train_mnist.load_backend(backend=backend_name)

    print(
        f"[setup] backend={backend['name']} architecture={architecture} image_size={image_size} "
        f"epochs={epochs} batch={batch_size} lr={learning_rate} "
        f"augment={augment} balance={balance}"
    )

    print("[load] train ...")
    tr_X, tr_y, tr_raw, va_X, _, va_raw = load_pneumonia_train_val(
        image_size=image_size, label_mode=label_mode,
        augment=augment, balance=balance,
        train_limit=train_limit, val_ratio=val_ratio, seed=seed,
    )
    print(f"[load] train: {len(tr_X)} images")
    print(f"[load] validation: {len(va_X)} images")
    sample_weights = None
    if balance == "class_weight":
        class_weights = compute_class_weights(tr_raw)
        sample_weights = [class_weights[label] for label in tr_raw]
        print(f"[train] sample class weights enabled: {class_weights}")

    print("[load] test ...")
    te_X, _, te_raw = load_pneumonia_split(
        "test",
        image_size=image_size, label_mode=label_mode,
        augment=False, balance=None,  # jamais d'aug ni de balancing sur le test
        limit=test_limit, seed=seed,
    )
    print(f"[load] test : {len(te_X)} images")

    print("[build] reseau ...")
    n_classes = _n_classes_for_label_mode(label_mode)
    network = build_pneumonia_network(
        backend,
        image_size=image_size,
        n_classes=n_classes,
        architecture=architecture,
    )

    # --- Early stopping local -----------------------------------------
    state = {
        "best_loss": float("inf"),
        "patience_counter": 0,
        "epoch_losses": [],
        "epoch_accuracies": [],
    }

    def _on_epoch_end(epoch: int, mean_loss: float, lr: float):
        acc = train_mnist.evaluate_accuracy(network, va_X, va_raw)
        state["epoch_losses"].append(float(mean_loss))
        state["epoch_accuracies"].append(float(acc))
        print(f"[epoch {epoch + 1}/{epochs}] mean_loss={mean_loss:.4f} val_acc={acc * 100:.2f}%")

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
        sample_weights=sample_weights,
    )
    elapsed = time.monotonic() - t0
    print(f"[train] termine en {elapsed:.1f}s")

    # Final eval
    report = _classification_report_for_network(network, te_X, te_raw, label_mode)
    acc = report["accuracy"]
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
            "val_ratio": val_ratio,
            "image_size": image_size,
            "label_mode": label_mode,
            "cnn_architecture": architecture,
        }
        save_training_state(network, output_path, training_meta=meta)
        print(f"[save] checkpoint ecrit dans {output_path}.json")

    log_run({
        "algo": f"cnn_{backend['name']}",
        "dataset": "pneumonia",
        "seed": seed,
        "epochs": epochs,
        "lr": learning_rate,
        "batch_size": batch_size,
        "image_size": image_size,
        "train_limit": train_limit,
        "test_limit": test_limit,
        "val_ratio": val_ratio,
        "backend": backend["name"],
        "label_mode": label_mode,
        "activation": "relu",
        "hidden": "",
        "augment": augment,
        "balance": balance or "none",
        "accuracy": report["accuracy"],
        "recall_pneumonia": report["per_class"].get(1, {}).get("recall", ""),
        "f1_macro": report["macro_avg"]["f1"],
        "auc": report["roc_auc"],
        "duration_sec": round(elapsed, 3),
        "checkpoint_path": f"{output_path}.json" if output_path else "",
        "notes": "",
    })

    return network, acc


# --- CLI ---------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Entrainement CNN sur chest_xray.")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", "--learning-rate", dest="learning_rate", type=float, default=0.001)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--n-classes", type=int, default=2, choices=[2, 3])
    p.add_argument("--backend", choices=["python", "numpy", "numba"], default="python")
    p.add_argument("--architecture", choices=list(CNN_ARCHITECTURES), default=DEFAULT_CNN_ARCHITECTURE)
    p.add_argument("--augment", action="store_true",
                   help="active le pipeline d'augmentation par defaut.")
    p.add_argument("--balance", choices=["oversample", "undersample", "class_weight"], default=None)
    p.add_argument("--train-limit", type=int, default=None,
                   help="limite le nombre d'images train (smoke / convergence test).")
    p.add_argument("--test-limit", type=int, default=None)
    p.add_argument("--val-ratio", type=float, default=0.15,
                   help="ratio de validation stratifie preleve dans train/.")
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
        label_mode="trinary" if args.n_classes == 3 else "binary",
        backend_name=args.backend,
        augment=args.augment,
        balance=args.balance,
        train_limit=args.train_limit,
        test_limit=args.test_limit,
        val_ratio=args.val_ratio,
        output_path=args.output,
        seed=args.seed,
        early_stop_patience=args.early_stop_patience,
        architecture=args.architecture,
    )


if __name__ == "__main__":
    main()
