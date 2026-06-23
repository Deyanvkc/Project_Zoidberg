"""Chest X-Ray dataset loader and network builder.

Mirrors the interface of ``train_mnist`` so ``TrainingManager`` can call
either module interchangeably depending on the selected dataset.

Dataset layout expected:
    data/chest_Xray/
        train/NORMAL/*.jpeg
        train/PNEUMONIA/*.jpeg
        val/NORMAL/*.jpeg
        val/PNEUMONIA/*.jpeg
        test/NORMAL/*.jpeg
        test/PNEUMONIA/*.jpeg

Label encoding:
    NORMAL              → index 0 → one-hot [1, 0]
    PNEUMONIA           → index 1 → one-hot [0, 1]
      (within PNEUMONIA, filenames encode sub-type:
       *_bacteria_* → PNEUMONIA (Bacterial)
       *_virus_*   → PNEUMONIA (Viral))

Preprocessing:
    Each JPEG is converted to grayscale, then letterbox-resized to
    TARGET_W × TARGET_H with black padding so every tensor has the
    identical shape regardless of the original resolution.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Default resolution — must match what the network FC layer expects.
# Change these before building a new network; both must be consistent.
TARGET_W: int = 64
TARGET_H: int = 64
NUM_CLASSES: int = 2

CLASSES = ["NORMAL", "PNEUMONIA"]

# Fine-grained labels derived from filename (*_bacteria_* / *_virus_*)
PNEUMONIA_SUBTYPES = {
    "bacteria": "PNEUMONIA (Bacterial)",
    "virus": "PNEUMONIA (Viral)",
}


def _pneumonia_subtype(filename: str) -> str:
    stem = filename.lower()
    if "_bacteria_" in stem:
        return PNEUMONIA_SUBTYPES["bacteria"]
    if "_virus_" in stem:
        return PNEUMONIA_SUBTYPES["virus"]
    return "PNEUMONIA"


DATA_DIR = REPO_ROOT / "data" / "chest_Xray"


# ---------------------------------------------------------------------------
# Resolution analysis
# ---------------------------------------------------------------------------

def compute_resolution_stats(
    paths: list[Path],
) -> dict:
    """Read image headers (no pixel decoding) and return resolution statistics.

    ``_aug_`` copies are excluded so augmented images don't skew the stats.
    Statistics cover all three splits (train / val / test) combined, giving a
    whole-dataset view rather than a per-split one.

    Returns a dict with keys:
        count          — number of images analysed
        median_w       — median pixel width
        median_h       — median pixel height
        median_pixels  — median H × W pixel count
        min_w, max_w   — min / max width
        min_h, max_h   — min / max height
    """
    widths: list[int] = []
    heights: list[int] = []
    for p in paths:
        if "_aug_" in p.stem:
            continue
        try:
            with Image.open(p) as img:
                w, h = img.size
            widths.append(w)
            heights.append(h)
        except Exception:
            pass  # skip unreadable files silently

    if not widths:
        return {
            "count": 0,
            "median_w": 0, "median_h": 0, "median_pixels": 0,
            "min_w": 0, "max_w": 0,
            "min_h": 0, "max_h": 0,
        }

    arr_w = np.array(widths, dtype=np.float64)
    arr_h = np.array(heights, dtype=np.float64)
    return {
        "count": len(widths),
        "median_w": int(round(float(np.median(arr_w)))),
        "median_h": int(round(float(np.median(arr_h)))),
        "median_pixels": int(round(float(np.median(arr_w * arr_h)))),
        "min_w": int(arr_w.min()),  "max_w": int(arr_w.max()),
        "min_h": int(arr_h.min()),  "max_h": int(arr_h.max()),
    }


# ---------------------------------------------------------------------------
# Low-level image → tensor helpers
# ---------------------------------------------------------------------------

def _resize_letterbox(img: Image.Image, w: int, h: int) -> Image.Image:
    """Resize preserving aspect ratio; fill remaining space with black."""
    src_w, src_h = img.size
    scale = min(w / src_w, h / src_h)
    new_w = max(1, int(src_w * scale))
    new_h = max(1, int(src_h * scale))
    resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("L", (w, h), color=0)
    canvas.paste(resized, ((w - new_w) // 2, (h - new_h) // 2))
    return canvas


def image_to_tensor(path: Path, target_w: int = TARGET_W, target_h: int = TARGET_H) -> list:
    """Load a JPEG/PNG, letterbox-resize to target, return [1][H][W] tensor."""
    with Image.open(path) as img:
        gray = img.convert("L")
        fitted = _resize_letterbox(gray, target_w, target_h)
        arr = np.asarray(fitted, dtype=np.float32) / 255.0
    return [arr.tolist()]


def one_hot(label_idx: int, num_classes: int = NUM_CLASSES) -> list[float]:
    v = [0.0] * num_classes
    v[label_idx] = 1.0
    return v


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

PREPROCESSED_DIR = DATA_DIR / "pre_processed"


def scan_split(
    split: str,
    data_dir: Path = DATA_DIR,
) -> tuple[list[Path], list[int]]:
    """Return (paths, label_indices) for every image in the split.

    When ``data/chest_Xray/pre_processed/{split}`` exists it is used
    exclusively (those images are already letterboxed and grayscale).
    Otherwise the raw *data_dir* is used as a fallback.
    """
    pre_dir = PREPROCESSED_DIR / split
    effective_dir = pre_dir if pre_dir.exists() else data_dir

    paths: list[Path] = []
    labels: list[int] = []
    for cls_idx, cls_name in enumerate(CLASSES):
        cls_dir = effective_dir / split / cls_name if effective_dir == data_dir else effective_dir / cls_name
        if not cls_dir.exists():
            continue
        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                paths.append(p)
                labels.append(cls_idx)
    return paths, labels


def build_subset(
    paths: list[Path],
    labels: list[int],
    limit: int | None,
    target_w: int = TARGET_W,
    target_h: int = TARGET_H,
    *,
    shuffle: bool = True,
) -> tuple[list, list[list[float]], list[int], list[Path]]:
    """Load images from *paths*, apply preprocessing, and return tensors.

    Returns:
        dataset    — list of [1][H][W] float tensors
        targets    — list of one-hot label vectors
        raw_labels — list of integer label indices (for accuracy evaluation)
        sub_paths  — the subset of *paths* actually loaded (same order)
    """
    indices = list(range(len(labels)))
    if shuffle:
        random.shuffle(indices)
    if limit is not None:
        indices = indices[:limit]

    dataset: list = []
    targets: list[list[float]] = []
    raw_labels: list[int] = []
    sub_paths: list[Path] = []

    for idx in indices:
        tensor = image_to_tensor(paths[idx], target_w, target_h)
        dataset.append(tensor)
        targets.append(one_hot(labels[idx]))
        raw_labels.append(labels[idx])
        sub_paths.append(paths[idx])

    return dataset, targets, raw_labels, sub_paths


# ---------------------------------------------------------------------------
# Network architecture
# ---------------------------------------------------------------------------

def compute_fc_input_size(
    input_shape: tuple[int, int, int],
    conv_pool_specs: list[dict],
) -> int:
    """Trace spatial dims through conv/pool stack → flattened FC input size."""
    d, h, w = input_shape
    for spec in conv_pool_specs:
        if spec["type"] == "conv":
            f = spec["filter_size"]
            d = spec["nb_filters"]
            h = h - f + 1
            w = w - f + 1
        elif spec["type"] == "pool":
            s = spec["stride"]
            h = h // s
            w = w // s
        if h <= 0 or w <= 0:
            raise ValueError(
                f"Spatial dims collapsed to ({h},{w}) after {spec}. "
                "Reduce filter size or pooling stride."
            )
    return d * h * w


def build_network(backend: dict[str, Any], target_w: int = TARGET_W, target_h: int = TARGET_H):
    """Build a small CNN suitable for binary chest X-ray classification.

    Architecture (for 64×64 input):
        Conv(32, 3×3) → ReLU → MaxPool(2)
        Conv(64, 3×3) → ReLU → MaxPool(2)
        Conv(128, 3×3) → ReLU → MaxPool(2)
        Flatten → FC(fc_input_size→256) → ReLU → Dropout(0.5) → FC(256→2) → Softmax
    """
    ConvolutionalLayer = backend["ConvolutionalLayer"]
    PoolingLayer = backend["PoolingLayer"]
    FlattenLayer = backend["FlattenLayer"]
    FullyConnectedLayer = backend["FullyConnectedLayer"]
    ReLULayer = backend["ReLULayer"]
    NeuralNetwork = backend["NeuralNetwork"]
    ProblemType = backend["ProblemType"]
    DropoutLayer = backend["DropoutLayer"]

    conv_pool_specs = [
        {"type": "conv", "nb_filters": 32, "filter_size": 3},
        {"type": "pool", "stride": 2},
        {"type": "conv", "nb_filters": 64, "filter_size": 3},
        {"type": "pool", "stride": 2},
        {"type": "conv", "nb_filters": 128, "filter_size": 3},
        {"type": "pool", "stride": 2},
    ]

    fc_input_size = compute_fc_input_size((1, target_h, target_w), conv_pool_specs)

    layers = [
        ConvolutionalLayer(nb_filters=32, filter_size=3, input_depth=1),
        ReLULayer(),
        PoolingLayer(pool_size=2, stride=2, pooling_mode="max", padding=False),

        ConvolutionalLayer(nb_filters=64, filter_size=3, input_depth=32),
        ReLULayer(),
        PoolingLayer(pool_size=2, stride=2, pooling_mode="max", padding=False),

        ConvolutionalLayer(nb_filters=128, filter_size=3, input_depth=64),
        ReLULayer(),
        PoolingLayer(pool_size=2, stride=2, pooling_mode="max", padding=False),

        FlattenLayer(),
        FullyConnectedLayer(input_size=fc_input_size, output_size=256),
        ReLULayer(),
        DropoutLayer(dropout_rate=0.1),
        FullyConnectedLayer(input_size=256, output_size=NUM_CLASSES),
    ]

    return NeuralNetwork(layers=layers, problem_type=ProblemType.MULTI_CLASS)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_accuracy(
    network,
    dataset: list,
    raw_labels: list[int],
) -> float:
    if not raw_labels:
        return 0.0
    correct = 0
    for sample, true_label in zip(dataset, raw_labels):
        pred = network.predict(sample)
        predicted = int(np.argmax(pred))
        if predicted == true_label:
            correct += 1
    return correct / len(raw_labels)


def evaluate_per_class(
    network,
    dataset: list,
    raw_labels: list[int],
    paths: list[Path] | None = None,
) -> list[dict]:
    """Evaluate per-class accuracy.

    When *paths* is provided and a sample belongs to the PNEUMONIA class (index
    1), the result is further split by subtype (Bacterial / Viral) using the
    filename convention ``*_bacteria_*`` / ``*_virus_*``.
    """
    # Top-level CLASSES buckets
    class_correct = [0] * NUM_CLASSES
    class_total   = [0] * NUM_CLASSES

    # Pneumonia sub-buckets keyed by fine-grained label
    sub_correct: dict[str, int] = {}
    sub_total:   dict[str, int] = {}

    pneumonia_idx = CLASSES.index("PNEUMONIA")

    for i, (sample, true_label) in enumerate(zip(dataset, raw_labels)):
        pred = network.predict(sample)
        predicted = int(np.argmax(pred))
        class_total[true_label] += 1
        if predicted == true_label:
            class_correct[true_label] += 1

        # Sub-type tracking for pneumonia samples
        if true_label == pneumonia_idx and paths is not None:
            subtype = _pneumonia_subtype(paths[i].name)
            sub_total[subtype]   = sub_total.get(subtype, 0) + 1
            if predicted == true_label:
                sub_correct[subtype] = sub_correct.get(subtype, 0) + 1

    results = []
    for i, cls_name in enumerate(CLASSES):
        if not class_total[i]:
            continue
        entry: dict = {
            "class_name": cls_name,
            "index": i,
            "correct": class_correct[i],
            "total": class_total[i],
            "accuracy": class_correct[i] / class_total[i],
        }
        # Attach sub-rows for PNEUMONIA
        if i == pneumonia_idx and sub_total:
            entry["subtypes"] = [
                {
                    "class_name": label,
                    "correct": sub_correct.get(label, 0),
                    "total": sub_total[label],
                    "accuracy": sub_correct.get(label, 0) / sub_total[label],
                }
                for label in sorted(sub_total)
            ]
        results.append(entry)
    return results


# ---------------------------------------------------------------------------
# Convenience: load_backend re-export so callers only import this module
# ---------------------------------------------------------------------------

from train_mnist import load_backend  # noqa: E402 (re-export)
