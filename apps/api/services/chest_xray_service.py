"""Chest X-Ray dataset service.

Handles image listing, preprocessing, prediction, and augmentation for the
chest_Xray dataset stored under ``data/chest_Xray/{split}/{class}/``.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model_io import load_model  # noqa: E402
import train_chest_xray  # noqa: E402

from .image_utils import (  # noqa: E402
    augment_image,
    image_to_base64,
    load_and_thumbnail,
    preprocess_to_tensor,
    resize_letterbox,
)


DATA_DIR = REPO_ROOT / "data" / "chest_Xray"
PREPROCESSED_DIR = DATA_DIR / "pre_processed"

SPLITS = ["train", "val", "test"]
CLASSES = ["NORMAL", "PNEUMONIA"]

# Pneumonia subtypes inferred from filename convention:
#   *_bacteria_*.jpeg  → PNEUMONIA (Bacterial)
#   *_virus_*.jpeg     → PNEUMONIA (Viral)
#   anything else      → PNEUMONIA
PNEUMONIA_SUBTYPES = {
    "bacteria": "PNEUMONIA (Bacterial)",
    "virus": "PNEUMONIA (Viral)",
}


def _pneumonia_subtype(filename: str) -> str:
    """Return the fine-grained label for a PNEUMONIA image based on its filename."""
    stem = filename.lower()
    if "_bacteria_" in stem:
        return PNEUMONIA_SUBTYPES["bacteria"]
    if "_virus_" in stem:
        return PNEUMONIA_SUBTYPES["virus"]
    return "PNEUMONIA"


# Default preprocessing resolution (square, letterboxed)
DEFAULT_TARGET_W = 128
DEFAULT_TARGET_H = 128


# ---------------------------------------------------------------------------
# Dataset discovery
# ---------------------------------------------------------------------------

def count_split_images(split: str) -> list[dict[str, Any]]:
    """Return original/augmented/total counts for every class in the given split.

    Reads from ``pre_processed/`` when it exists; falls back to raw DATA_DIR.
    For the PNEUMONIA folder the counts are also broken down by subtype
    (Bacterial / Viral) as inferred from the filename convention.
    """
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}. Must be one of {SPLITS}.")

    effective_dir = PREPROCESSED_DIR if PREPROCESSED_DIR.exists() else DATA_DIR
    rows: list[dict[str, Any]] = []
    for cls in CLASSES:
        class_dir = effective_dir / split / cls
        originals = 0
        augmented = 0
        # For PNEUMONIA track sub-counts {subtype_label: {"originals": n, "augmented": n}}
        sub: dict[str, dict[str, int]] = {}

        if class_dir.exists():
            for p in class_dir.iterdir():
                if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue
                is_aug = "_aug_" in p.stem
                if is_aug:
                    augmented += 1
                else:
                    originals += 1
                if cls == "PNEUMONIA":
                    label = _pneumonia_subtype(p.name)
                    if label not in sub:
                        sub[label] = {"originals": 0, "augmented": 0}
                    if is_aug:
                        sub[label]["augmented"] += 1
                    else:
                        sub[label]["originals"] += 1

        row: dict[str, Any] = {
            "class_name": cls,
            "originals": originals,
            "augmented": augmented,
            "total": originals + augmented,
        }
        if sub:
            row["subtypes"] = [
                {
                    "class_name": label,
                    "originals": counts["originals"],
                    "augmented": counts["augmented"],
                    "total": counts["originals"] + counts["augmented"],
                }
                for label, counts in sorted(sub.items())
            ]
        rows.append(row)
    return rows


def list_split_images(
    split: str,
    class_name: str | None,
    limit: int | None = 100,
    pneumonia_subtype: str | None = None,
) -> list[dict[str, Any]]:
    """Return metadata for images in the given split (and optionally class/subtype).

    When *pneumonia_subtype* is given (e.g. ``"PNEUMONIA (Bacterial)"``), only
    PNEUMONIA images whose filename matches that sub-type are returned.
    The *class_name* filter is automatically set to ``"PNEUMONIA"`` in that case.
    """
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}. Must be one of {SPLITS}.")

    # A subtype filter implies we only look inside PNEUMONIA
    if pneumonia_subtype and not class_name:
        class_name = "PNEUMONIA"

    results: list[dict[str, Any]] = []

    effective_dir = PREPROCESSED_DIR if PREPROCESSED_DIR.exists() else DATA_DIR
    classes_to_scan = [class_name] if class_name else CLASSES
    for cls in classes_to_scan:
        if cls not in CLASSES:
            raise ValueError(f"Unknown class {cls!r}. Must be one of {CLASSES}.")
        class_dir = effective_dir / split / cls
        if not class_dir.exists():
            continue
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            subtype = _pneumonia_subtype(path.name) if cls == "PNEUMONIA" else None
            # Apply subtype filter before appending
            if pneumonia_subtype and subtype != pneumonia_subtype:
                continue
            entry: dict[str, Any] = {
                "path": str(path.relative_to(REPO_ROOT)),
                "filename": path.name,
                "split": split,
                "class_name": cls,
            }
            if subtype:
                entry["pneumonia_subtype"] = subtype
            results.append(entry)
            if limit is not None and len(results) >= limit:
                return results

    return results


def get_image_thumbnail(relative_path: str, max_size: int = 256) -> str:
    """Load an image by its repo-relative path and return a thumbnail data URL."""
    abs_path = REPO_ROOT / relative_path
    if not abs_path.exists():
        raise FileNotFoundError(f"Image not found: {relative_path}")
    return load_and_thumbnail(abs_path, max_size=max_size)


def resolution_stats() -> dict:
    """Scan all original images across every split and return resolution statistics.

    All three splits (train / val / test) are combined so the stats reflect
    the whole dataset.  Per-class breakdowns use the same combined pool.
    Delegates to ``train_chest_xray.compute_resolution_stats`` (median-based).
    """
    all_paths: list[Path] = []
    class_paths: dict[str, list[Path]] = {cls: [] for cls in CLASSES}

    for split in SPLITS:
        for cls in CLASSES:
            cls_dir = DATA_DIR / split / cls
            if not cls_dir.exists():
                continue
            for p in sorted(cls_dir.iterdir()):
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and "_aug_" not in p.stem:
                    all_paths.append(p)
                    class_paths[cls].append(p)

    per_class: list[dict] = [
        {"class_name": cls, **train_chest_xray.compute_resolution_stats(class_paths[cls])}
        for cls in CLASSES
    ]
    combined = train_chest_xray.compute_resolution_stats(all_paths)
    return {**combined, "per_class": per_class}


# ---------------------------------------------------------------------------
# Preprocessing — bake letterbox+grayscale into pre_processed/
# ---------------------------------------------------------------------------

def preprocess_dataset(
    target_w: int,
    target_h: int,
) -> dict[str, Any]:
    """Letterbox-resize and grayscale every original image in all splits.

    Output is written to ``data/chest_Xray/pre_processed/{split}/{class}/``.
    Existing files are overwritten so re-running with a new resolution fully
    replaces the previous output.  Augmented images (``_aug_``) are skipped.

    Returns a summary dict with counts per split.
    """
    summary: dict[str, Any] = {
        "target_w": target_w,
        "target_h": target_h,
        "splits": {},
        "total_written": 0,
        "errors": [],
    }

    for split in SPLITS:
        split_written = 0
        for cls in CLASSES:
            src_dir = DATA_DIR / split / cls
            if not src_dir.exists():
                continue
            dst_dir = PREPROCESSED_DIR / split / cls
            dst_dir.mkdir(parents=True, exist_ok=True)

            for src in sorted(src_dir.iterdir()):
                if src.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue
                if "_aug_" in src.stem:
                    continue
                try:
                    with Image.open(src) as img:
                        gray = img.convert("L")
                        fitted = resize_letterbox(gray, target_w, target_h)
                    dst = dst_dir / src.name
                    fitted.save(dst, format="JPEG", quality=95)
                    split_written += 1
                except Exception as exc:
                    summary["errors"].append(f"{split}/{cls}/{src.name}: {exc}")

        summary["splits"][split] = split_written
        summary["total_written"] += split_written

    summary["message"] = (
        f"Preprocessed {summary['total_written']} images to "
        f"{target_w}×{target_h} px (letterbox, grayscale)."
    )
    return summary


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

# Simple per-process model cache (mirrors mnist_service pattern)
_MODEL_CACHE: dict[str, Any] = {
    "path": None,
    "backend": None,
    "network": None,
}


def _load_or_reuse_model(model_path: str, backend_choice: str = "auto"):
    # Normalise: always resolve to an absolute .json path so callers can pass
    # a bare base path like "checkpoints/chest_xray_cnn_ep15".
    raw = str(model_path).strip()
    if not raw:
        raise ValueError("Model base path is empty.")
    abs_path = Path(raw)
    if not abs_path.is_absolute():
        abs_path = REPO_ROOT / abs_path
    abs_path = abs_path.with_suffix(".json")

    norm = str(abs_path)
    if (
        _MODEL_CACHE["network"] is not None
        and _MODEL_CACHE["path"] == norm
        and (backend_choice == "auto" or _MODEL_CACHE["backend"] == backend_choice)
    ):
        return _MODEL_CACHE["network"], _MODEL_CACHE["backend"]

    if not abs_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    backend_arg = None if backend_choice == "auto" else backend_choice
    try:
        network = load_model(norm, backend=backend_arg)
    except Exception as cuda_exc:
        # CUDA / Numba driver errors (e.g. cuMemAlloc UNKNOWN_CUDA_ERROR) are
        # unrecoverable for the numba backend. Fall back to pure-Python backend
        # and evict the cache so the next call retries cleanly.
        if backend_choice != "python":
            _MODEL_CACHE.update({"path": None, "backend": None, "network": None})
            network = load_model(norm, backend="python")
            detected = "python"
            _MODEL_CACHE.update({"path": norm, "backend": detected, "network": network})
            return network, detected
        raise cuda_exc from cuda_exc
    # detect backend name from class module
    mod = type(network).__module__
    detected = "numba" if "numba" in mod else "python"
    _MODEL_CACHE.update({"path": norm, "backend": detected, "network": network})
    return network, detected


def predict_image(
    relative_path: str,
    model_path: str,
    backend_choice: str = "auto",
    target_w: int = DEFAULT_TARGET_W,
    target_h: int = DEFAULT_TARGET_H,
    *,
    force_reload: bool = False,
) -> dict[str, Any]:
    """Run inference on a chest X-ray image and return class probabilities."""
    if force_reload:
        _MODEL_CACHE["network"] = None

    abs_path = REPO_ROOT / relative_path
    if not abs_path.exists():
        raise FileNotFoundError(f"Image not found: {relative_path}")

    network, backend_used = _load_or_reuse_model(model_path, backend_choice)

    with Image.open(abs_path) as img:
        tensor = preprocess_to_tensor(img, target_w, target_h, grayscale=True)
        # Build a thumbnail for the response (the letterboxed version)
        img_for_thumb = img.convert("L")
        thumb_img = resize_letterbox(img_for_thumb, target_w, target_h)

    preprocessed_data_url = image_to_base64(thumb_img, fmt="JPEG", quality=80)

    raw = network.predict(tensor)
    if not isinstance(raw, (list, np.ndarray)):
        raw = [float(raw)]
    probabilities = [float(v) for v in raw]

    predicted_idx = int(np.argmax(probabilities))
    predicted_class = CLASSES[predicted_idx] if predicted_idx < len(CLASSES) else str(predicted_idx)

    top_k = sorted(
        [{"class_name": CLASSES[i] if i < len(CLASSES) else str(i), "index": i, "score": p}
         for i, p in enumerate(probabilities)],
        key=lambda x: x["score"],
        reverse=True,
    )

    return {
        "backend": backend_used,
        "predicted_class": predicted_class,
        "predicted_index": predicted_idx,
        "top_k": top_k,
        "probabilities": probabilities,
        "preprocessed_image_data": preprocessed_data_url,
    }


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------

def augment_dataset_split(
    split: str,
    class_name: str,
    mutations_per_image: int,
    flip_horizontal: bool,
    flip_vertical: bool,
    flip_diagonal: bool,
) -> dict[str, Any]:
    """Generate augmented images for every source image in the given split/class.

    New images are written alongside the originals with a ``_aug_<n>`` suffix.
    Returns a summary dict.
    """
    import random as _random

    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}.")
    if class_name not in CLASSES:
        raise ValueError(f"Unknown class {class_name!r}.")

    flip_modes = []
    if flip_horizontal:
        flip_modes.append("horizontal")
    if flip_vertical:
        flip_modes.append("vertical")
    if flip_diagonal:
        flip_modes.append("diagonal")

    if not flip_modes:
        return {"created": 0, "skipped": 0, "errors": [], "message": "No flip modes selected."}

    if not PREPROCESSED_DIR.exists():
        raise FileNotFoundError(
            "pre_processed/ directory not found. Run 'Preprocess Dataset' first."
        )
    class_dir = PREPROCESSED_DIR / split / class_name
    if not class_dir.exists():
        raise FileNotFoundError(f"Directory not found: {class_dir}")

    source_files = sorted(
        p for p in class_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        and "_aug_" not in p.stem
    )

    rng = _random.Random()
    created = 0
    skipped = 0
    errors: list[str] = []

    for src in source_files:
        try:
            with Image.open(src) as img:
                img = img.convert("RGB")
                variants = augment_image(img, mutations_per_image, flip_modes, rng=rng)

            for idx, variant in enumerate(variants, start=1):
                out_name = f"{src.stem}_aug_{idx}{src.suffix}"
                out_path = class_dir / out_name
                if out_path.exists():
                    skipped += 1
                    continue
                variant.save(out_path, quality=95)
                created += 1

        except Exception as exc:
            errors.append(f"{src.name}: {exc}")

    total_source = len(source_files)
    return {
        "split": split,
        "class_name": class_name,
        "source_images": total_source,
        "created": created,
        "skipped": skipped,
        "errors": errors[:50],  # cap error list
        "message": (
            f"Created {created} augmented images from {total_source} source images."
        ),
    }
