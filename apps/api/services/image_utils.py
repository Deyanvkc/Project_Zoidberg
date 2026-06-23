"""Shared image preprocessing utilities.

Resize-with-letterbox-padding and augmentation helpers used by the
chest_xray service (and any future dataset services).
"""
from __future__ import annotations

import io
import random
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image


FlipMode = Literal["horizontal", "vertical", "diagonal"]


# ---------------------------------------------------------------------------
# Resize with letterbox padding (black bars) → uniform output size
# ---------------------------------------------------------------------------

def resize_letterbox(
    img: Image.Image,
    target_w: int,
    target_h: int,
    *,
    resample: int = Image.Resampling.BILINEAR,
) -> Image.Image:
    """Resize *img* to fit inside *target_w* × *target_h* while preserving
    aspect ratio.  Empty space is filled with black pixels."""
    src_w, src_h = img.size
    scale = min(target_w / src_w, target_h / src_h)
    new_w = max(1, int(src_w * scale))
    new_h = max(1, int(src_h * scale))

    mode = img.mode  # keep original mode (L, RGB, etc.)
    resized = img.resize((new_w, new_h), resample)

    canvas = Image.new(mode, (target_w, target_h), color=0)
    offset_x = (target_w - new_w) // 2
    offset_y = (target_h - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return canvas


def preprocess_to_tensor(
    img: Image.Image,
    target_w: int,
    target_h: int,
    *,
    grayscale: bool = True,
) -> list:
    """Return a CNN-ready nested list tensor with shape [C, H, W].

    The pixel values are normalised to [0, 1].
    """
    if grayscale:
        img = img.convert("L")
        channels = 1
    else:
        img = img.convert("RGB")
        channels = 3

    fitted = resize_letterbox(img, target_w, target_h)
    arr = np.asarray(fitted, dtype=np.float32) / 255.0

    if channels == 1:
        # arr shape: (H, W)  → [[[row…], …]]
        return [arr.tolist()]
    else:
        # arr shape: (H, W, 3) → 3 channels
        return [arr[:, :, c].tolist() for c in range(channels)]


# ---------------------------------------------------------------------------
# Encode image as base64 PNG for API transport
# ---------------------------------------------------------------------------

def image_to_base64(img: Image.Image, *, fmt: str = "JPEG", quality: int = 85) -> str:
    """Encode a PIL image as a base64-encoded data URL."""
    import base64
    buf = io.BytesIO()
    save_kwargs: dict = {}
    if fmt == "JPEG":
        save_kwargs["quality"] = quality
    img.save(buf, format=fmt, **save_kwargs)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    return f"data:{mime};base64,{encoded}"


def load_and_thumbnail(path: Path, max_size: int = 256) -> str:
    """Load an image file, create a small thumbnail, and return a data URL."""
    with Image.open(path) as img:
        img = img.convert("RGB")
        w, h = img.size
        scale = min(max_size / w, max_size / h, 1.0)
        if scale < 1.0:
            img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        return image_to_base64(img, fmt="JPEG", quality=80)


# ---------------------------------------------------------------------------
# Augmentation: flip operations
# ---------------------------------------------------------------------------

def apply_flip(img: Image.Image, mode: FlipMode) -> Image.Image:
    """Return a new image with the requested flip applied."""
    if mode == "horizontal":
        return img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if mode == "vertical":
        return img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if mode == "diagonal":
        # Transpose = flip along the main diagonal (equivalent to 90° CW + horizontal flip)
        return img.transpose(Image.Transpose.TRANSPOSE)
    raise ValueError(f"Unknown flip mode: {mode!r}")


def augment_image(
    img: Image.Image,
    count: int,
    flip_modes: list[FlipMode],
    *,
    rng: random.Random | None = None,
) -> list[Image.Image]:
    """Generate up to *count* augmented variants of *img*.

    Variants are produced by randomly sampling (without replacement when
    possible) combinations from *flip_modes*.  If more variants are requested
    than available single-flip combinations, combined flips are used to pad.
    """
    if not flip_modes or count <= 0:
        return []

    rng = rng or random.Random()
    results: list[Image.Image] = []

    # Level 1: single flips
    single = list(flip_modes)
    rng.shuffle(single)

    # Level 2: pairs of flips
    from itertools import combinations
    pairs = [list(c) for c in combinations(flip_modes, 2)]
    rng.shuffle(pairs)

    # Level 3: all flips combined
    all_combo = [list(flip_modes)] if len(flip_modes) >= 3 else []

    pipeline: list[list[FlipMode]] = single + pairs + all_combo  # type: ignore[operator]

    for combo in pipeline:
        if len(results) >= count:
            break
        augmented = img
        for mode in combo:
            augmented = apply_flip(augmented, mode)
        results.append(augmented)

    return results
