"""Catalogue d'augmentations adapté aux radiographies thoraciques.

Le but est d'augmenter la **diversité plausible** du dataset, pas de
créer des images impossibles. Sur des radiographies, certaines transfor-
mations classiques (miroir horizontal / vertical) sont à proscrire car
elles inversent l'asymétrie cardiaque (cœur à gauche).

API :

    from src.dataset.augmentation import AugmentationPipeline

    pipe = AugmentationPipeline([
        ("rotation",   {"max_angle": 10, "p": 0.5}),
        ("brightness", {"factor_range": (0.8, 1.2), "p": 0.5}),
        ("contrast",   {"factor_range": (0.8, 1.2), "p": 0.5}),
        ("blur",       {"max_radius": 0.5, "p": 0.3}),
    ])

    img_aug = pipe(img)  # PIL.Image -> PIL.Image

Catalogue disponible :
    rotation        : ±max_angle degrés (positionnement patient)
    translation     : shift x/y de ±max_shift pixels (centrage variable)
    zoom            : crop + resize, scale dans [scale_min, scale_max]
    brightness      : ImageEnhance.Brightness, factor dans factor_range
    contrast        : ImageEnhance.Contrast, idem
    blur            : flou gaussien, radius dans [0, max_radius]
    noise_gaussian  : bruit gaussien additif (sigma)
    noise_poisson   : bruit photonique (plus fidèle physiquement)

Augmentations interdites (désactivées) :
    horizontal_flip : inverse l'asymétrie cardiaque
    vertical_flip   : aucun sens médical
"""
from __future__ import annotations

import random
from typing import Callable

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageStat


def _fill_value(img: Image.Image) -> int:
    """Use image median as transform fill to avoid artificial black borders."""
    return int(ImageStat.Stat(img).median[0])


# --- Augmentations individuelles ----------------------------------------

def aug_rotation(img: Image.Image, rng: random.Random, *, max_angle: float = 10.0) -> Image.Image:
    """Rotation aléatoire dans [-max_angle, +max_angle]."""
    angle = rng.uniform(-max_angle, max_angle)
    return img.rotate(angle, resample=Image.BILINEAR, fillcolor=_fill_value(img))


def aug_translation(img: Image.Image, rng: random.Random, *, max_shift: int = 5) -> Image.Image:
    """Translation de ±max_shift pixels en x et y."""
    dx = rng.randint(-max_shift, max_shift)
    dy = rng.randint(-max_shift, max_shift)
    return img.transform(img.size, Image.AFFINE, (1, 0, dx, 0, 1, dy), fillcolor=_fill_value(img))


def aug_zoom(
    img: Image.Image,
    rng: random.Random,
    *,
    scale_min: float = 0.9,
    scale_max: float = 1.1,
) -> Image.Image:
    """Zoom in/out par crop + resize. Conserve la taille de l'image."""
    scale = rng.uniform(scale_min, scale_max)
    w, h = img.size
    if scale >= 1.0:
        # Zoom in : on crop puis on resize au format original
        new_w, new_h = int(w / scale), int(h / scale)
        left = (w - new_w) // 2
        top = (h - new_h) // 2
        cropped = img.crop((left, top, left + new_w, top + new_h))
        return cropped.resize((w, h), Image.BILINEAR)
    # Zoom out : on resize plus petit puis on padde
    new_w, new_h = int(w * scale), int(h * scale)
    resized = img.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new(img.mode, (w, h), _fill_value(img))
    canvas.paste(resized, ((w - new_w) // 2, (h - new_h) // 2))
    return canvas


def aug_brightness(
    img: Image.Image,
    rng: random.Random,
    *,
    factor_range: tuple[float, float] = (0.8, 1.2),
) -> Image.Image:
    """Variation de luminosité globale."""
    factor = rng.uniform(*factor_range)
    return ImageEnhance.Brightness(img).enhance(factor)


def aug_contrast(
    img: Image.Image,
    rng: random.Random,
    *,
    factor_range: tuple[float, float] = (0.8, 1.2),
) -> Image.Image:
    """Variation de contraste."""
    factor = rng.uniform(*factor_range)
    return ImageEnhance.Contrast(img).enhance(factor)


def aug_blur(img: Image.Image, rng: random.Random, *, max_radius: float = 0.8) -> Image.Image:
    """Flou gaussien de rayon aléatoire dans [0, max_radius]."""
    radius = rng.uniform(0.0, max_radius)
    if radius < 1e-3:
        return img
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def aug_noise_gaussian(
    img: Image.Image,
    rng: random.Random,
    *,
    sigma: float = 5.0,
) -> Image.Image:
    """Bruit gaussien additif (sigma exprimé en niveaux de gris [0-255])."""
    arr = np.asarray(img, dtype=np.float32)
    # On utilise rng (random.Random) pour rester déterministe, mais via np
    # via un seed dérivé du tirage Python (sinon np.random.normal n'est pas
    # synchronisé au rng global).
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    noise = np_rng.normal(0.0, sigma, arr.shape).astype(np.float32)
    out = np.clip(arr + noise, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode=img.mode)


def aug_noise_poisson(img: Image.Image, rng: random.Random) -> Image.Image:
    """Bruit photonique (plus fidèle physiquement que gaussien).

    Modélise les fluctuations de comptage de photons. Pas de paramètre :
    le bruit est proportionnel à l'intensité du pixel.
    """
    arr = np.asarray(img, dtype=np.float32)
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    # On normalise dans [0, 1] puis on multiplie par un compte de photons fictif
    # avant de tirer le poisson. Plus le compte est faible, plus le bruit est marqué.
    photons = 50.0
    scaled = arr / 255.0 * photons
    noisy = np_rng.poisson(scaled).astype(np.float32)
    out = np.clip(noisy / photons * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode=img.mode)


# --- Pipeline ------------------------------------------------------------

# Registre interne : nom -> fonction
_AUG_REGISTRY: dict[str, Callable[..., Image.Image]] = {
    "rotation":        aug_rotation,
    "translation":     aug_translation,
    "zoom":            aug_zoom,
    "brightness":      aug_brightness,
    "contrast":        aug_contrast,
    "blur":            aug_blur,
    "noise_gaussian":  aug_noise_gaussian,
    "noise_poisson":   aug_noise_poisson,
}

# Augmentations explicitement interdites (raison : asymétrie anatomique).
_FORBIDDEN_AUGS = {"horizontal_flip", "vertical_flip", "flip_h", "flip_v"}


class AugmentationPipeline:
    """Applique une séquence d'augmentations PIL → PIL avec probabilité par étage.

    Construction :

        pipe = AugmentationPipeline([
            ("rotation",   {"max_angle": 10, "p": 0.5}),
            ("brightness", {"factor_range": (0.8, 1.2), "p": 0.5}),
        ])

    Chaque étage est un tuple ``(nom, params)`` où ``params`` peut contenir :
    - ``p`` (float) : probabilité d'application de l'étage (défaut 1.0)
    - les paramètres propres à l'augmentation (max_angle, factor_range, etc.)
    """

    def __init__(self, steps: list[tuple[str, dict]], seed: int | None = None) -> None:
        self.steps: list[tuple[str, dict]] = []
        for name, params in steps:
            if name in _FORBIDDEN_AUGS:
                raise ValueError(
                    f"Augmentation '{name}' interdite : "
                    "les flips inversent l'asymétrie cardiaque sur radiographie."
                )
            if name not in _AUG_REGISTRY:
                raise ValueError(
                    f"Augmentation inconnue : '{name}'. "
                    f"Disponibles : {sorted(_AUG_REGISTRY)}"
                )
            self.steps.append((name, dict(params)))
        self._rng = random.Random(seed)

    def __call__(self, img: Image.Image) -> Image.Image:
        out = img
        for name, params in self.steps:
            params = dict(params)
            p = params.pop("p", 1.0)
            if self._rng.random() > p:
                continue
            fn = _AUG_REGISTRY[name]
            out = fn(out, self._rng, **params)
        return out

    def __repr__(self) -> str:
        names = [name for name, _ in self.steps]
        return f"AugmentationPipeline({names})"


def list_available_augmentations() -> list[str]:
    """Retourne la liste des noms d'augmentations disponibles."""
    return sorted(_AUG_REGISTRY.keys())
