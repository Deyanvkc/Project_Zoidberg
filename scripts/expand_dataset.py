"""Expansion automatisée du dataset : matérialise un train **augmenté + rééquilibré** sur disque.

Répond au critère *data_creation* (expansion par script). Contrairement à
l'augmentation à la volée (appliquée en RAM pendant l'entraînement), ce script
écrit un dataset augmenté **persistant** sous ``data/chest_xray_aug/train/`` :
- les images originales sont copiées ;
- la classe minoritaire (NORMAL) reçoit des copies augmentées jusqu'à rééquilibrage.

Augmentations **médicalement sûres** uniquement (rotation légère, zoom,
luminosité, contraste) — pas de miroir (asymétrie cardiaque), cf. docs/DATA_AUGMENTATION.md.

Usage :
    python scripts/expand_dataset.py --out data/chest_xray_aug --image-size 64
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.dataset.augmentation import aug_brightness, aug_contrast, aug_rotation, aug_zoom  # noqa: E402

_EXT = {".jpg", ".jpeg", ".png"}


def _augment(img: Image.Image, rng: random.Random) -> Image.Image:
    img = aug_rotation(img, rng, max_angle=8.0)
    img = aug_zoom(img, rng, scale_min=0.92, scale_max=1.08)
    img = aug_brightness(img, rng, factor_range=(0.85, 1.15))
    img = aug_contrast(img, rng, factor_range=(0.85, 1.15))
    return img


def _list_images(folder: Path) -> list[Path]:
    return [p for p in folder.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in _EXT]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data/chest_xray_aug")
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    data = next((_ROOT / "data" / n for n in ("chest_Xray", "chest_xray")
                 if (_ROOT / "data" / n).exists()), None)
    if data is None:
        raise FileNotFoundError("Dataset absent — voir docs/INSTALL.md")

    rng = random.Random(args.seed)
    out_train = _ROOT / args.out / "train"
    counts = {}
    src_counts = {}
    for cls in ("NORMAL", "PNEUMONIA"):
        src_counts[cls] = len(_list_images(data / "train" / cls))
    target = max(src_counts.values())  # rééquilibrer vers la classe majoritaire

    sz = args.image_size
    for cls in ("NORMAL", "PNEUMONIA"):
        src = data / "train" / cls
        dst = out_train / cls
        dst.mkdir(parents=True, exist_ok=True)
        imgs = _list_images(src)
        n = 0
        # 1) copier les originales (redimensionnées en niveaux de gris, format homogène)
        for path in imgs:
            Image.open(path).convert("L").resize((sz, sz)).save(dst / f"{path.stem}.png")
            n += 1
        # 2) augmenter la minorité jusqu'à parité
        need = target - len(imgs)
        i = 0
        while need > 0 and imgs:
            base = imgs[i % len(imgs)]
            img = Image.open(base).convert("L").resize((sz, sz))
            _augment(img, rng).save(dst / f"{base.stem}_aug{i}.png")
            n += 1
            need -= 1
            i += 1
        counts[cls] = n

    print(f"[expand] source train : {src_counts}")
    print(f"[expand] dataset augmenté -> {out_train} : {counts}")
    assert counts["NORMAL"] == counts["PNEUMONIA"], "le dataset matérialisé doit être équilibré"
    print(f"[expand] OK — {sum(counts.values())} images écrites (équilibrées {counts['NORMAL']}/{counts['PNEUMONIA']}).")


if __name__ == "__main__":
    main()
