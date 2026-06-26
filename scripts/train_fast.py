"""Entraînement CNN **rapide** (batché float32, CPU ou GPU) sur chest_xray.

~6x plus rapide que ``--backend numpy`` sur CPU, et prêt pour le GPU :
``--device gpu`` exécute le même code sur la carte NVIDIA via CuPy
(``pip install cupy-cuda12x``).

Le checkpoint produit est au format unifié -> rechargeable dans le dashboard
(Evaluate / Predict) et par ``src.persistence`` / ``model_io``.

Usage :
    # CPU, run réel
    python scripts/train_fast.py --epochs 10 --train-limit 2000 --augment --balance oversample

    # GPU (après `pip install cupy-cuda12x`)
    python scripts/train_fast.py --epochs 20 --train-limit 5000 --device gpu
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cnn.fast_backend import build_fast_pneumonia_net  # noqa: E402
from src.dataset.loader import PneumoniaDataset  # noqa: E402

_CACHE_DIR = _REPO_ROOT / "data" / ".cache"


def _decode_split(root, image_size, n_classes, limit, augment, balance, seed):
    label_mode = "trinary" if n_classes == 3 else "binary"
    ds = PneumoniaDataset(
        root=root, image_size=image_size, output_format="tensor3d",
        n_classes=n_classes, label_mode=label_mode,
        augmentations=([
            ("rotation", {"max_angle": 10, "p": 0.5}),
            ("zoom", {"scale_min": 0.9, "scale_max": 1.1, "p": 0.5}),
            ("brightness", {"factor_range": [0.8, 1.2], "p": 0.4}),
            ("contrast", {"factor_range": [0.8, 1.2], "p": 0.4})
        ] if augment else []),
        balance_strategy=(balance or None), seed=seed, verbose=True,
    )
    X, y = ds.load()
    if limit and limit < len(X):
        rng = random.Random(seed)
        idx = rng.sample(range(len(X)), limit)
        X = [X[i] for i in idx]
        y = [y[i] for i in idx]
    return np.asarray(X, dtype="float32"), np.asarray(y)


def _load_split(root, image_size, n_classes, limit, augment, balance, seed, use_cache=True):
    """Charge un split en (N, 1, H, W) float32, avec **cache disque**.

    Le décodage des JPEG (~14 ms/image, ~70 s pour le train) domine le coût
    end-to-end une fois le calcul sur GPU. On le paie **une fois** : le tenseur
    décodé est mis en cache dans ``data/.cache/`` (clé = tous les paramètres qui
    affectent le contenu), puis rechargé en ~1 s.
    """
    if not use_cache:
        return _decode_split(root, image_size, n_classes, limit, augment, balance, seed)

    key_src = json.dumps([Path(root).name, image_size, n_classes, limit,
                          bool(augment), balance, seed], sort_keys=True)
    key = hashlib.md5(key_src.encode()).hexdigest()[:16]
    cache = _CACHE_DIR / f"{Path(root).name}_{image_size}_{key}.npz"
    if cache.exists():
        d = np.load(cache)
        print(f"[cache] {cache.name} -> {d['X'].shape} (rechargé, pas de décodage)")
        return d["X"], d["y"]

    X, y = _decode_split(root, image_size, n_classes, limit, augment, balance, seed)
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache, X=X, y=y)
    print(f"[cache] écrit {cache.name} ({X.nbytes // 1_000_000} Mo) — runs suivants instantanés")
    return X, y


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--learning-rate", type=float, default=0.01)
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--n-classes", type=int, choices=[2, 3], default=2)
    p.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    p.add_argument("--augment", action="store_true")
    p.add_argument("--balance", choices=["oversample", "undersample"], default=None)
    p.add_argument("--train-limit", type=int, default=None)
    p.add_argument("--test-limit", type=int, default=None)
    p.add_argument("--output", default="checkpoints/cnn/cnn_fast")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-cache", action="store_true",
                   help="Ne pas utiliser le cache disque des tenseurs décodés.")
    args = p.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    data = next((_REPO_ROOT / "data" / n for n in ("chest_Xray", "chest_xray")
                 if (_REPO_ROOT / "data" / n).exists()), None)
    if data is None:
        raise FileNotFoundError("Dataset absent — voir docs/INSTALL.md")

    print(f"[setup] device={args.device} image_size={args.image_size} "
          f"epochs={args.epochs} batch={args.batch_size} lr={args.learning_rate}")
    use_cache = not args.no_cache
    print("[load] train ...")
    Xtr, ytr = _load_split(data / "train", args.image_size, args.n_classes,
                           args.train_limit, args.augment, args.balance, args.seed, use_cache)
    print("[load] test ...")
    Xte, yte = _load_split(data / "test", args.image_size, args.n_classes,
                           args.test_limit, False, None, args.seed, use_cache)
    print(f"[data] train={Xtr.shape} test={Xte.shape}")

    net = build_fast_pneumonia_net(args.image_size, args.n_classes, device=args.device)

    def on_epoch_end(epoch, loss, lr):
        proba = net.predict_proba(Xte)
        acc = float((proba.argmax(axis=1) == yte).mean()) * 100
        print(f"[epoch {epoch + 1}/{args.epochs}] loss={loss:.4f} test_acc={acc:.2f}%")
        return lr

    print("[train] go...")
    t0 = time.perf_counter()
    net.train(Xtr, ytr, epochs=args.epochs, batch_size=args.batch_size,
              learning_rate=args.learning_rate, seed=args.seed, on_epoch_end=on_epoch_end)
    dt = time.perf_counter() - t0
    imgs = Xtr.shape[0] * args.epochs
    print(f"[train] {imgs} images en {dt:.1f}s = {imgs / dt:.1f} img/s")

    out = net.save(_REPO_ROOT / args.output)
    print(f"[save] checkpoint -> {out}")


if __name__ == "__main__":
    main()
