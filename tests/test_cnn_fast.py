"""Le backend batché float32 doit donner les mêmes prédictions que le backend
numpy par-image (à la tolérance float32 près), entraîner, et produire des
checkpoints rechargeables par model_io.
"""
import random
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import train_mnist  # noqa: E402
from cnn.fast_backend import build_fast_pneumonia_net, FastConvNet  # noqa: E402
from scripts.train_cnn import build_pneumonia_network  # noqa: E402

IMG = 64  # taille de production : l'archi a 4 conv+pool, 32 collapse avant la 4e conv


def _copy_into_fast(per_image_net, fast_net):
    for src, dst in zip(per_image_net.layers, fast_net.layers):
        if hasattr(src, "filters"):
            dst.filters = np.asarray(src.filters, dtype="float32")
            dst.biases = np.asarray(src.biases, dtype="float32")
        elif hasattr(src, "weights"):
            dst.weights = np.asarray(src.weights, dtype="float32")
            dst.biases = np.asarray(src.biases, dtype="float32")


def test_forward_parity_vs_per_image():
    np_net = build_pneumonia_network(
        train_mnist.load_backend(backend="numpy"), image_size=IMG, n_classes=2
    )
    fast = build_fast_pneumonia_net(image_size=IMG, n_classes=2, device="cpu")
    _copy_into_fast(np_net, fast)

    rng = random.Random(0)
    imgs = [[[[rng.uniform(0, 1) for _ in range(IMG)] for _ in range(IMG)]] for _ in range(4)]
    per_image = np.array([np_net.predict(im) for im in imgs])          # (4, 2)
    batched = fast.predict_proba(np.array(imgs, dtype="float32"))       # (4, 2)
    assert np.allclose(per_image, batched, atol=1e-3), f"{per_image}\n{batched}"


def test_training_reduces_loss():
    rng = np.random.default_rng(0)
    # 2 classes séparables : classe 1 = images plus lumineuses
    X = np.concatenate([
        rng.uniform(0.0, 0.4, size=(20, 1, IMG, IMG)),
        rng.uniform(0.6, 1.0, size=(20, 1, IMG, IMG)),
    ]).astype("float32")
    y = np.array([0] * 20 + [1] * 20)

    net = build_fast_pneumonia_net(image_size=IMG, n_classes=2, device="cpu")
    p0 = net.predict_proba(X)
    loss0 = float(-np.log(p0[np.arange(40), y] + 1e-7).mean())
    net.train(X, y, epochs=8, batch_size=8, learning_rate=0.02, seed=0)
    p1 = net.predict_proba(X)
    loss1 = float(-np.log(p1[np.arange(40), y] + 1e-7).mean())
    assert loss1 < loss0, f"loss {loss0:.3f} -> {loss1:.3f}"


def test_checkpoint_compatible(tmp_path):
    fast = build_fast_pneumonia_net(image_size=IMG, n_classes=2, device="cpu")
    rng = random.Random(1)
    imgs = np.array(
        [[[[rng.uniform(0, 1) for _ in range(IMG)] for _ in range(IMG)]] for _ in range(3)],
        dtype="float32",
    )
    before = fast.predict_proba(imgs)

    path = fast.save(tmp_path / "fast.json")

    # Rechargé par le loader unifié (backend par-image) : prédictions identiques.
    from model_io import load_model
    reloaded = load_model(path)
    after = np.array([reloaded.predict(im.tolist()) for im in imgs])
    assert np.allclose(before, after, atol=1e-3), f"{before}\n{after}"
