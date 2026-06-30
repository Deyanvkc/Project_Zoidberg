"""Backend CNN **batché** et **float32**, prêt pour le GPU (CuPy).

Deux accélérations par rapport au backend numpy par-image :
1. **Mini-batch** : on traite N images d'un coup en (N, C, H, W) — un seul gros
   appel BLAS/GPU au lieu de N petits, ce qui amortit le surcoût Python et
   sature le matériel.
2. **float32** : 2× moins de bande passante mémoire que float64.

L'« array module » (`xp`) est swappable : ``numpy`` (CPU) ou ``cupy`` (GPU).
Le *même* code tourne sur le RTX 3050 avec ``device="gpu"`` une fois
``cupy-cuda12x`` installé — aucune réécriture.

Le layout des poids est identique à ``cnn/core`` → les checkpoints restent
interchangeables avec les backends ``python`` / ``numpy`` (via ``model_io``).

Usage :

    from cnn.fast_backend import FastConvNet, build_fast_pneumonia_net
    net = build_fast_pneumonia_net(image_size=64, n_classes=2, device="cpu")
    net.train(X, Y, epochs=10, batch_size=32, learning_rate=0.01)
    proba = net.predict_proba(X_test)   # (N, n_classes) numpy
"""
from __future__ import annotations

import sys
import os
from pathlib import Path

import numpy as np

_CNN_ROOT = Path(__file__).resolve().parent
if str(_CNN_ROOT) not in sys.path:
    sys.path.insert(0, str(_CNN_ROOT))


def _add_cuda_dll_directories() -> None:
    """Make CUDA DLL lookup explicit on Windows before CuPy loads cuBLAS."""
    if os.name != "nt":
        return
    candidates: list[Path] = []
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        candidates.append(Path(cuda_path) / "bin")
    candidates.extend([
        Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin"),
        Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.7\bin"),
        Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin"),
        Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5\bin"),
        Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin"),
    ])
    for path in candidates:
        if path.exists():
            os.add_dll_directory(str(path))


def get_xp(device: str):
    """Retourne le module tableau : numpy (cpu) ou cupy (gpu).

    Si ``device="gpu"``, CuPy/CUDA doit être réellement disponible. On refuse
    le repli silencieux sur CPU pour éviter qu'un run annoncé GPU consomme toute
    la RAM/CPU sans utiliser la carte dédiée.
    """
    if device == "gpu":
        try:
            _add_cuda_dll_directories()
            import cupy as cp  # import paresseux, seulement si demandé
            count = cp.cuda.runtime.getDeviceCount()
            if count <= 0:
                raise RuntimeError("CuPy est installé mais aucun périphérique CUDA n'est détecté.")
            # Force allocation + cuBLAS matmul so driver/runtime/DLL errors fail before training.
            a = cp.zeros((2, 2), dtype="float32")
            b = cp.zeros((2, 2), dtype="float32")
            _ = cp.matmul(a, b)
            cp.cuda.Stream.null.synchronize()
            return cp
        except ImportError as exc:
            raise RuntimeError(
                "Backend GPU demandé, mais CuPy n'est pas installé. "
                f"Python utilisé: {sys.executable}. "
                "Installe cupy-cuda12x dans ce même environnement ou choisis le backend NumPy/Python."
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"Backend GPU demandé, mais CUDA/CuPy n'est pas utilisable avec Python {sys.executable} : {exc}"
            ) from exc
    return np


def _to_list(arr):
    """Convertit un tableau numpy/cupy en listes Python (pour la sérialisation)."""
    host = arr.get() if hasattr(arr, "get") else arr
    return np.asarray(host, dtype=np.float64).tolist()


DT = "float32"


# =====================================================================
# Couches batchées — entrée (N, C, H, W) ou (N, D)
# =====================================================================

class ConvolutionalLayer:
    def __init__(self, nb_filters, filter_size, input_depth, xp=np):
        self.xp = xp
        self.nb_filters = nb_filters
        self.filter_size = filter_size
        self.input_depth = input_depth
        limit = float(np.sqrt(6.0 / (input_depth * filter_size * filter_size)))
        init = np.random.uniform(
            -limit, limit, size=(nb_filters, input_depth, filter_size, filter_size)
        ).astype(DT)
        self.filters = xp.asarray(init)
        self.biases = xp.zeros(nb_filters, dtype=DT)

    def forward(self, X):  # X: (N, C, H, W)
        # im2col + un seul GEMM : bien plus rapide que des einsum par position
        # de noyau (surtout pour la 1re couche, grand output / petit C).
        xp = self.xp
        self.input_data = X
        N, C, H, W = X.shape
        fs, F = self.filter_size, self.nb_filters
        OH, OW = H - fs + 1, W - fs + 1
        cols = xp.empty((N, C, fs, fs, OH, OW), dtype=DT)
        for dy in range(fs):
            for dx in range(fs):
                cols[:, :, dy, dx] = X[:, :, dy:dy + OH, dx:dx + OW]
        self._cols = cols.reshape(N, C * fs * fs, OH * OW)      # (N, K, P)
        self._OHW = (OH, OW)
        Wm = self.filters.reshape(F, C * fs * fs)               # (F, K)
        out = xp.matmul(Wm, self._cols).reshape(N, F, OH, OW)   # (N, F, P)
        out += self.biases[None, :, None, None]
        return out

    def backward(self, dO):  # dO: (N, F, OH, OW), déjà /N
        xp = self.xp
        X = self.input_data
        N, C, H, W = X.shape
        fs, F = self.filter_size, self.nb_filters
        OH, OW = self._OHW
        self.bias_gradient = dO.sum(axis=(0, 2, 3))             # (F,)
        dO_flat = dO.reshape(N, F, OH * OW)                     # (N, F, P)
        dW = xp.einsum("nfp,nkp->fk", dO_flat, self._cols, optimize=True)
        self.filter_gradients = dW.reshape(F, C, fs, fs)
        Wm = self.filters.reshape(F, C * fs * fs)
        dcols = xp.matmul(Wm.T, dO_flat).reshape(N, C, fs, fs, OH, OW)
        dX = xp.zeros((N, C, H, W), dtype=DT)
        for dy in range(fs):
            for dx in range(fs):
                dX[:, :, dy:dy + OH, dx:dx + OW] += dcols[:, :, dy, dx]
        return dX

    def update(self, lr):
        self.filters -= lr * self.filter_gradients
        self.biases -= lr * self.bias_gradient

    def get_config(self):
        return {
            "nb_filters": self.nb_filters, "filter_size": self.filter_size,
            "input_depth": self.input_depth,
            "filters": _to_list(self.filters), "biases": _to_list(self.biases),
        }

    @classmethod
    def from_config(cls, cfg, xp=np):
        layer = cls(cfg["nb_filters"], cfg["filter_size"], cfg["input_depth"], xp=xp)
        layer.filters = xp.asarray(np.array(cfg["filters"], dtype=DT))
        layer.biases = xp.asarray(np.array(cfg["biases"], dtype=DT))
        return layer


class PoolingLayer:
    # ponytail: backward max-pool suppose des fenêtres non chevauchantes
    # (stride >= pool_size) — le projet utilise 2/2.
    def __init__(self, pool_size, stride, pooling_mode="max", padding=False, xp=np):
        self.xp = xp
        self.pool_size = pool_size
        self.stride = stride
        self.pooling_mode = pooling_mode
        self.padding = bool(padding)

    def _positions(self):
        return [(y, x) for y in range(self.pool_size) for x in range(self.pool_size)]

    def forward(self, X):  # (N, C, H, W)
        xp = self.xp
        if self.padding:
            X = xp.pad(X, ((0, 0), (0, 0), (1, 1), (1, 1)))
        self.input_shape = X.shape
        N, C, H, W = X.shape
        ps, st = self.pool_size, self.stride
        OH = (H - ps) // st + 1
        OW = (W - ps) // st + 1
        if st == ps:  # fenêtres jointives (cas du projet 2/2) -> reshape rapide
            self._fast = True
            Hc, Wc = OH * ps, OW * ps
            Xc = X[:, :, :Hc, :Wc].reshape(N, C, OH, ps, OW, ps)
            self._crop = (Hc, Wc)
            if self.pooling_mode == "max":
                out = Xc.max(axis=(3, 5))
                self._mask = (Xc == out[:, :, :, None, :, None])
                return out
            self._mask = None
            return Xc.mean(axis=(3, 5))
        # cas général (chevauchement) : stack
        self._fast = False
        windows = xp.stack(
            [X[:, :, y:y + st * OH:st, x:x + st * OW:st] for (y, x) in self._positions()],
            axis=0,
        )
        if self.pooling_mode == "max":
            self.argmax = windows.argmax(axis=0)
            return windows.max(axis=0)
        self.argmax = None
        return windows.mean(axis=0)

    def backward(self, dO):  # (N, C, OH, OW)
        xp = self.xp
        N, C, H, W = self.input_shape
        ps, st = self.pool_size, self.stride
        OH, OW = dO.shape[2], dO.shape[3]
        if self._fast:
            Hc, Wc = self._crop
            if self.pooling_mode == "max":
                # ponytail: en cas d'égalité de max, le gradient est dupliqué
                # (impact négligeable). Sinon il faudrait diviser par le compte.
                dXc = self._mask * dO[:, :, :, None, :, None]
            else:
                dXc = (dO / (ps * ps))[:, :, :, None, :, None] * xp.ones((1, 1, 1, ps, 1, ps), dtype=DT)
            ig = xp.zeros((N, C, H, W), dtype=DT)
            ig[:, :, :Hc, :Wc] = dXc.reshape(N, C, Hc, Wc)
        else:
            ig = xp.zeros((N, C, H, W), dtype=DT)
            if self.pooling_mode == "max":
                for k, (y, x) in enumerate(self._positions()):
                    ig[:, :, y:y + st * OH:st, x:x + st * OW:st] += dO * (self.argmax == k)
            else:
                share = dO / (ps * ps)
                for (y, x) in self._positions():
                    ig[:, :, y:y + st * OH:st, x:x + st * OW:st] += share
        if self.padding:
            ig = ig[:, :, 1:-1, 1:-1]
        return ig

    def update(self, lr):
        pass

    def get_config(self):
        return {"pool_size": self.pool_size, "stride": self.stride,
                "pooling_mode": self.pooling_mode, "padding": bool(self.padding)}

    @classmethod
    def from_config(cls, cfg, xp=np):
        return cls(cfg["pool_size"], cfg["stride"], cfg["pooling_mode"], cfg["padding"], xp=xp)


class FlattenLayer:
    def __init__(self, xp=np):
        self.xp = xp

    def forward(self, X):  # (N, C, H, W)
        self.input_shape = X.shape
        return X.reshape(X.shape[0], -1)  # (N, C*H*W)

    def backward(self, dO):
        return dO.reshape(self.input_shape)

    def update(self, lr):
        pass

    def get_config(self):
        return {}

    @classmethod
    def from_config(cls, cfg, xp=np):
        return cls(xp=xp)


class GlobalAveragePoolingLayer:
    def __init__(self, xp=np):
        self.xp = xp

    def forward(self, X):  # (N, C, H, W)
        self.input_shape = X.shape
        return X.mean(axis=(2, 3))

    def backward(self, dO):  # (N, C)
        xp = self.xp
        N, C, H, W = self.input_shape
        return xp.ones((N, C, H, W), dtype=DT) * dO[:, :, None, None] / (H * W)

    def update(self, lr):
        pass

    def get_config(self):
        return {}

    @classmethod
    def from_config(cls, cfg, xp=np):
        return cls(xp=xp)


class ReLULayer:
    def __init__(self, xp=np):
        self.xp = xp

    def forward(self, X):
        self.mask = X > 0
        return X * self.mask

    def backward(self, dO):
        return dO * self.mask

    def update(self, lr):
        pass

    def get_config(self):
        return {}

    @classmethod
    def from_config(cls, cfg, xp=np):
        return cls(xp=xp)


class FullyConnectedLayer:
    def __init__(self, input_size, output_size, xp=np):
        self.xp = xp
        self.input_size = input_size
        self.output_size = output_size
        limit = float(np.sqrt(6.0 / input_size))
        init = np.random.uniform(-limit, limit, size=(input_size, output_size)).astype(DT)
        self.weights = xp.asarray(init)
        self.biases = xp.zeros(output_size, dtype=DT)

    def forward(self, X):  # (N, in)
        self.input_data = X
        return X @ self.weights + self.biases  # (N, out)

    def backward(self, dO):  # (N, out), déjà /N
        self.weight_gradient = self.input_data.T @ dO    # (in, out), sommé sur le batch
        self.bias_gradient = dO.sum(axis=0)              # (out,)
        return dO @ self.weights.T                        # (N, in)

    def update(self, lr):
        self.weights -= lr * self.weight_gradient
        self.biases -= lr * self.bias_gradient

    def get_config(self):
        return {"input_size": self.input_size, "output_size": self.output_size,
                "weights": _to_list(self.weights), "biases": _to_list(self.biases)}

    @classmethod
    def from_config(cls, cfg, xp=np):
        layer = cls(cfg["input_size"], cfg["output_size"], xp=xp)
        layer.weights = xp.asarray(np.array(cfg["weights"], dtype=DT))
        layer.biases = xp.asarray(np.array(cfg["biases"], dtype=DT))
        return layer


_LAYER_TYPES = {
    "ConvolutionalLayer": ConvolutionalLayer,
    "PoolingLayer": PoolingLayer,
    "FlattenLayer": FlattenLayer,
    "GlobalAveragePoolingLayer": GlobalAveragePoolingLayer,
    "ReLULayer": ReLULayer,
    "FullyConnectedLayer": FullyConnectedLayer,
}


# =====================================================================
# Réseau batché + entraîneur
# =====================================================================

class _ProblemTag:
    """Mince adaptateur pour que model_io.save_model lise problem_type."""
    def __init__(self, value):
        self.problem_type = value


class FastConvNet:
    """CNN batché softmax/cross-entropy (MULTI_CLASS)."""

    def __init__(self, layers, n_classes, device="cpu"):
        self.layers = layers
        self.n_classes = n_classes
        self.device = device
        self.xp = get_xp(device)
        # Tag de compatibilité pour model_io.save_model (format_version 2).
        self.helpers = _ProblemTag("multi_class_classification")

    # --- forward / softmax ---
    def _forward(self, X):
        for layer in self.layers:
            X = layer.forward(X)
        return X  # logits (N, C)

    def _softmax(self, logits):
        xp = self.xp
        z = logits - logits.max(axis=1, keepdims=True)
        e = xp.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict_proba(self, X):
        """Probabilités (N, n_classes) en numpy (host), par mini-batches."""
        xp = self.xp
        X = xp.asarray(np.asarray(X, dtype=DT))
        outs = []
        for i in range(0, X.shape[0], 256):
            p = self._softmax(self._forward(X[i:i + 256]))
            outs.append(p.get() if hasattr(p, "get") else p)
        return np.concatenate(outs, axis=0)

    # --- entraînement ---
    def _one_hot_labels(self, Y):
        Y = np.asarray(Y)
        if Y.ndim == 1:
            oh = np.zeros((Y.shape[0], self.n_classes), dtype=DT)
            oh[np.arange(Y.shape[0]), Y.astype(int)] = 1.0
            return oh
        return Y.astype(DT)

    def train_batch(self, X, Y, learning_rate=0.01):
        """Train one mini-batch and return its mean cross-entropy loss."""
        xp = self.xp
        Xb = xp.asarray(np.asarray(X, dtype=DT))
        Yb = xp.asarray(self._one_hot_labels(Y))
        nb = Xb.shape[0]
        logits = self._forward(Xb)
        p = self._softmax(logits)
        eps = 1e-7
        loss = float(-(Yb * xp.log(p + eps)).sum() / nb)
        dO = (p - Yb) / nb
        for layer in reversed(self.layers):
            dO = layer.backward(dO)
        for layer in self.layers:
            layer.update(learning_rate)
        return loss

    def train(self, X, Y, epochs=10, batch_size=32, learning_rate=0.01,
              shuffle=True, on_epoch_end=None, seed=42):
        """X: (N,1,H,W) ; Y: labels entiers (N,) ou one-hot (N,C)."""
        xp = self.xp
        X = xp.asarray(np.asarray(X, dtype=DT))
        Y = xp.asarray(self._one_hot_labels(Y))
        n = X.shape[0]
        rng = np.random.default_rng(seed)
        lr = learning_rate
        for epoch in range(epochs):
            idx = rng.permutation(n) if shuffle else np.arange(n)
            losses = []
            for start in range(0, n, batch_size):
                # indices côté device (cupy exige des index arrays sur le GPU)
                b = xp.asarray(idx[start:start + batch_size])
                Xb, Yb = X[b], Y[b]
                nb = Xb.shape[0]
                logits = self._forward(Xb)
                p = self._softmax(logits)
                # perte CE moyenne + dérivée combinée softmax-CE, déjà /nb
                eps = 1e-7
                loss = float(-(Yb * xp.log(p + eps)).sum() / nb)
                losses.append(loss)
                dO = (p - Yb) / nb
                for layer in reversed(self.layers):
                    dO = layer.backward(dO)
                for layer in self.layers:
                    layer.update(lr)
            mean_loss = float(np.mean(losses)) if losses else float("nan")
            if on_epoch_end is not None:
                res = on_epoch_end(epoch, mean_loss, lr)
                if res is not None:
                    lr = float(res)
        return self

    # --- persistance (format compatible model_io / dashboard) ---
    def save(self, path):
        from model_io import save_model
        return save_model(self, path)

    @classmethod
    def load(cls, path, n_classes=2, device="cpu"):
        import json
        xp = get_xp(device)
        p = Path(path)
        if p.suffix != ".json":
            p = p.with_suffix(".json")
        payload = json.loads(p.read_text(encoding="utf-8"))
        layers = []
        for lp in payload["layers"]:
            cls_ = _LAYER_TYPES[lp["type"]]
            cfg = {k: v for k, v in lp.items() if k != "type"}
            layers.append(cls_.from_config(cfg, xp=xp))
        return cls(layers, n_classes=n_classes, device=device)


def _normalize_cnn_architecture(architecture):
    architecture = (architecture or "compact").strip().lower()
    if architecture not in {"compact", "deep"}:
        raise ValueError("Architecture CNN inconnue: %r. Valeurs: compact, deep." % architecture)
    return architecture


def build_fast_pneumonia_net(image_size=64, n_classes=2, device="cpu", architecture="compact"):
    """Même architecture que scripts/train_cnn.py, version batchée."""
    xp = get_xp(device)
    architecture = _normalize_cnn_architecture(architecture)
    if architecture == "deep":
        layers = [
            ConvolutionalLayer(32, 3, 1, xp=xp), ReLULayer(xp=xp),
            ConvolutionalLayer(32, 3, 32, xp=xp), ReLULayer(xp=xp),
            PoolingLayer(2, 2, "max", False, xp=xp),
            ConvolutionalLayer(64, 3, 32, xp=xp), ReLULayer(xp=xp),
            ConvolutionalLayer(64, 3, 64, xp=xp), ReLULayer(xp=xp),
            PoolingLayer(2, 2, "max", False, xp=xp),
            ConvolutionalLayer(128, 3, 64, xp=xp), ReLULayer(xp=xp),
            ConvolutionalLayer(128, 3, 128, xp=xp), ReLULayer(xp=xp),
            PoolingLayer(2, 2, "max", False, xp=xp),
            ConvolutionalLayer(256, 3, 128, xp=xp), ReLULayer(xp=xp),
            GlobalAveragePoolingLayer(xp=xp),
            FullyConnectedLayer(256, 64, xp=xp), ReLULayer(xp=xp),
            FullyConnectedLayer(64, n_classes, xp=xp),
        ]
    else:
        layers = [
            ConvolutionalLayer(16, 5, 1, xp=xp), ReLULayer(xp=xp),
            PoolingLayer(2, 2, "max", False, xp=xp),
            ConvolutionalLayer(32, 3, 16, xp=xp), ReLULayer(xp=xp),
            PoolingLayer(2, 2, "max", False, xp=xp),
            ConvolutionalLayer(64, 3, 32, xp=xp), ReLULayer(xp=xp),
            PoolingLayer(2, 2, "max", False, xp=xp),
            ConvolutionalLayer(128, 3, 64, xp=xp), ReLULayer(xp=xp),
            PoolingLayer(2, 2, "max", False, xp=xp),
            GlobalAveragePoolingLayer(xp=xp),
            FullyConnectedLayer(128, 64, xp=xp), ReLULayer(xp=xp),
            FullyConnectedLayer(64, n_classes, xp=xp),
        ]
    return FastConvNet(layers, n_classes=n_classes, device=device)
