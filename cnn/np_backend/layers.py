"""Couches CNN vectorisées numpy (drop-in du backend cnn/core/).

Chaque couche expose la même API que sa jumelle pur-Python :
``forward`` / ``backward`` / ``update`` / ``get_config`` / ``from_config`` /
``zero_grad`` / ``accumulate_grad`` / ``update_accumulated``.

Layout des poids identique à cnn/core/ :
- Conv  : filters[nb_filters][input_depth][fs][fs], biases[nb_filters]
- FC    : weights[input_size][output_size], biases[output_size]

Donc un checkpoint entraîné avec ce backend se recharge tel quel avec le
backend ``python`` (et inversement).
"""
from __future__ import annotations

import numpy as np


class ConvolutionalLayer:
    """Convolution valide (cross-corrélation) vectorisée.

    Au lieu des 6 boucles imbriquées du backend pur-Python, on boucle
    seulement sur les ``fs*fs`` positions du noyau et on vectorise le reste
    via ``einsum``. Mathématiquement identique.
    """

    def __init__(self, nb_filters, filter_size, input_depth):
        self.nb_filters = nb_filters
        self.filter_size = filter_size
        self.input_depth = input_depth
        self.nb_channel = input_depth
        limit = np.sqrt(6.0 / (input_depth * filter_size * filter_size))
        self.filters = np.random.uniform(
            -limit, limit, size=(nb_filters, input_depth, filter_size, filter_size)
        )
        self.biases = np.zeros(nb_filters)
        self.input_data = None
        self._acc_filter = None
        self._acc_bias = None
        self._acc_count = 0

    def forward(self, input_data):
        X = np.asarray(input_data, dtype=float)  # (C, H, W)
        self.input_data = X
        self.nb_channel = X.shape[0]
        _, H, W = X.shape
        fs = self.filter_size
        OH, OW = H - fs + 1, W - fs + 1
        out = np.zeros((self.nb_filters, OH, OW))
        for dy in range(fs):
            for dx in range(fs):
                Xs = X[:, dy:dy + OH, dx:dx + OW]        # (C, OH, OW)
                Wk = self.filters[:, :, dy, dx]           # (F, C)
                out += np.einsum("fc,chw->fhw", Wk, Xs)
        out += self.biases[:, None, None]
        return out

    def backward(self, output_gradient):
        dO = np.asarray(output_gradient, dtype=float)     # (F, OH, OW)
        X = self.input_data
        fs = self.filter_size
        OH, OW = dO.shape[1], dO.shape[2]
        self.bias_gradient = dO.sum(axis=(1, 2))          # (F,)
        self.filter_gradients = np.zeros_like(self.filters)
        input_gradient = np.zeros_like(X)
        for dy in range(fs):
            for dx in range(fs):
                Xs = X[:, dy:dy + OH, dx:dx + OW]
                self.filter_gradients[:, :, dy, dx] = np.einsum("fhw,chw->fc", dO, Xs)
                Wk = self.filters[:, :, dy, dx]
                input_gradient[:, dy:dy + OH, dx:dx + OW] += np.einsum("fc,fhw->chw", Wk, dO)
        self.input_gradient = input_gradient
        return input_gradient

    def update(self, learning_rate):
        self.biases -= learning_rate * self.bias_gradient
        self.filters -= learning_rate * self.filter_gradients

    def zero_grad(self):
        self._acc_filter = np.zeros_like(self.filters)
        self._acc_bias = np.zeros(self.nb_filters)
        self._acc_count = 0

    def accumulate_grad(self):
        if self._acc_filter is None:
            self.zero_grad()
        self._acc_filter += self.filter_gradients
        self._acc_bias += self.bias_gradient
        self._acc_count += 1

    def update_accumulated(self, learning_rate):
        if self._acc_filter is None or self._acc_count == 0:
            return
        n = self._acc_count
        self.biases -= learning_rate * self._acc_bias / n
        self.filters -= learning_rate * self._acc_filter / n
        self.zero_grad()

    def get_config(self):
        return {
            "nb_filters": self.nb_filters,
            "filter_size": self.filter_size,
            "input_depth": self.input_depth,
            "filters": self.filters.tolist(),
            "biases": self.biases.tolist(),
        }

    @classmethod
    def from_config(cls, cfg):
        layer = cls(cfg["nb_filters"], cfg["filter_size"], cfg["input_depth"])
        layer.filters = np.array(cfg["filters"], dtype=float)
        layer.biases = np.array(cfg["biases"], dtype=float)
        return layer


class PoolingLayer:
    """Pooling max / moyenne vectorisé.

    ponytail: le backward max-pool suppose des fenêtres non chevauchantes
    (stride >= pool_size) — c'est le cas du projet (2/2). Pour du chevauchement
    il faudrait un scatter cumulatif (np.add.at).
    """

    def __init__(self, pool_size, stride, pooling_mode, padding):
        self.pool_size = pool_size
        self.stride = stride
        self.pooling_mode = pooling_mode
        self.padding = bool(padding)

    def _positions(self):
        return [(y, x) for y in range(self.pool_size) for x in range(self.pool_size)]

    def forward(self, input_data):
        X = np.asarray(input_data, dtype=float)
        if self.padding:
            X = np.pad(X, ((0, 0), (1, 1), (1, 1)))
        self.input_shape = X.shape
        C, H, W = X.shape
        ps, st = self.pool_size, self.stride
        OH = (H - ps) // st + 1
        OW = (W - ps) // st + 1
        windows = np.empty((ps * ps, C, OH, OW))
        for k, (y, x) in enumerate(self._positions()):
            windows[k] = X[:, y:y + st * OH:st, x:x + st * OW:st]
        if self.pooling_mode == "max":
            self.argmax = windows.argmax(axis=0)          # (C, OH, OW)
            return windows.max(axis=0)
        self.argmax = None
        return windows.mean(axis=0)

    def backward(self, output_gradient):
        dO = np.asarray(output_gradient, dtype=float)     # (C, OH, OW)
        C, H, W = self.input_shape
        ps, st = self.pool_size, self.stride
        OH, OW = dO.shape[1], dO.shape[2]
        ig = np.zeros((C, H, W))
        if self.pooling_mode == "max":
            for k, (y, x) in enumerate(self._positions()):
                mask = (self.argmax == k)
                ig[:, y:y + st * OH:st, x:x + st * OW:st] += dO * mask
        else:
            share = dO / (ps * ps)
            for (y, x) in self._positions():
                ig[:, y:y + st * OH:st, x:x + st * OW:st] += share
        if self.padding:
            ig = ig[:, 1:-1, 1:-1]
        return ig

    def update(self, learning_rate):
        pass

    def zero_grad(self):
        pass

    def accumulate_grad(self):
        pass

    def update_accumulated(self, learning_rate):
        pass

    def get_config(self):
        return {
            "pool_size": self.pool_size,
            "stride": self.stride,
            "pooling_mode": self.pooling_mode,
            "padding": bool(self.padding),
        }

    @classmethod
    def from_config(cls, cfg):
        return cls(cfg["pool_size"], cfg["stride"], cfg["pooling_mode"], cfg["padding"])


class FlattenLayer:
    def forward(self, input_data):
        X = np.asarray(input_data, dtype=float)
        self.input_shape = X.shape
        return X.ravel()  # ordre C = (canal, ligne, colonne) — identique à cnn/core

    def backward(self, output_gradient):
        return np.asarray(output_gradient, dtype=float).reshape(self.input_shape)

    def update(self, learning_rate):
        pass

    def zero_grad(self):
        pass

    def accumulate_grad(self):
        pass

    def update_accumulated(self, learning_rate):
        pass

    def get_config(self):
        return {}

    @classmethod
    def from_config(cls, cfg):
        return cls()


class ReLULayer:
    def forward(self, input_data):
        X = np.asarray(input_data, dtype=float)
        self.input_data = X
        return np.maximum(0.0, X)

    def backward(self, output_gradient):
        dO = np.asarray(output_gradient, dtype=float)
        return dO * (self.input_data > 0)

    def update(self, learning_rate):
        pass

    def zero_grad(self):
        pass

    def accumulate_grad(self):
        pass

    def update_accumulated(self, learning_rate):
        pass

    def get_config(self):
        return {}

    @classmethod
    def from_config(cls, cfg):
        return cls()


class GlobalAveragePoolingLayer:
    def forward(self, input_data):
        X = np.asarray(input_data, dtype=float)
        self.input_shape = X.shape
        return X.mean(axis=(1, 2))

    def backward(self, output_gradient):
        dO = np.asarray(output_gradient, dtype=float)
        _, H, W = self.input_shape
        return np.ones(self.input_shape, dtype=float) * dO[:, None, None] / (H * W)

    def update(self, learning_rate):
        pass

    def zero_grad(self):
        pass

    def accumulate_grad(self):
        pass

    def update_accumulated(self, learning_rate):
        pass

    def get_config(self):
        return {}

    @classmethod
    def from_config(cls, cfg):
        return cls()


class FullyConnectedLayer:
    def __init__(self, input_size, output_size):
        self.input_size = input_size
        self.output_size = output_size
        limit = np.sqrt(6.0 / input_size)
        self.weights = np.random.uniform(-limit, limit, size=(input_size, output_size))
        self.biases = np.zeros(output_size)
        self.input_data = None
        self._acc_w = None
        self._acc_b = None
        self._acc_count = 0

    def forward(self, input_data):
        x = np.asarray(input_data, dtype=float)
        self.input_data = x
        return x @ self.weights + self.biases

    def backward(self, output_gradient):
        dO = np.asarray(output_gradient, dtype=float)
        self.bias_gradient = dO
        self.weight_gradient = np.outer(self.input_data, dO)
        self.input_gradient = self.weights @ dO
        return self.input_gradient

    def update(self, learning_rate):
        self.biases -= learning_rate * self.bias_gradient
        self.weights -= learning_rate * self.weight_gradient

    def zero_grad(self):
        self._acc_w = np.zeros((self.input_size, self.output_size))
        self._acc_b = np.zeros(self.output_size)
        self._acc_count = 0

    def accumulate_grad(self):
        if self._acc_w is None:
            self.zero_grad()
        self._acc_w += self.weight_gradient
        self._acc_b += self.bias_gradient
        self._acc_count += 1

    def update_accumulated(self, learning_rate):
        if self._acc_w is None or self._acc_count == 0:
            return
        n = self._acc_count
        self.biases -= learning_rate * self._acc_b / n
        self.weights -= learning_rate * self._acc_w / n
        self.zero_grad()

    def get_config(self):
        return {
            "input_size": self.input_size,
            "output_size": self.output_size,
            "weights": self.weights.tolist(),
            "biases": self.biases.tolist(),
        }

    @classmethod
    def from_config(cls, cfg):
        layer = cls(cfg["input_size"], cfg["output_size"])
        layer.weights = np.array(cfg["weights"], dtype=float)
        layer.biases = np.array(cfg["biases"], dtype=float)
        return layer
