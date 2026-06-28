"""Canonical access point for the project CNN backends.

The concrete layer implementations live in the historical ``cnn/`` package for
backward compatibility, while application code imports them through this
module. That keeps path handling and backend selection in one place.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

BackendName = Literal["python", "numpy", "numba"]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CNN_ROOT = _REPO_ROOT / "cnn"


def _ensure_path(path: Path) -> None:
    path_text = str(path)
    if path_text not in sys.path:
        sys.path.insert(0, path_text)


def _remove_path(path: Path) -> None:
    path_text = str(path)
    sys.path[:] = [entry for entry in sys.path if entry != path_text]


def _clear_shadowed_numba() -> None:
    module = sys.modules.get("numba")
    module_file = getattr(module, "__file__", "") if module is not None else ""
    if module_file and str(Path(module_file).resolve()).startswith(str(_CNN_ROOT.resolve())):
        del sys.modules["numba"]


def load_backend(use_numba: bool = False, backend: str | None = None) -> dict:
    """Return the CNN backend classes selected by name or ``use_numba``."""
    return load_backend_by_name(backend or ("numba" if use_numba else "python"))


def load_backend_by_name(name: str) -> dict:
    """Return CNN backend classes for ``python``, ``numpy`` or ``numba``."""
    if name == "numba":
        _remove_path(_CNN_ROOT)
        _clear_shadowed_numba()
        _ensure_path(_REPO_ROOT)

        try:
            from cnn.numba.nn import NeuralNetwork
            from cnn.numba.convolutional_layer import ConvolutionalLayer
            from cnn.numba.flatten_layer import FlattenLayer
            from cnn.numba.fully_connected_layer import FullyConnectedLayer
            from cnn.numba.global_average_pooling_layer import GlobalAveragePoolingLayer
            from cnn.numba.helpers import ProblemType
            from cnn.numba.pooling_layer import PoolingLayer
            from cnn.numba.relu_layer import ReLULayer
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Numba backend requested but dependencies are missing. "
                "Install numba and use a CUDA-ready environment before "
                "setting use_numba=True."
            ) from exc

        return {
            "NeuralNetwork": NeuralNetwork,
            "ConvolutionalLayer": ConvolutionalLayer,
            "FlattenLayer": FlattenLayer,
            "GlobalAveragePoolingLayer": GlobalAveragePoolingLayer,
            "FullyConnectedLayer": FullyConnectedLayer,
            "ProblemType": ProblemType,
            "PoolingLayer": PoolingLayer,
            "ReLULayer": ReLULayer,
            "name": "numba",
        }

    if name == "python":
        _ensure_path(_CNN_ROOT)

        from nn import NeuralNetwork
        from core.convolutional_layer import ConvolutionalLayer
        from core.flatten_layer import FlattenLayer
        from core.fully_connected_layer import FullyConnectedLayer
        from core.global_average_pooling_layer import GlobalAveragePoolingLayer
        from core.helpers import ProblemType
        from core.pooling_layer import PoolingLayer
        from core.relu_layer import ReLULayer

        return {
            "NeuralNetwork": NeuralNetwork,
            "ConvolutionalLayer": ConvolutionalLayer,
            "FlattenLayer": FlattenLayer,
            "GlobalAveragePoolingLayer": GlobalAveragePoolingLayer,
            "FullyConnectedLayer": FullyConnectedLayer,
            "ProblemType": ProblemType,
            "PoolingLayer": PoolingLayer,
            "ReLULayer": ReLULayer,
            "name": "python",
        }

    if name == "numpy":
        _ensure_path(_CNN_ROOT)

        from nn import NeuralNetwork
        from core.helpers import ProblemType
        from np_backend.layers import (
            ConvolutionalLayer,
            FlattenLayer,
            FullyConnectedLayer,
            GlobalAveragePoolingLayer,
            PoolingLayer,
            ReLULayer,
        )

        return {
            "NeuralNetwork": NeuralNetwork,
            "ConvolutionalLayer": ConvolutionalLayer,
            "FlattenLayer": FlattenLayer,
            "GlobalAveragePoolingLayer": GlobalAveragePoolingLayer,
            "FullyConnectedLayer": FullyConnectedLayer,
            "ProblemType": ProblemType,
            "PoolingLayer": PoolingLayer,
            "ReLULayer": ReLULayer,
            "name": "numpy",
        }

    raise ValueError(f"Unsupported CNN backend: {name}")


__all__ = ["BackendName", "load_backend", "load_backend_by_name"]
