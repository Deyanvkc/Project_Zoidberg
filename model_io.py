from __future__ import annotations

import json
import sys
from pathlib import Path


def _resolve_json_path(path):
    json_path = Path(path)
    if json_path.suffix != ".json":
        json_path = json_path.with_suffix(".json")
    return json_path


def _resolve_session_path(json_path: Path) -> Path:
    return json_path.with_name(f"{json_path.stem}_session.json")


def _layer_type_name(layer):
    layer_name = layer.__class__.__name__
    if layer_name == "FlatterLayer":
        return "FlattenLayer"
    return layer_name


def _backend_from_network(network):
    module_name = network.__class__.__module__
    if module_name.startswith("cnn.numba"):
        return "numba"
    # nn.NeuralNetwork est partagé entre les backends python et numpy :
    # on distingue via le module des couches.
    for layer in getattr(network, "layers", []):
        layer_module = layer.__class__.__module__
        if "np_backend" in layer_module:
            return "numpy"
        if "numba" in layer_module:
            return "numba"
    return "python"


def _load_backend(backend):
    repo_root = Path(__file__).resolve().parent
    cnn_root = repo_root / "cnn"

    if backend == "numba":
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))

        from cnn.numba.nn import NeuralNetwork
        from cnn.numba.convolutional_layer import ConvolutionalLayer
        from cnn.numba.flatten_layer import FlattenLayer
        from cnn.numba.fully_connected_layer import FullyConnectedLayer
        from cnn.numba.helpers import ProblemType
        from cnn.numba.pooling_layer import PoolingLayer
        from cnn.numba.relu_layer import ReLULayer

        return {
            "NeuralNetwork": NeuralNetwork,
            "ConvolutionalLayer": ConvolutionalLayer,
            "FlattenLayer": FlattenLayer,
            "FullyConnectedLayer": FullyConnectedLayer,
            "ProblemType": ProblemType,
            "PoolingLayer": PoolingLayer,
            "ReLULayer": ReLULayer,
            "name": "numba",
        }

    if backend == "numpy":
        if str(cnn_root) not in sys.path:
            sys.path.insert(0, str(cnn_root))

        from nn import NeuralNetwork
        from core.helpers import ProblemType
        from np_backend.layers import (
            ConvolutionalLayer, FlattenLayer, FullyConnectedLayer,
            PoolingLayer, ReLULayer,
        )
        return {
            "NeuralNetwork": NeuralNetwork,
            "ConvolutionalLayer": ConvolutionalLayer,
            "FlattenLayer": FlattenLayer,
            "FullyConnectedLayer": FullyConnectedLayer,
            "ProblemType": ProblemType,
            "PoolingLayer": PoolingLayer,
            "ReLULayer": ReLULayer,
            "name": "numpy",
        }

    if backend == "python":
        if str(cnn_root) not in sys.path:
            sys.path.insert(0, str(cnn_root))

        from nn import NeuralNetwork
        from core.convolutional_layer import ConvolutionalLayer
        from core.flatten_layer import FlattenLayer
        from core.fully_connected_layer import FullyConnectedLayer
        from core.helpers import ProblemType
        from core.pooling_layer import PoolingLayer
        from core.relu_layer import ReLULayer

        return {
            "NeuralNetwork": NeuralNetwork,
            "ConvolutionalLayer": ConvolutionalLayer,
            "FlattenLayer": FlattenLayer,
            "FullyConnectedLayer": FullyConnectedLayer,
            "ProblemType": ProblemType,
            "PoolingLayer": PoolingLayer,
            "ReLULayer": ReLULayer,
            "name": "python",
        }

    raise ValueError(f"Unsupported backend: {backend}")


def save_model(network, path):
    json_path = _resolve_json_path(path)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    backend = _backend_from_network(network)
    layers_payload = []

    for layer in network.layers:
        layer_type = _layer_type_name(layer)
        if not hasattr(layer, "get_config"):
            raise ValueError(
                f"Layer '{layer_type}' does not implement get_config(). "
                "Add get_config() / from_config() to make it serialisable."
            )
        layer_payload = {"type": layer_type}
        layer_payload.update(layer.get_config())
        layers_payload.append(layer_payload)

    problem_type = network.helpers.problem_type
    if hasattr(problem_type, "value"):
        problem_type = problem_type.value

    payload = {
        "format_version": 2,
        "backend": backend,
        "problem_type": problem_type,
        "layers": layers_payload,
    }

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file)

    return json_path


def load_model(path, backend=None, use_numba=None):
    json_path = _resolve_json_path(path)

    with json_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    saved_backend = payload["backend"]
    selected_backend = backend if backend is not None else saved_backend
    if use_numba is not None:
        selected_backend = "numba" if use_numba else "python"

    backend_module = _load_backend(selected_backend)
    NeuralNetwork = backend_module["NeuralNetwork"]
    ProblemType = backend_module["ProblemType"]

    # Build a registry of all known layer classes from the loaded backend.
    # To support a new layer type, just add it to the backend module and
    # implement get_config / from_config — no changes needed here.
    layer_registry: dict = {
        name: backend_module[name]
        for name in ("ConvolutionalLayer", "PoolingLayer", "FlattenLayer",
                     "FullyConnectedLayer", "ReLULayer")
        if name in backend_module
    }

    layers = []
    for layer_payload in payload["layers"]:
        layer_type = layer_payload["type"]
        cls = layer_registry.get(layer_type)
        if cls is None:
            raise ValueError(
                f"Unknown layer type '{layer_type}'. "
                "Register it in the backend module and implement from_config()."
            )
        if not hasattr(cls, "from_config"):
            raise ValueError(
                f"Layer class '{layer_type}' does not implement from_config(). "
                "Add get_config() / from_config() to make it deserialisable."
            )
        cfg = {k: v for k, v in layer_payload.items() if k != "type"}
        layers.append(cls.from_config(cfg))

    problem_type = ProblemType(payload["problem_type"])
    return NeuralNetwork(layers=layers, problem_type=problem_type)


def save_training_state(network, path, *, training_meta: dict | None = None):
    """Save model weights **and** training session metadata.

    The file written is ``<path>_session.json`` next to the regular model
    checkpoint.  ``training_meta`` is an arbitrary dict that the caller can
    fill with whatever it needs to resume later (completed epochs, step
    within an epoch, lr, loss history, dataset config, …).
    """
    # First save the regular model checkpoint
    model_path = save_model(network, path)

    # Then write the session sidecar
    session_path = _resolve_session_path(model_path)
    payload = {
        "model_path": str(model_path),
        "training_meta": training_meta or {},
    }
    with session_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f)
    return model_path, session_path


def load_training_state(path, backend=None):
    """Load model + training session metadata written by ``save_training_state``.

    Returns ``(network, training_meta_dict)``.  If no session file is found,
    ``training_meta`` is an empty dict.
    """
    json_path = _resolve_json_path(path)
    network = load_model(json_path, backend=backend)

    session_path = _resolve_session_path(json_path)
    training_meta: dict = {}
    if session_path.exists():
        with session_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        training_meta = payload.get("training_meta", {})

    return network, training_meta
