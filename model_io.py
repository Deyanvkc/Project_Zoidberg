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
        layer_payload = {"type": layer_type}

        if layer_type == "ConvolutionalLayer":
            layer_payload.update(
                {
                    "nb_filters": layer.nb_filters,
                    "filter_size": layer.filter_size,
                    "input_depth": layer.input_depth,
                    "filters": layer.filters.tolist() if hasattr(layer.filters, "tolist") else layer.filters,
                    "biases": layer.biases.tolist() if hasattr(layer.biases, "tolist") else layer.biases,
                }
            )
        elif layer_type == "FullyConnectedLayer":
            layer_payload.update(
                {
                    "input_size": layer.input_size,
                    "output_size": layer.output_size,
                    "weights": layer.weights.tolist() if hasattr(layer.weights, "tolist") else layer.weights,
                    "biases": layer.biases.tolist() if hasattr(layer.biases, "tolist") else layer.biases,
                }
            )
        elif layer_type == "PoolingLayer":
            layer_payload.update(
                {
                    "pool_size": layer.pool_size,
                    "stride": layer.stride,
                    "pooling_mode": layer.pooling_mode,
                    "padding": bool(layer.padding),
                }
            )
        elif layer_type in {"FlattenLayer", "ReLULayer"}:
            pass
        else:
            raise ValueError(f"Unsupported layer type for saving: {layer_type}")

        layers_payload.append(layer_payload)

    problem_type = network.helpers.problem_type
    if hasattr(problem_type, "value"):
        problem_type = problem_type.value

    payload = {
        "format_version": 1,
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
    ConvolutionalLayer = backend_module["ConvolutionalLayer"]
    PoolingLayer = backend_module["PoolingLayer"]
    FlattenLayer = backend_module["FlattenLayer"]
    FullyConnectedLayer = backend_module["FullyConnectedLayer"]
    ReLULayer = backend_module["ReLULayer"]
    ProblemType = backend_module["ProblemType"]

    np = None
    if selected_backend == "numba":
        import numpy as np

    layers = []
    for layer_payload in payload["layers"]:
        layer_type = layer_payload["type"]

        if layer_type == "ConvolutionalLayer":
            layer = ConvolutionalLayer(
                nb_filters=layer_payload["nb_filters"],
                filter_size=layer_payload["filter_size"],
                input_depth=layer_payload["input_depth"],
            )
            if selected_backend == "python":
                layer.filters = layer_payload["filters"]
                layer.biases = layer_payload["biases"]
            else:
                layer.filters = np.asarray(layer_payload["filters"], dtype=np.float32)
                layer.biases = np.asarray(layer_payload["biases"], dtype=np.float32)
        elif layer_type == "FullyConnectedLayer":
            layer = FullyConnectedLayer(
                input_size=layer_payload["input_size"],
                output_size=layer_payload["output_size"],
            )
            if selected_backend == "python":
                layer.weights = layer_payload["weights"]
                layer.biases = layer_payload["biases"]
            else:
                layer.weights = np.asarray(layer_payload["weights"], dtype=np.float32)
                layer.biases = np.asarray(layer_payload["biases"], dtype=np.float32)
        elif layer_type == "PoolingLayer":
            layer = PoolingLayer(
                pool_size=layer_payload["pool_size"],
                stride=layer_payload["stride"],
                pooling_mode=layer_payload["pooling_mode"],
                padding=layer_payload["padding"],
            )
        elif layer_type == "FlattenLayer":
            layer = FlattenLayer()
        elif layer_type == "ReLULayer":
            layer = ReLULayer()
        else:
            raise ValueError(f"Unsupported layer type for loading: {layer_type}")

        layers.append(layer)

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
