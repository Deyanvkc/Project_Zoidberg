import json
import sys
from pathlib import Path


def _resolve_base_path(path):
    base_path = Path(path)
    if base_path.suffix in {".json", ".npz"}:
        base_path = base_path.with_suffix("")
    return base_path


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


def _to_numpy_array(values, np_module):
    return np_module.asarray(values, dtype=np_module.float32)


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
    import numpy as np

    base_path = _resolve_base_path(path)
    metadata_path = base_path.with_suffix(".json")
    weights_path = base_path.with_suffix(".npz")
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    backend = _backend_from_network(network)
    layers_metadata = []
    weights_data = {}

    for layer_index, layer in enumerate(network.layers):
        layer_type = _layer_type_name(layer)
        layer_key = f"layer_{layer_index}"
        layer_metadata = {"type": layer_type}

        if layer_type == "ConvolutionalLayer":
            layer_metadata.update(
                {
                    "nb_filters": layer.nb_filters,
                    "filter_size": layer.filter_size,
                    "input_depth": layer.input_depth,
                }
            )
            weights_data[f"{layer_key}_filters"] = _to_numpy_array(layer.filters, np)
            weights_data[f"{layer_key}_biases"] = _to_numpy_array(layer.biases, np)
        elif layer_type == "FullyConnectedLayer":
            layer_metadata.update(
                {
                    "input_size": layer.input_size,
                    "output_size": layer.output_size,
                }
            )
            weights_data[f"{layer_key}_weights"] = _to_numpy_array(layer.weights, np)
            weights_data[f"{layer_key}_biases"] = _to_numpy_array(layer.biases, np)
        elif layer_type == "PoolingLayer":
            layer_metadata.update(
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

        layers_metadata.append(layer_metadata)

    problem_type = network.helpers.problem_type
    if hasattr(problem_type, "value"):
        problem_type = problem_type.value

    metadata = {
        "format_version": 1,
        "backend": backend,
        "problem_type": problem_type,
        "layers": layers_metadata,
    }

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    np.savez(weights_path, **weights_data)

    return metadata_path, weights_path


def load_model(path, backend=None, use_numba=None):
    import numpy as np

    base_path = _resolve_base_path(path)
    metadata_path = base_path.with_suffix(".json")
    weights_path = base_path.with_suffix(".npz")

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    saved_backend = metadata["backend"]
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

    layers = []
    with np.load(weights_path, allow_pickle=False) as arrays:
        for layer_index, layer_metadata in enumerate(metadata["layers"]):
            layer_type = layer_metadata["type"]
            layer_key = f"layer_{layer_index}"

            if layer_type == "ConvolutionalLayer":
                layer = ConvolutionalLayer(
                    nb_filters=layer_metadata["nb_filters"],
                    filter_size=layer_metadata["filter_size"],
                    input_depth=layer_metadata["input_depth"],
                )
                filters = arrays[f"{layer_key}_filters"]
                biases = arrays[f"{layer_key}_biases"]
                if selected_backend == "python":
                    layer.filters = filters.tolist()
                    layer.biases = biases.tolist()
                else:
                    layer.filters = filters.astype(np.float32, copy=True)
                    layer.biases = biases.astype(np.float32, copy=True)
            elif layer_type == "FullyConnectedLayer":
                layer = FullyConnectedLayer(
                    input_size=layer_metadata["input_size"],
                    output_size=layer_metadata["output_size"],
                )
                weights = arrays[f"{layer_key}_weights"]
                biases = arrays[f"{layer_key}_biases"]
                if selected_backend == "python":
                    layer.weights = weights.tolist()
                    layer.biases = biases.tolist()
                else:
                    layer.weights = weights.astype(np.float32, copy=True)
                    layer.biases = biases.astype(np.float32, copy=True)
            elif layer_type == "PoolingLayer":
                layer = PoolingLayer(
                    pool_size=layer_metadata["pool_size"],
                    stride=layer_metadata["stride"],
                    pooling_mode=layer_metadata["pooling_mode"],
                    padding=layer_metadata["padding"],
                )
            elif layer_type == "FlattenLayer":
                layer = FlattenLayer()
            elif layer_type == "ReLULayer":
                layer = ReLULayer()
            else:
                raise ValueError(f"Unsupported layer type for loading: {layer_type}")

            layers.append(layer)

    problem_type = ProblemType(metadata["problem_type"])
    return NeuralNetwork(layers=layers, problem_type=problem_type)
