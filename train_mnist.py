
# fix padding calculations that return an error :
#   input_data = layer.forward(input_data)
#                  ^^^^^^^^^^^^^^^^^^^^^^^^^
#   File "/home/tera/dev/school/T-DEV-810-NCY_2/cnn/core/convolutional_layer.py", line 31, in forward
#     dot_product = self.filters[filter_index][layer_index][h_row][f_col] * input_data[layer_index][row_index + h_row][column_index + f_col]
#                   ~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^

import random
import struct
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
CNN_ROOT = REPO_ROOT / "cnn"


def load_backend(use_numba=False, backend=None):
    # Backend numpy vectorisé : mêmes nn/helpers que le python pur, couches numpy.
    if backend == "numpy":
        if str(CNN_ROOT) not in sys.path:
            sys.path.insert(0, str(CNN_ROOT))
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

    if use_numba or backend == "numba":
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))

        try:
            from cnn.numba.nn import NeuralNetwork
            from cnn.numba.convolutional_layer import ConvolutionalLayer
            from cnn.numba.flatten_layer import FlattenLayer
            from cnn.numba.fully_connected_layer import FullyConnectedLayer
            from cnn.numba.helpers import ProblemType
            from cnn.numba.pooling_layer import PoolingLayer
            from cnn.numba.relu_layer import ReLULayer
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Numba backend requested but dependencies are missing. "
                "Install numba (and a CUDA-ready environment) before setting use_numba=True."
            ) from exc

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

    if str(CNN_ROOT) not in sys.path:
        sys.path.insert(0, str(CNN_ROOT))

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


def read_idx_labels(filepath):
    with open(filepath, "rb") as file:
        magic, size = struct.unpack(">II", file.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid labels magic number: {magic}")
        labels = list(file.read(size))
    return labels


def read_idx_images(filepath):
    with open(filepath, "rb") as file:
        magic, size, rows, cols = struct.unpack(">IIII", file.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid images magic number: {magic}")
        image_bytes = file.read(size * rows * cols)

    images = []
    image_size = rows * cols
    for image_index in range(size):
        start = image_index * image_size
        end = start + image_size
        images.append(image_bytes[start:end])

    return images, rows, cols


def to_cnn_tensor(flat_image_bytes, rows, cols):
    channel = []
    index = 0
    for _ in range(rows):
        row = []
        for _ in range(cols):
            row.append(flat_image_bytes[index] / 255.0)
            index += 1
        channel.append(row)
    return [channel]


def one_hot(label, class_count=10):
    vector = [0.0] * class_count
    vector[label] = 1.0
    return vector


def normalize_limit(limit, name):
    if limit is None:
        return None
    value = int(limit)
    if value < 0:
        raise ValueError(f"{name} must be >= 0 or None, got {limit}")
    return value


def build_subset(images, labels, rows, cols, limit):
    """Return a shuffled tensor dataset from the raw MNIST arrays.

    When ``limit`` is not None the returned pool is capped at ``limit`` samples.
    The shuffle happens here so every call to ``build_subset`` produces a
    different ordering; callers that want per-epoch re-sampling should call
    ``build_subset`` again each epoch (or pass the full pool to ``nn.train``
    with ``epoch_limit`` so the network handles re-sampling internally).
    """
    indices = list(range(len(labels)))
    random.shuffle(indices)
    # Keep the full shuffled pool up to limit; nn.train slices per epoch
    if limit is not None:
        indices = indices[:limit]

    dataset = []
    targets = []
    raw_labels = []
    for idx in indices:
        dataset.append(to_cnn_tensor(images[idx], rows, cols))
        targets.append(one_hot(labels[idx], 10))
        raw_labels.append(labels[idx])

    return dataset, targets, raw_labels


def compute_fc_input_size(input_shape, conv_pool_specs):
    """Trace spatial dimensions through conv/pool layers to derive the FC input size.

    Args:
        input_shape: (depth, height, width) of the raw input, e.g. (1, 28, 28).
        conv_pool_specs: list of dicts, each with a "type" key:
            {"type": "conv", "filter_size": int}  — valid conv, no padding
            {"type": "pool", "stride": int}        — floor-division pooling

    Returns:
        int — flattened size (depth * height * width) after all listed layers.

    Raises:
        ValueError if any spatial dimension drops to 0 or below.
    """
    d, h, w = input_shape
    for spec in conv_pool_specs:
        if spec["type"] == "conv":
            f = spec["filter_size"]
            d = spec["nb_filters"]
            h = h - f + 1
            w = w - f + 1
        elif spec["type"] == "pool":
            s = spec["stride"]
            h = h // s
            w = w // s
        if h <= 0 or w <= 0:
            raise ValueError(
                f"Spatial dimensions collapsed to ({h}, {w}) after spec {spec}. "
                "Reduce filter sizes or pooling strides."
            )
    return d * h * w


def build_network(backend):
    ConvolutionalLayer = backend["ConvolutionalLayer"]
    PoolingLayer = backend["PoolingLayer"]
    FlattenLayer = backend["FlattenLayer"]
    FullyConnectedLayer = backend["FullyConnectedLayer"]
    ReLULayer = backend["ReLULayer"]
    NeuralNetwork = backend["NeuralNetwork"]
    ProblemType = backend["ProblemType"]

    # Describe only the conv/pool stack — no manual size arithmetic needed.
    # compute_fc_input_size() derives the flattened size automatically.
    conv_pool_specs = [
        {"type": "conv", "nb_filters": 16,  "filter_size": 5},   # (1,28,28)  -> (8,26,26)
        {"type": "pool", "stride": 2},                           # (8,26,26)  -> (8,13,13)
        {"type": "conv", "nb_filters": 32, "filter_size": 3},   # (8,13,13)  -> (32,11,11)
        {"type": "pool", "stride": 2},                           # (32,11,11)   -> (32,5,5)
    ]

    fc_input_size = compute_fc_input_size((1, 28, 28), conv_pool_specs)  # -> 512

    layers = [
        ConvolutionalLayer(nb_filters=16,  filter_size=5, input_depth=1),
        ReLULayer(),
        PoolingLayer(pool_size=2, stride=2, pooling_mode="max", padding=False),

        ConvolutionalLayer(nb_filters=32, filter_size=3, input_depth=16),
        ReLULayer(),
        PoolingLayer(pool_size=2, stride=2, pooling_mode="max", padding=False),

        FlattenLayer(),
        FullyConnectedLayer(input_size=fc_input_size, output_size=128),
        ReLULayer(),
        FullyConnectedLayer(input_size=128, output_size=10),
    ]

    return NeuralNetwork(layers=layers, problem_type=ProblemType.MULTI_CLASS)


def argmax(values):
    best_index = 0
    best_value = values[0]
    for index in range(1, len(values)):
        if values[index] > best_value:
            best_value = values[index]
            best_index = index
    return best_index


def evaluate_accuracy(network, dataset, labels):
    if len(labels) == 0:
        return 0.0

    correct = 0
    for sample, true_label in zip(dataset, labels):
        prediction = network.predict(sample)
        predicted_label = argmax(prediction)
        if predicted_label == true_label:
            correct += 1
    return correct / len(labels)


def resolve_mnist_path(data_dir, preferred_name, legacy_name):
    preferred = data_dir / preferred_name
    if preferred.exists():
        return preferred

    legacy = data_dir / legacy_name
    if legacy.exists():
        return legacy

    raise FileNotFoundError(f"Missing MNIST file. Checked: {preferred} and {legacy}")


def train_mnist(
    epochs,
    learning_rate,
    train_limit,
    test_limit,
    data_dir=REPO_ROOT / "data" / "mnist",
    use_numba=False,
    on_step=None,
):
    epochs = int(epochs)
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    train_limit = normalize_limit(train_limit, "train_limit")
    test_limit = normalize_limit(test_limit, "test_limit")

    backend = load_backend(use_numba=use_numba)

    train_images_path = resolve_mnist_path(
        data_dir, "train-images.idx3-ubyte", "train-images-idx3-ubyte"
    )
    train_labels_path = resolve_mnist_path(
        data_dir, "train-labels.idx1-ubyte", "train-labels-idx1-ubyte"
    )
    test_images_path = resolve_mnist_path(
        data_dir, "t10k-images.idx3-ubyte", "t10k-images-idx3-ubyte"
    )
    test_labels_path = resolve_mnist_path(
        data_dir, "t10k-labels.idx1-ubyte", "t10k-labels-idx1-ubyte"
    )

    train_images, train_rows, train_cols = read_idx_images(train_images_path)
    train_labels = read_idx_labels(train_labels_path)
    test_images, test_rows, test_cols = read_idx_images(test_images_path)
    test_labels = read_idx_labels(test_labels_path)

    if (train_rows, train_cols) != (28, 28) or (test_rows, test_cols) != (28, 28):
        raise ValueError("This script expects MNIST images to be 28x28.")

    train_dataset, train_targets, _ = build_subset(
        train_images, train_labels, train_rows, train_cols, train_limit
    )
    test_dataset, _, test_raw_labels = build_subset(
        test_images, test_labels, test_rows, test_cols, test_limit
    )

    print(
        f"Backend={backend['name']} | "
        f"Training on {len(train_dataset)} samples | "
        f"Testing on {len(test_dataset)} samples | "
        f"Epochs={epochs} | LR={learning_rate}"
    )

    network = build_network(backend)
    network.train(
        dataset=train_dataset,
        true_labels=train_targets,
        epochs=epochs,
        learning_rate=learning_rate,
        on_step=on_step,
    )

    accuracy = evaluate_accuracy(network, test_dataset, test_raw_labels)
    print(f"Test accuracy: {accuracy * 100:.2f}%")
    return network, accuracy


if __name__ == "__main__":
    DATA_DIR = REPO_ROOT / "data" / "mnist"
    EPOCHS = 20
    LEARNING_RATE = 0.01
    TRAIN_LIMIT = 10000
    TEST_LIMIT = 1000
    SEED = 42
    USE_NUMBA = True

    train_mnist(
        data_dir=DATA_DIR,
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        train_limit=TRAIN_LIMIT,
        test_limit=TEST_LIMIT,
        seed=SEED,
        use_numba=USE_NUMBA,
    )
