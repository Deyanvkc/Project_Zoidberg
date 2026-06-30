from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import train_mnist
from model_io import load_model
from src.dataset.loader import PneumoniaDataset


SUPPORTED_BACKENDS = {"auto", "python", "numpy", "numba"}

_MODEL_STATE = {
    "network": None,
    "model_path": None,
    "backend": None,
}


def normalize_model_path(model_path: str) -> str:
    raw_path = str(model_path).strip() if model_path is not None else ""
    if not raw_path:
        raise ValueError("Model base path is empty.")
    return str(Path(raw_path).with_suffix(".json"))


def backend_from_network(network) -> str:
    module_name = network.__class__.__module__
    if module_name.startswith("cnn.numba"):
        return "numba"
    # NeuralNetwork est partagé entre python et numpy : on regarde les couches.
    for layer in getattr(network, "layers", []):
        layer_module = layer.__class__.__module__
        if "np_backend" in layer_module:
            return "numpy"
        if "numba" in layer_module:
            return "numba"
    return "python"


def clear_model_cache() -> None:
    _MODEL_STATE["network"] = None
    _MODEL_STATE["model_path"] = None
    _MODEL_STATE["backend"] = None


def set_model_cache(network, model_path: str, backend: str) -> None:
    _MODEL_STATE["network"] = network
    _MODEL_STATE["model_path"] = str(Path(model_path).with_suffix(".json"))
    _MODEL_STATE["backend"] = backend


def load_or_reuse_model(model_path: str, backend_choice: str, *, force_reload: bool = False):
    if backend_choice not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unsupported backend choice '{backend_choice}'. "
            f"Expected one of {sorted(SUPPORTED_BACKENDS)}."
        )

    normalized = normalize_model_path(model_path)
    if not Path(normalized).exists():
        raise FileNotFoundError(f"Model checkpoint not found: {normalized}")

    if (
        not force_reload
        and _MODEL_STATE["network"] is not None
        and _MODEL_STATE["model_path"] == normalized
        and (backend_choice == "auto" or _MODEL_STATE["backend"] == backend_choice)
    ):
        return _MODEL_STATE["network"], _MODEL_STATE["backend"]

    backend_arg = None if backend_choice == "auto" else backend_choice
    network = load_model(normalized, backend=backend_arg)
    selected_backend = backend_from_network(network)
    set_model_cache(network, normalized, selected_backend)
    return network, selected_backend


def _training_meta_for_model(model_path: str) -> dict:
    normalized = Path(normalize_model_path(model_path))
    session_path = normalized.with_name(f"{normalized.stem}_session.json")
    if not session_path.exists():
        return {}
    try:
        with session_path.open(encoding="utf-8") as f:
            payload = json.load(f)
        return payload.get("training_meta", {}) if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _label_names_for_mode(label_mode: str, n_classes: int) -> list[str]:
    if label_mode == "normal_virus":
        names = ["NORMAL", "VIRUS"]
    elif label_mode == "normal_bacteria":
        names = ["NORMAL", "BACTERIA"]
    elif label_mode == "subtype":
        names = ["VIRUS", "BACTERIA"]
    elif label_mode == "trinary":
        names = ["NORMAL", "VIRUS", "BACTERIA"]
    else:
        names = ["NORMAL", "PNEUMONIA"]
    return names if len(names) == n_classes else [str(i) for i in range(n_classes)]


def _decision_threshold_from_meta(
    training_meta: dict,
    enabled: bool | None,
    threshold: float | None,
) -> tuple[bool, float]:
    meta_enabled = bool(training_meta.get("cnn_decision_threshold_enabled", False))
    meta_threshold = training_meta.get("cnn_decision_threshold", 0.5)
    use_threshold = meta_enabled if enabled is None else bool(enabled)
    try:
        value = float(meta_threshold if threshold is None else threshold)
    except (TypeError, ValueError):
        value = 0.5
    return use_threshold, max(0.0, min(1.0, value))


def _predict_class_from_probabilities(probabilities, n_classes: int, threshold_enabled: bool, threshold: float) -> int:
    if n_classes == 2 and threshold_enabled:
        positive = float(probabilities[1] if len(probabilities) > 1 else probabilities[0])
        return 1 if positive >= threshold else 0
    return int(np.argmax(probabilities))


def load_mnist_test_subset(test_limit: int | None):
    data_dir = REPO_ROOT / "data" / "mnist"
    test_images_path = train_mnist.resolve_mnist_path(
        data_dir, "t10k-images.idx3-ubyte", "t10k-images-idx3-ubyte"
    )
    test_labels_path = train_mnist.resolve_mnist_path(
        data_dir, "t10k-labels.idx1-ubyte", "t10k-labels-idx1-ubyte"
    )

    test_images, rows, cols = train_mnist.read_idx_images(test_images_path)
    test_labels = train_mnist.read_idx_labels(test_labels_path)
    test_dataset, _, test_raw_labels = train_mnist.build_subset(
        test_images, test_labels, rows, cols, test_limit
    )
    return test_dataset, test_raw_labels


def _resolve_pneumonia_root(split: str) -> Path:
    for name in ("chest_Xray", "chest_xray"):
        candidate = REPO_ROOT / "data" / name / split
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Pneumonia dataset split not found: data/chest_Xray/{split}"
    )


def load_pneumonia_test_subset(test_limit: int | None, image_size: int, label_mode: str = "binary"):
    ds = PneumoniaDataset(
        root=_resolve_pneumonia_root("test"),
        image_size=image_size,
        output_format="tensor3d",
        n_classes=3 if label_mode == "trinary" else 2,
        label_mode=label_mode,
        subset="pneumonia_only" if label_mode == "subtype" else "all",
        augmentations=[],
        balance_strategy=None,
        seed=42,
        verbose=False,
    )
    X, y = ds.load()
    if test_limit is not None and test_limit < len(X):
        import random
        rng = random.Random(42)
        by_class: dict[int, list[int]] = {}
        for idx, label in enumerate(y):
            by_class.setdefault(label, []).append(idx)
        per_class = max(1, test_limit // len(by_class))
        keep: list[int] = []
        for indices in by_class.values():
            shuffled = list(indices)
            rng.shuffle(shuffled)
            keep.extend(shuffled[:per_class])
        rng.shuffle(keep)
        X = [X[i] for i in keep]
        y = [y[i] for i in keep]
    return X, y


def list_checkpoints() -> list[str]:
    ckpt_dir = REPO_ROOT / "checkpoints"
    if not ckpt_dir.exists():
        return []
    checkpoints = [
        str(p)
        for p in ckpt_dir.rglob("*.json")
        if not p.name.endswith("_session.json")
    ]
    return sorted(checkpoints)


def evaluate_saved_model(
    model_base_path: str,
    backend_choice: str,
    dataset: str,
    test_limit: int,
    pneumonia_image_size: int,
    decision_threshold_enabled: bool | None,
    decision_threshold: float | None,
    force_reload: bool,
):
    network, backend_used = load_or_reuse_model(
        model_base_path,
        backend_choice,
        force_reload=force_reload,
    )
    training_meta = _training_meta_for_model(model_base_path)
    label_mode = str(training_meta.get("pneumonia_label_mode") or training_meta.get("label_mode") or "binary")
    threshold_enabled, threshold = _decision_threshold_from_meta(
        training_meta, decision_threshold_enabled, decision_threshold
    )
    limit = None if int(test_limit) == 0 else int(test_limit)
    if dataset == "mnist":
        test_dataset, test_labels = load_mnist_test_subset(limit)
        class_names = [str(i) for i in range(10)]
    elif dataset == "pneumonia":
        test_dataset, test_labels = load_pneumonia_test_subset(limit, pneumonia_image_size, label_mode)
        class_names = _label_names_for_mode(label_mode, 3 if label_mode == "trinary" else 2)
    else:
        raise ValueError(f"Unsupported evaluation dataset: {dataset}")

    first_out = network.predict(test_dataset[0]) if test_dataset else [0]
    n_classes = len(first_out) if isinstance(first_out, (list, tuple, np.ndarray)) else 2
    if len(class_names) != n_classes:
        class_names = [str(i) for i in range(n_classes)]

    class_correct = [0] * n_classes
    class_total = [0] * n_classes
    correct_total = 0
    for sample, true_label in zip(test_dataset, test_labels):
        pred = network.predict(sample)
        predicted = _predict_class_from_probabilities(pred, n_classes, threshold_enabled, threshold)
        class_total[true_label] += 1
        if predicted == true_label:
            class_correct[true_label] += 1
            correct_total += 1
    accuracy = (correct_total / len(test_labels)) if test_labels else 0.0

    per_class = []
    for class_id in range(n_classes):
        if class_total[class_id]:
            per_class.append(
                {
                    "digit": class_id,
                    "class_id": class_id,
                    "class_name": class_names[class_id],
                    "correct": class_correct[class_id],
                    "total": class_total[class_id],
                    "accuracy": class_correct[class_id] / class_total[class_id],
                }
            )

    # Metriques etendues via src.metrics — utiles pour la frontend riche
    # (matrice de confusion, F1 macro, etc.)
    try:
        from src.metrics import classification_report
        y_true = list(test_labels)
        y_pred = []
        y_proba = None
        if n_classes == 2:
            y_proba = []
            for sample in test_dataset:
                out = network.predict(sample)
                p1 = float(out[1] if len(out) > 1 else out[0])
                y_proba.append(p1)
                y_pred.append(_predict_class_from_probabilities(out, n_classes, threshold_enabled, threshold))
        else:
            for sample in test_dataset:
                out = network.predict(sample)
                y_pred.append(int(np.argmax(out)))

        report = classification_report(
            y_true, y_pred, y_proba=y_proba, n_classes=n_classes,
            class_names=class_names,
        )
        rich_metrics = {
            "confusion_matrix": report["confusion_matrix"],
            "macro_avg": report["macro_avg"],
            "weighted_avg": report["weighted_avg"],
            "roc_auc": report["roc_auc"],
            "average_precision": report["average_precision"],
            "per_class_metrics": report["per_class"],
        }
    except Exception as exc:  # pragma: no cover — metriques etendues non bloquantes
        rich_metrics = {"error_extended_metrics": str(exc)}

    return {
        "model_path": str(Path(model_base_path).with_suffix(".json")),
        "backend": backend_used,
        "dataset": dataset,
        "samples": len(test_labels),
        "accuracy": accuracy,
        "per_class": per_class,
        "decision_threshold_enabled": bool(threshold_enabled and n_classes == 2),
        "decision_threshold": threshold if n_classes == 2 else None,
        **rich_metrics,
    }


def threshold_curve_for_model(
    model_base_path: str,
    backend_choice: str,
    dataset: str,
    test_limit: int,
    pneumonia_image_size: int,
    steps: int,
    force_reload: bool,
) -> dict:
    if dataset != "pneumonia":
        raise ValueError("L'exploration du seuil est disponible pour les modeles pneumonia binaires.")

    network, backend_used = load_or_reuse_model(
        model_base_path,
        backend_choice,
        force_reload=force_reload,
    )
    training_meta = _training_meta_for_model(model_base_path)
    label_mode = str(training_meta.get("pneumonia_label_mode") or training_meta.get("label_mode") or "binary")
    if label_mode == "trinary":
        raise ValueError("Le seuil est disponible seulement pour une classification binaire.")

    _, current_threshold = _decision_threshold_from_meta(training_meta, None, None)
    ds = PneumoniaDataset(
        root=_resolve_pneumonia_root("test"),
        image_size=pneumonia_image_size,
        output_format="tensor3d",
        n_classes=2,
        label_mode=label_mode,
        subset="pneumonia_only" if label_mode == "subtype" else "all",
        augmentations=[],
        balance_strategy=None,
        cache=False,
        seed=42,
        verbose=False,
    )
    if len(ds) == 0:
        raise ValueError("Aucune image de test disponible pour calculer le seuil.")

    limit = None if int(test_limit) == 0 else int(test_limit)
    indices = list(range(len(ds)))
    if limit is not None and limit < len(indices):
        import random
        rng = random.Random(42)
        by_class: dict[int, list[int]] = {}
        for idx, (_, label) in enumerate(ds._file_index):
            by_class.setdefault(label, []).append(idx)
        per_class = max(1, limit // max(1, len(by_class)))
        indices = []
        for class_indices in by_class.values():
            shuffled = list(class_indices)
            rng.shuffle(shuffled)
            indices.extend(shuffled[:per_class])
        rng.shuffle(indices)

    class_names = _label_names_for_mode(label_mode, 2)
    positive_scores: list[float] = []
    test_labels: list[int] = []
    for idx in indices:
        sample, true_label = ds[idx]
        out = network.predict(sample)
        if not isinstance(out, (list, tuple, np.ndarray)):
            out = [float(out)]
        if len(out) != 2:
            raise ValueError("Le seuil est disponible seulement pour les modeles a deux classes.")
        positive_scores.append(float(out[1] if len(out) > 1 else out[0]))
        test_labels.append(int(true_label))

    point_count = max(2, int(steps))
    points: list[dict] = []
    for idx in range(point_count):
        threshold = idx / (point_count - 1)
        tp = fp = tn = fn = 0
        correct = 0
        predicted_positive = 0
        for score, true_label in zip(positive_scores, test_labels):
            predicted = 1 if score >= threshold else 0
            predicted_positive += 1 if predicted == 1 else 0
            if predicted == true_label:
                correct += 1
            if true_label == 1 and predicted == 1:
                tp += 1
            elif true_label == 0 and predicted == 1:
                fp += 1
            elif true_label == 0 and predicted == 0:
                tn += 1
            elif true_label == 1 and predicted == 0:
                fn += 1
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        points.append({
            "threshold": round(threshold, 4),
            "accuracy": correct / len(test_labels),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "true_positive": tp,
            "false_positive": fp,
            "true_negative": tn,
            "false_negative": fn,
            "predicted_positive": predicted_positive,
        })

    return {
        "model_path": str(Path(model_base_path).with_suffix(".json")),
        "backend": backend_used,
        "dataset": dataset,
        "label_mode": label_mode,
        "positive_class_name": class_names[1] if len(class_names) > 1 else "positive",
        "samples": len(test_labels),
        "current_threshold": current_threshold,
        "points": points,
    }


def _extract_image_array(image_data: str) -> np.ndarray:
    payload = image_data.strip()
    if payload.startswith("data:"):
        try:
            payload = payload.split(",", 1)[1]
        except IndexError as exc:
            raise ValueError("Invalid data URL payload.") from exc

    try:
        raw = base64.b64decode(payload, validate=True)
    except Exception as exc:  # pragma: no cover - detailed decode errors vary
        raise ValueError("Image payload is not valid base64.") from exc

    with Image.open(io.BytesIO(raw)) as image:
        grayscale = image.convert("L")
        arr = np.asarray(grayscale, dtype=np.float32)
    return arr


def _encode_preprocessed_preview(arr_28x28: np.ndarray) -> str:
    preview = Image.fromarray((arr_28x28 * 255.0).astype(np.uint8), mode="L")
    preview = preview.resize((280, 280), Image.Resampling.NEAREST)
    buffer = io.BytesIO()
    preview.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _encode_grayscale_preview(arr: np.ndarray, size: int = 280) -> str:
    preview = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
    preview = preview.resize((size, size), Image.Resampling.BILINEAR)
    buffer = io.BytesIO()
    preview.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def preprocess_image_payload(image_data: str):
    image = _extract_image_array(image_data)

    if image.max() > 1.0:
        image /= 255.0

    if float(image.max() - image.min()) < 0.02:
        raise ValueError("Canvas appears empty. Draw a digit before predicting.")

    # MNIST is white digit on black background.
    if image.mean() > 0.5:
        image = 1.0 - image

    image = np.clip(image, 0.0, 1.0)
    pil_image = Image.fromarray((image * 255.0).astype(np.uint8), mode="L")
    pil_image = pil_image.resize((28, 28), Image.Resampling.BILINEAR)
    arr = np.asarray(pil_image, dtype=np.float32) / 255.0
    return [arr.tolist()], arr


def preprocess_pneumonia_payload(image_data: str, image_size: int):
    image = _extract_image_array(image_data)
    if image.max() > 1.0:
        image /= 255.0
    image = np.clip(image, 0.0, 1.0)
    pil_image = Image.fromarray((image * 255.0).astype(np.uint8), mode="L")
    pil_image = pil_image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(pil_image, dtype=np.float32) / 255.0
    return [arr.tolist()], arr


def get_network_info(
    model_base_path: str,
    backend_choice: str,
    force_reload: bool,
) -> dict:
    """Return architecture description + conv filter weights for the CNN visualizer."""
    network, backend_used = load_or_reuse_model(
        model_base_path,
        backend_choice,
        force_reload=force_reload,
    )

    layers: list[dict] = []
    for layer in network.layers:
        layer_type = layer.__class__.__name__
        info: dict = {"type": layer_type}

        if layer_type == "ConvolutionalLayer":
            # layer.filters shape: (nb_filters, input_depth, filter_size, filter_size)
            raw = layer.filters
            nb_f = int(layer.nb_filters)
            in_d = int(layer.input_depth)
            f_sz = int(layer.filter_size)
            info["nb_filters"] = nb_f
            info["filter_size"] = f_sz
            info["input_depth"] = in_d

            normalized_filters: list[list[list[float]]] = []
            for fi in range(nb_f):
                for di in range(in_d):
                    kernel = raw[fi][di]  # 2D: filter_size x filter_size
                    flat = [float(v) for row in kernel for v in row]
                    mn, mx = min(flat), max(flat)
                    rng = mx - mn if mx != mn else 1.0
                    norm_kernel = [
                        [(float(v) - mn) / rng for v in row]
                        for row in kernel
                    ]
                    normalized_filters.append(norm_kernel)
            info["filters"] = normalized_filters

        elif layer_type == "FullyConnectedLayer":
            info["input_size"] = int(layer.input_size)
            info["output_size"] = int(layer.output_size)

        elif layer_type == "PoolingLayer":
            info["pool_size"] = int(layer.pool_size)
            info["stride"] = int(layer.stride)
            if hasattr(layer, "pooling_mode"):
                info["pooling_mode"] = str(layer.pooling_mode)

        layers.append(info)

    return {"backend": backend_used, "layers": layers}


def predict_drawn_digit(
    model_base_path: str,
    backend_choice: str,
    dataset: str,
    image_data: str,
    top_k: int,
    pneumonia_image_size: int,
    decision_threshold_enabled: bool | None,
    decision_threshold: float | None,
    force_reload: bool,
):
    network, backend_used = load_or_reuse_model(
        model_base_path,
        backend_choice,
        force_reload=force_reload,
    )
    training_meta = _training_meta_for_model(model_base_path)
    label_mode = str(training_meta.get("pneumonia_label_mode") or training_meta.get("label_mode") or "binary")
    threshold_enabled, threshold = _decision_threshold_from_meta(
        training_meta, decision_threshold_enabled, decision_threshold
    )
    if dataset == "mnist":
        cnn_tensor, normalized_input = preprocess_image_payload(image_data)
        class_names = [str(i) for i in range(10)]
        preview = _encode_preprocessed_preview(normalized_input)
    elif dataset == "pneumonia":
        cnn_tensor, normalized_input = preprocess_pneumonia_payload(image_data, pneumonia_image_size)
        class_names = _label_names_for_mode(label_mode, 3 if label_mode == "trinary" else 2)
        preview = _encode_grayscale_preview(normalized_input)
    else:
        raise ValueError(f"Unsupported prediction dataset: {dataset}")

    probabilities = network.predict(cnn_tensor)

    if not isinstance(probabilities, (list, tuple, np.ndarray)):
        probabilities = [float(probabilities)]
    probabilities = [float(v) for v in probabilities]
    if len(class_names) != len(probabilities):
        class_names = [str(i) for i in range(len(probabilities))]

    predicted_class_id = _predict_class_from_probabilities(
        probabilities, len(probabilities), threshold_enabled, threshold
    )
    top_k = max(1, min(int(top_k), len(probabilities)))
    ranking = sorted(enumerate(probabilities), key=lambda x: x[1], reverse=True)[:top_k]

    return {
        "backend": backend_used,
        "dataset": dataset,
        "predicted_digit": predicted_class_id,
        "predicted_class_id": predicted_class_id,
        "predicted_class_name": class_names[predicted_class_id],
        "top_k": [
            {
                "digit": class_id,
                "class_id": class_id,
                "class_name": class_names[class_id],
                "score": score,
            }
            for class_id, score in ranking
        ],
        "probabilities": probabilities,
        "preprocessed_image_data": preview,
        "decision_threshold_enabled": bool(threshold_enabled and len(probabilities) == 2),
        "decision_threshold": threshold if len(probabilities) == 2 else None,
    }
