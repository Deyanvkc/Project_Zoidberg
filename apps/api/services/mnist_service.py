from __future__ import annotations

import base64
import io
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
    # Anti path-traversal : un chemin fourni par le client ne doit pas sortir du depot
    # (sinon `../../..` permettrait de lire/ecraser un fichier arbitraire).
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = REPO_ROOT / candidate
    resolved = candidate.with_suffix(".json").resolve()
    if resolved != REPO_ROOT and REPO_ROOT not in resolved.parents:
        raise ValueError("Model path must stay inside the repository.")
    return str(resolved)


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


def load_pneumonia_test_subset(test_limit: int | None, image_size: int):
    ds = PneumoniaDataset(
        root=_resolve_pneumonia_root("test"),
        image_size=image_size,
        output_format="tensor3d",
        n_classes=2,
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


def _detect_saved_kind(model_base_path: str):
    """Détecte le type de checkpoint : cascade (dossier) / som / baseline / mlp / cnn.

    Renvoie ``(kind, path)`` où path est le dossier (cascade) ou le .json sinon.
    Garde anti-traversal comme normalize_model_path."""
    import json as _json

    candidate = Path(str(model_base_path).strip())
    if not candidate.is_absolute():
        candidate = REPO_ROOT / candidate
    base_dir = candidate.with_suffix("").resolve()
    if base_dir != REPO_ROOT and REPO_ROOT not in base_dir.parents:
        raise ValueError("Model path must stay inside the repository.")
    if (base_dir / "cascade_meta.json").exists():
        return "cascade", base_dir
    json_path = candidate.with_suffix(".json").resolve()
    if json_path.exists():
        try:
            mt = _json.loads(json_path.read_text(encoding="utf-8")).get("model_type")
        except Exception:
            mt = None
        if mt in ("som", "baseline", "mlp"):
            return str(mt), json_path
    return "cnn", json_path


def _build_eval_response(model_base_path, backend, dataset, y_true, y_pred, class_names, y_proba=None):
    """Construit la réponse d'évaluation (accuracy, per_class, métriques riches)
    à partir de prédictions déjà calculées — partagé par tous les types de modèles."""
    n = len(class_names)
    correct = sum(1 for t, p in zip(y_true, y_pred) if int(t) == int(p))
    accuracy = correct / max(len(y_true), 1)
    class_correct = [0] * n
    class_total = [0] * n
    for t, p in zip(y_true, y_pred):
        ti = int(t)
        if 0 <= ti < n:
            class_total[ti] += 1
            if ti == int(p):
                class_correct[ti] += 1
    per_class = [
        {
            "digit": i, "class_id": i, "class_name": class_names[i],
            "correct": class_correct[i], "total": class_total[i],
            "accuracy": (class_correct[i] / class_total[i]) if class_total[i] else 0.0,
        }
        for i in range(n) if class_total[i]
    ]
    try:
        from src.metrics import classification_report
        report = classification_report(
            list(int(t) for t in y_true), list(int(p) for p in y_pred),
            y_proba=y_proba, n_classes=n, class_names=class_names)
        rich = {
            "confusion_matrix": report["confusion_matrix"],
            "macro_avg": report["macro_avg"], "weighted_avg": report["weighted_avg"],
            "roc_auc": report["roc_auc"], "average_precision": report["average_precision"],
            "per_class_metrics": report["per_class"],
        }
    except Exception as exc:  # pragma: no cover
        rich = {"error_extended_metrics": str(exc)}
    return {
        "model_path": str(model_base_path), "backend": backend, "dataset": dataset,
        "samples": len(y_true), "accuracy": accuracy, "per_class": per_class, **rich,
    }


def _best_eval_device() -> str:
    """GPU si CuPy + une carte CUDA sont présents, sinon CPU."""
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() > 0:
            return "gpu"
    except Exception:
        pass
    return "cpu"


def _fast_stage_proba(stage1_path: str, stage2_path: str, Xb):
    """Charge deux étages CNN en FastConvNet et renvoie (p1, p2, device) en BATCH.

    FastConvNet fait du im2col+GEMM batché (≫ la prédiction par image de
    NeuralNetwork). Essaie le GPU si dispo, repli CPU en cas d'échec CUDA."""
    from cnn.fast_backend import FastConvNet
    devices = ["gpu", "cpu"] if _best_eval_device() == "gpu" else ["cpu"]
    last_exc = None
    for device in devices:
        try:
            s1 = FastConvNet.load(stage1_path, n_classes=2, device=device)
            s2 = FastConvNet.load(stage2_path, n_classes=2, device=device)
            return np.asarray(s1.predict_proba(Xb)), np.asarray(s2.predict_proba(Xb)), device
        except Exception as exc:  # GPU indispo / kernels : on retombe sur CPU
            last_exc = exc
    raise RuntimeError(f"cascade eval — chargement/prédiction des étages échoué : {last_exc}")


def _evaluate_special_model(kind, path, dataset, test_limit, pneumonia_image_size):
    """Évalue les modèles non-CNN (cascade / som / baseline / mlp) sur le test pneumonia."""
    if dataset != "pneumonia":
        raise ValueError(f"Le modèle '{kind}' s'évalue uniquement sur le dataset pneumonia.")
    limit = None if int(test_limit) == 0 else int(test_limit)

    if kind == "cascade":
        import json as _json
        meta = _json.loads((Path(path) / "cascade_meta.json").read_text(encoding="utf-8"))
        data = next((REPO_ROOT / "data" / n for n in ("chest_Xray", "chest_xray")
                     if (REPO_ROOT / "data" / n).exists()), None)
        ds = PneumoniaDataset(root=str(data / "test"), image_size=pneumonia_image_size,
                              output_format="tensor3d", n_classes=3, label_mode="trinary", seed=42)
        # Décode seulement `limit` images (pas tout le split), échantillonnées
        # aléatoirement (le split est ordonné par classe : prendre les N premières
        # ne donnerait que des NORMAL).
        import random as _random
        order = list(range(len(ds)))
        if limit is not None and int(limit) < len(order):
            order = _random.Random(42).sample(order, int(limit))
        X = []
        y: list[int] = []
        for i in order:
            xi, yi = ds[i]
            X.append(xi)
            y.append(int(yi))
        Xb = np.asarray(X, dtype="float32")
        # Étages chargés en FastConvNet -> prédiction BATCHÉE (GPU si dispo).
        # Recompose la distribution 3 classes comme HierarchicalClassifier.predict_proba.
        p1, p2, used_device = _fast_stage_proba(
            str(Path(path) / meta["stages"]["stage1"]),
            str(Path(path) / meta["stages"]["stage2"]), Xb)
        p_pneu = p1[:, 1]
        proba3 = np.stack([p1[:, 0], p_pneu * p2[:, 0], p_pneu * p2[:, 1]], axis=1)
        y_pred = proba3.argmax(axis=1).tolist()
        return _build_eval_response(path, used_device, dataset, y, y_pred,
                                    ["NORMAL", "PNEUMONIA-VIRUS", "PNEUMONIA-BACTERIA"])

    if kind == "som":
        from src.dataset.pca import PCA
        from src.models.som import SelfOrganizingMap
        som = SelfOrganizingMap.load(str(path))
        pca = PCA.load(str(Path(path).with_suffix("")) + "_pca.json")
        img = int(round(len(pca.mean) ** 0.5))  # PCA fut fitté sur image_size² pixels
        test_dataset, test_labels = load_pneumonia_test_subset(limit, img)
        flat = [np.asarray(x).reshape(-1).tolist() for x in test_dataset]
        low = pca.transform(flat)
        y_pred = [som.predict(x) for x in low]
        return _build_eval_response(path, "numpy", dataset, test_labels, y_pred,
                                    ["NORMAL", "PNEUMONIA"])

    # baseline / mlp : reconstruire le wrapper depuis le JSON taggé
    import json as _json

    from .legacy_models import BaselineWrapper, MLPWrapper
    payload = _json.loads(Path(path).read_text(encoding="utf-8"))
    input_size = int(payload["input_size"])
    img = int(round(input_size ** 0.5))
    if kind == "baseline":
        net = BaselineWrapper(input_size=input_size)
        net.model.w = [float(v) for v in payload["w"]]
        net.model.b = float(payload["b"])
    else:
        net = MLPWrapper(input_size=input_size, mlp_hidden_size=int(payload["hidden"]),
                         hidden_activation=payload.get("hidden_activation", "sigmoid"))
        net.model.W1 = [[float(v) for v in row] for row in payload["W1"]]
        net.model.B1 = [float(v) for v in payload["B1"]]
        net.model.W2 = [float(v) for v in payload["W2"]]
        net.model.B2 = float(payload["B2"])
    test_dataset, test_labels = load_pneumonia_test_subset(limit, img)
    y_proba = [float(net.predict(x)[0][1]) for x in test_dataset]
    y_pred = [1 if p >= 0.5 else 0 for p in y_proba]
    return _build_eval_response(path, "numpy", dataset, test_labels, y_pred,
                                ["NORMAL", "PNEUMONIA"], y_proba=y_proba)


def evaluate_saved_model(
    model_base_path: str,
    backend_choice: str,
    dataset: str,
    test_limit: int,
    pneumonia_image_size: int,
    force_reload: bool,
):
    kind, path = _detect_saved_kind(model_base_path)
    if kind != "cnn":
        return _evaluate_special_model(kind, path, dataset, test_limit, pneumonia_image_size)

    network, backend_used = load_or_reuse_model(
        model_base_path,
        backend_choice,
        force_reload=force_reload,
    )
    limit = None if int(test_limit) == 0 else int(test_limit)
    if dataset == "mnist":
        test_dataset, test_labels = load_mnist_test_subset(limit)
        class_names = [str(i) for i in range(10)]
    elif dataset == "pneumonia":
        test_dataset, test_labels = load_pneumonia_test_subset(limit, pneumonia_image_size)
        class_names = ["NORMAL", "PNEUMONIA"]
    else:
        raise ValueError(f"Unsupported evaluation dataset: {dataset}")

    accuracy = train_mnist.evaluate_accuracy(network, test_dataset, test_labels)

    first_out = network.predict(test_dataset[0]) if test_dataset else [0]
    n_classes = len(first_out) if isinstance(first_out, (list, tuple, np.ndarray)) else 2
    if len(class_names) != n_classes:
        class_names = [str(i) for i in range(n_classes)]

    class_correct = [0] * n_classes
    class_total = [0] * n_classes
    for sample, true_label in zip(test_dataset, test_labels):
        pred = network.predict(sample)
        predicted = int(np.argmax(pred))
        class_total[true_label] += 1
        if predicted == true_label:
            class_correct[true_label] += 1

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
                y_pred.append(1 if p1 >= 0.5 else 0)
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
        **rich_metrics,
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
    force_reload: bool,
):
    network, backend_used = load_or_reuse_model(
        model_base_path,
        backend_choice,
        force_reload=force_reload,
    )
    if dataset == "mnist":
        cnn_tensor, normalized_input = preprocess_image_payload(image_data)
        class_names = [str(i) for i in range(10)]
        preview = _encode_preprocessed_preview(normalized_input)
    elif dataset == "pneumonia":
        cnn_tensor, normalized_input = preprocess_pneumonia_payload(image_data, pneumonia_image_size)
        class_names = ["NORMAL", "PNEUMONIA"]
        preview = _encode_grayscale_preview(normalized_input)
    else:
        raise ValueError(f"Unsupported prediction dataset: {dataset}")

    probabilities = network.predict(cnn_tensor)

    if not isinstance(probabilities, (list, tuple, np.ndarray)):
        probabilities = [float(probabilities)]
    probabilities = [float(v) for v in probabilities]
    if len(class_names) != len(probabilities):
        class_names = [str(i) for i in range(len(probabilities))]

    predicted_class_id = int(np.argmax(probabilities))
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
    }
