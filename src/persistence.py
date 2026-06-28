"""Sauvegarde / chargement unifies pour les algorithmes du projet.

Permet d'ecrire ``load_model_unified(path)`` qui detecte automatiquement
le format (LR, MLP, CNN, SOM) et retourne une instance prete a appeler
``evaluate(X, y)``.

Formats supportes :

1. **Baseline LR legacy** : ``{"W": [...], "B": float}`` (cf. ``models/baseline/*.json``)
2. **MLP legacy** : ``{"W1": [...], "B1": [...], "W2": [...], "B2": float}`` (cf. ``models/mlp/*.json``)
3. **CNN format_version 2** : ``{"format_version": 2, "backend": ..., "layers": [...]}``
4. **SOM format_version 1** : ``{"model_type": "som", "weights": [...]}``
5. **HierarchicalClassifier** : dossier contenant ``cascade_meta.json``

API :

    from src.persistence import load_model_unified

    model = load_model_unified("checkpoints/cnn/cnn_smoke.json")
    report = model.evaluate(X_test, y_test)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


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
    for layer in getattr(network, "layers", []):
        layer_module = layer.__class__.__module__
        if "np_backend" in layer_module:
            return "numpy"
        if "numba" in layer_module:
            return "numba"
    return "python"


def _load_cnn_backend(backend):
    from src.models.cnn import load_backend_by_name

    return load_backend_by_name(backend)


def save_model(network, path):
    """Save a CNN network checkpoint in format_version 2, or Baseline/MLP legacy formats."""
    json_path = _resolve_json_path(path)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    if hasattr(network, "model"):
        model = network.model
        from src.models.baseline import BaselineModel
        from src.models.mlp import MLP
        if isinstance(model, BaselineModel):
            payload = {"W": model.w, "B": model.b}
            with json_path.open("w", encoding="utf-8") as file:
                json.dump(payload, file)
            return json_path
        elif isinstance(model, MLP):
            payload = {
                "W1": model.W1, "B1": model.B1,
                "W2": model.W2, "B2": model.B2,
                "hidden_activation": model.hidden_activation
            }
            with json_path.open("w", encoding="utf-8") as file:
                json.dump(payload, file)
            return json_path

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
    """Load a CNN network checkpoint in format_version 2."""
    json_path = _resolve_json_path(path)

    with json_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    saved_backend = payload["backend"]
    selected_backend = backend if backend is not None else saved_backend
    if use_numba is not None:
        selected_backend = "numba" if use_numba else "python"

    backend_module = _load_cnn_backend(selected_backend)
    NeuralNetwork = backend_module["NeuralNetwork"]
    ProblemType = backend_module["ProblemType"]

    layer_registry: dict = {
        name: backend_module[name]
        for name in ("ConvolutionalLayer", "PoolingLayer", "FlattenLayer",
                     "GlobalAveragePoolingLayer", "FullyConnectedLayer", "ReLULayer")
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
    """Save CNN weights and training session metadata."""
    model_path = save_model(network, path)
    session_path = _resolve_session_path(model_path)
    payload = {
        "model_path": str(model_path),
        "training_meta": training_meta or {},
    }
    with session_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f)
    return model_path, session_path


def load_training_state(path, backend=None):
    """Load CNN weights and optional training session metadata."""
    json_path = _resolve_json_path(path)
    network = load_model(json_path, backend=backend)

    session_path = _resolve_session_path(json_path)
    training_meta: dict = {}
    if session_path.exists():
        with session_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        training_meta = payload.get("training_meta", {})

    return network, training_meta


def _detect_format(path: Path) -> str:
    """Renvoie le type de format detecte : 'baseline', 'mlp', 'cnn', 'som', 'cascade'."""
    if path.is_dir():
        if (path / "cascade_meta.json").exists():
            return "cascade"
        raise ValueError(f"Dossier sans cascade_meta.json : {path}")

    if path.suffix != ".json":
        # Tolere "checkpoints/x" sans .json
        if path.with_suffix(".json").exists():
            path = path.with_suffix(".json")
        elif path.exists():
            pass
        else:
            raise FileNotFoundError(path)

    with path.open(encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, dict):
        if payload.get("format_version") == 2 and "layers" in payload:
            return "cnn"
        if payload.get("model_type") == "som":
            return "som"
        if "W1" in payload and "W2" in payload:
            return "mlp"
        if "W" in payload and "B" in payload:
            return "baseline"

    raise ValueError(f"Format inconnu pour {path}")


def load_model_unified(path: str | Path):
    """Charge un modele en detectant automatiquement son format.

    Args:
        path: chemin vers le fichier (ou dossier pour la cascade).

    Returns:
        Instance de ``BaselineModel`` / ``MLP`` / CNN ``NeuralNetwork`` /
        ``SelfOrganizingMap`` / ``HierarchicalClassifier`` — tous exposent
        ``evaluate(X, y) -> dict``.
    """
    p = Path(path)
    fmt = _detect_format(p)

    if fmt == "baseline":
        from src.models.baseline import BaselineModel
        with p.open(encoding="utf-8") as f:
            data = json.load(f)
        m = BaselineModel()
        m.w = data["W"]
        m.b = data["B"]
        return m

    if fmt == "mlp":
        from src.models.mlp import MLP
        with p.open(encoding="utf-8") as f:
            data = json.load(f)
        # Reconstitue un MLP a partir des dims observees dans les poids
        neurones = len(data["W1"])
        m = MLP(neurones=neurones, epochs=0, learning_rate=0.0,
                 hidden_activation=data.get("hidden_activation", "sigmoid"))
        m.W1 = data["W1"]
        m.B1 = data["B1"]
        m.W2 = data["W2"]
        m.B2 = data["B2"]
        return m

    if fmt == "cnn":
        return load_model(p)

    if fmt == "som":
        from src.models.som import SelfOrganizingMap
        return SelfOrganizingMap.load(p)

    if fmt == "cascade":
        from src.models.hierarchical import HierarchicalClassifier
        return HierarchicalClassifier.load(p)

    raise ValueError(f"format inattendu : {fmt}")


def detect_model_type(path: str | Path) -> str:
    """Helper public : renvoie 'baseline' / 'mlp' / 'cnn' / 'som' / 'cascade'."""
    return _detect_format(Path(path))
