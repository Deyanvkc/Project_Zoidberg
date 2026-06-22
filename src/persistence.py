"""Sauvegarde / chargement unifies pour les 3 algorithmes.

Permet d'ecrire ``load_model_unified(path)`` qui detecte automatiquement
le format (LR, MLP, CNN) et retourne une instance prete a appeler
``evaluate(X, y)``.

Formats supportes :

1. **Baseline LR legacy** : ``{"W": [...], "B": float}`` (cf. ``models/baseline/*.json``)
2. **MLP legacy** : ``{"W1": [...], "B1": [...], "W2": [...], "B2": float}`` (cf. ``models/mlp/*.json``)
3. **CNN format_version 2** : ``{"format_version": 2, "backend": ..., "layers": [...]}``
4. **HierarchicalClassifier** : dossier contenant ``cascade_meta.json``

API :

    from src.persistence import load_model_unified

    model = load_model_unified("checkpoints/cnn/cnn_smoke.json")
    report = model.evaluate(X_test, y_test)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _detect_format(path: Path) -> str:
    """Renvoie le type de format detecte : 'baseline', 'mlp', 'cnn', 'cascade'."""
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
        ``HierarchicalClassifier`` — tous exposent ``evaluate(X, y) -> dict``.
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
        from model_io import load_model
        return load_model(p)

    if fmt == "cascade":
        from src.models.hierarchical import HierarchicalClassifier
        return HierarchicalClassifier.load(p)

    raise ValueError(f"format inattendu : {fmt}")


def detect_model_type(path: str | Path) -> str:
    """Helper public : renvoie 'baseline' / 'mlp' / 'cnn' / 'cascade'."""
    return _detect_format(Path(path))
