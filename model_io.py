"""Backward-compatible CNN persistence imports.

The implementation lives in ``src.persistence``. This module remains so older
notebooks, scripts, and the dashboard can keep importing ``model_io`` while the
project uses one persistence implementation.
"""
from __future__ import annotations

from src.persistence import load_model, load_training_state, save_model, save_training_state

__all__ = [
    "load_model",
    "load_training_state",
    "save_model",
    "save_training_state",
]
