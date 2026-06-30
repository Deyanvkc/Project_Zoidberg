from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[3]
REGISTRY_DIR = REPO_ROOT / "data" / "training_registry"
PRESETS_PATH = REGISTRY_DIR / "presets.json"
RESULTS_PATH = REGISTRY_DIR / "results.json"
REPORT_DIR = REPO_ROOT / "report"
TRAINING_RUNS_DIR = REPORT_DIR / "training_runs"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        payload = json.load(f)
    return payload if isinstance(payload, list) else []


def _write(path: Path, items: list[dict[str, Any]]) -> None:
    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)


def list_training_presets() -> list[dict[str, Any]]:
    return _read(PRESETS_PATH)


def save_training_preset(payload: dict[str, Any]) -> dict[str, Any]:
    items = _read(PRESETS_PATH)
    preset_id = str(payload.get("id") or uuid.uuid4().hex[:12])
    item = {
        "id": preset_id,
        "name": payload.get("name") or f"Preset {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "created_at": payload.get("created_at") or _now(),
        "updated_at": _now(),
        "settings": payload.get("settings") or {},
    }
    items = [existing for existing in items if existing.get("id") != preset_id]
    items.insert(0, item)
    _write(PRESETS_PATH, items)
    return item


def delete_training_preset(preset_id: str) -> bool:
    items = _read(PRESETS_PATH)
    kept = [item for item in items if item.get("id") != preset_id]
    if len(kept) == len(items):
        return False
    _write(PRESETS_PATH, kept)
    return True


def _with_threshold_fields(item: dict[str, Any]) -> dict[str, Any]:
    settings = item.get("settings") if isinstance(item.get("settings"), dict) else {}
    if "decision_threshold_enabled" not in item:
        item["decision_threshold_enabled"] = bool(settings.get("cnn_decision_threshold_enabled", False))
    if "decision_threshold" not in item:
        item["decision_threshold"] = settings.get("cnn_decision_threshold", 0.5)
    return item


def list_training_results() -> list[dict[str, Any]]:
    return [_with_threshold_fields(item) for item in _read(RESULTS_PATH)]


def _finite_series(values: Any) -> list[float]:
    series: list[float] = []
    if not isinstance(values, list):
        return series
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number == number and number not in (float("inf"), float("-inf")):
            series.append(number)
    return series


def _polyline(values: list[float], *, width: int, height: int, min_v: float, max_v: float) -> str:
    if not values:
        return ""
    if len(values) == 1:
        return f"{width / 2:.1f},{height / 2:.1f}"
    value_range = max(max_v - min_v, 1e-9)
    points = []
    for index, value in enumerate(values):
        x = 48 + (index / (len(values) - 1)) * (width - 96)
        y = 24 + (1 - ((value - min_v) / value_range)) * (height - 72)
        points.append(f"{x:.1f},{y:.1f}")
    return " ".join(points)


def _write_curve_svg(path: Path, losses: list[float], accuracies: list[float]) -> None:
    width, height = 760, 340
    valid_losses = losses or [0.0]
    min_loss, max_loss = min(valid_losses), max(valid_losses)
    if min_loss == max_loss:
        min_loss -= 0.1
        max_loss += 0.1
    loss_points = _polyline(losses, width=width, height=height, min_v=min_loss, max_v=max_loss)
    acc_points = _polyline(accuracies, width=width, height=height, min_v=0.0, max_v=1.0)
    final_acc_label = f"{(accuracies[-1] * 100):.2f}%" if accuracies else "-"
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="24" y="24" font-family="Arial" font-size="16" font-weight="700">Training curves</text>
  <text x="24" y="48" font-family="Arial" font-size="12" fill="#334155">Blue: loss per epoch | Orange: accuracy per epoch</text>
  <line x1="48" y1="{height - 48}" x2="{width - 48}" y2="{height - 48}" stroke="#94a3b8"/>
  <line x1="48" y1="24" x2="48" y2="{height - 48}" stroke="#94a3b8"/>
  <polyline points="{loss_points}" fill="none" stroke="#0284c7" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>
  <polyline points="{acc_points}" fill="none" stroke="#d97706" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>
  <text x="48" y="{height - 18}" font-family="Arial" font-size="11" fill="#64748b">epochs: {max(len(losses), len(accuracies))}</text>
  <text x="{width - 180}" y="{height - 18}" font-family="Arial" font-size="11" fill="#64748b">final acc: {final_acc_label}</text>
</svg>
"""
    path.write_text(svg, encoding="utf-8")


def _write_training_artifacts(item: dict[str, Any]) -> dict[str, str]:
    run_id = str(item["id"])
    run_dir = TRAINING_RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    settings = item.get("settings") or {}
    losses = _finite_series(settings.get("epoch_losses"))
    accuracies = _finite_series(settings.get("epoch_accuracies"))

    stats_path = run_dir / "stats.json"
    curve_path = run_dir / "curves.svg"
    stats = {
        "id": run_id,
        "created_at": item.get("created_at"),
        "name": item.get("name"),
        "algorithm": item.get("algorithm"),
        "backend": item.get("backend"),
        "dataset": item.get("dataset"),
        "prepared_dataset_id": item.get("prepared_dataset_id"),
        "image_size": item.get("image_size"),
        "n_classes": item.get("n_classes"),
        "epochs": item.get("epochs"),
        "batch_size": item.get("batch_size"),
        "learning_rate": item.get("learning_rate"),
        "best_accuracy": item.get("best_accuracy"),
        "final_accuracy": item.get("final_accuracy"),
        "final_loss": item.get("final_loss"),
        "duration_sec": item.get("duration_sec"),
        "save_path": item.get("save_path"),
        "epoch_losses": losses,
        "epoch_accuracies": accuracies,
        "settings": settings,
    }
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_curve_svg(curve_path, losses, accuracies)
    return {
        "stats": str(stats_path.relative_to(REPO_ROOT)),
        "curves": str(curve_path.relative_to(REPO_ROOT)),
    }


def record_training_result(payload: dict[str, Any]) -> dict[str, Any]:
    items = _read(RESULTS_PATH)
    item = {
        "id": str(payload.get("id") or uuid.uuid4().hex[:12]),
        "created_at": payload.get("created_at") or _now(),
        "name": payload.get("name") or payload.get("save_path") or "training run",
        "algorithm": payload.get("algorithm") or "custom_cnn",
        "backend": payload.get("backend"),
        "dataset": payload.get("dataset"),
        "prepared_dataset_id": payload.get("prepared_dataset_id"),
        "image_size": payload.get("image_size"),
        "n_classes": payload.get("n_classes"),
        "epochs": payload.get("epochs"),
        "batch_size": payload.get("batch_size"),
        "learning_rate": payload.get("learning_rate"),
        "save_path": payload.get("save_path"),
        "status": payload.get("status") or "completed",
        "best_accuracy": payload.get("best_accuracy"),
        "final_accuracy": payload.get("final_accuracy"),
        "final_loss": payload.get("final_loss"),
        "duration_sec": payload.get("duration_sec"),
        "metrics": payload.get("metrics") or {},
        "decision_threshold_enabled": payload.get("decision_threshold_enabled", False),
        "decision_threshold": payload.get("decision_threshold", 0.5),
        "settings": payload.get("settings") or {},
    }
    artifacts = _write_training_artifacts(item)
    item["stats_path"] = artifacts["stats"]
    item["curve_path"] = artifacts["curves"]
    item["artifacts"] = artifacts
    items.insert(0, item)
    _write(RESULTS_PATH, items[:500])
    return item


def delete_training_result(result_id: str, *, delete_model: bool = False) -> bool:
    items = _read(RESULTS_PATH)
    match = next((item for item in items if item.get("id") == result_id), None)
    kept = [item for item in items if item.get("id") != result_id]
    if match is None:
        return False
    for artifact_path in (match.get("stats_path"), match.get("curve_path")):
        if artifact_path:
            candidate = REPO_ROOT / str(artifact_path)
            if candidate.exists() and candidate.is_file():
                candidate.unlink()
    run_dir = TRAINING_RUNS_DIR / str(match.get("id"))
    if run_dir.exists() and run_dir.is_dir():
        shutil.rmtree(run_dir)
    if delete_model and match.get("save_path"):
        base = REPO_ROOT / str(match["save_path"])
        for candidate in (base.with_suffix(".json"), base.with_name(f"{base.name}_session.json"), base.with_suffix(".pt")):
            if candidate.exists():
                candidate.unlink()
        if base.exists() and base.is_dir():
            shutil.rmtree(base)
    _write(RESULTS_PATH, kept)
    return True
