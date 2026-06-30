from __future__ import annotations

import json
import random
import shutil
import statistics
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, ImageStat

from src.dataset.augmentation import AugmentationPipeline


REPO_ROOT = Path(__file__).resolve().parents[3]
REGISTRY_DIR = REPO_ROOT / "data" / "prepared_datasets"
REGISTRY_PATH = REGISTRY_DIR / "registry.json"
PRESETS_PATH = REGISTRY_DIR / "presets.json"

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
DEFAULT_MUTATIONS = [
    {"id": "rotation", "label": "Rotation", "enabled": False, "params": {"max_angle": 10, "p": 0.7}},
    {"id": "zoom", "label": "Zoom", "enabled": False, "params": {"scale_min": 0.9, "scale_max": 1.1, "p": 0.5}},
    {"id": "brightness", "label": "Luminosité", "enabled": False, "params": {"min": 0.85, "max": 1.15, "p": 0.6}},
    {"id": "contrast", "label": "Contraste", "enabled": False, "params": {"min": 0.85, "max": 1.15, "p": 0.6}},
]
ALLOWED_MUTATION_IDS = {str(mutation["id"]) for mutation in DEFAULT_MUTATIONS}

_PREP_PROGRESS: dict[str, Any] = {
    "status": "idle",
    "processed": 0,
    "target": 0,
    "percent": 0,
    "message": "Aucune preparation en cours.",
    "current_path": None,
    "updated_at": None,
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _set_progress(status: str, processed: int, target: int, message: str, current_path: str | None = None) -> None:
    _PREP_PROGRESS.update({
        "status": status,
        "processed": int(processed),
        "target": int(target),
        "percent": int((processed / target) * 100) if target > 0 else 0,
        "message": message,
        "current_path": current_path,
        "updated_at": _now(),
    })


def get_preparation_progress() -> dict[str, Any]:
    return dict(_PREP_PROGRESS)


def _dataset_root() -> Path:
    for name in ("chest_Xray", "chest_xray"):
        for parent in ("data", "dataset"):
            candidate = REPO_ROOT / parent / name
            if candidate.exists():
                return candidate
    raise FileNotFoundError("Dataset pneumonia absent — voir docs/INSTALL.md")


def _iter_images(root: Path):
    for split in ("train", "val", "test"):
        split_dir = root / split
        if not split_dir.exists():
            continue
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            for path in class_dir.iterdir():
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and not path.name.startswith("."):
                    yield split, class_dir.name, path


def _pil_resample(name: str):
    mapping = {
        "nearest": Image.NEAREST,
        "bilinear": Image.BILINEAR,
        "bicubic": Image.BICUBIC,
        "lanczos": Image.LANCZOS,
    }
    return mapping.get(str(name).lower(), Image.BILINEAR)


def _resize_image(img: Image.Image, resize: dict[str, Any]) -> Image.Image:
    target = int(resize.get("target_size") or 64)
    mode = str(resize.get("mode") or "contain_pad")
    square_crop = bool(resize.get("square_crop") or resize.get("crop_to_square"))
    downscale = _pil_resample(str(resize.get("downscale_interpolation") or "bilinear"))
    upscale = _pil_resample(str(resize.get("upscale_interpolation") or "bilinear"))

    img = img.convert("L")
    if square_crop and img.width != img.height:
        side = min(img.size)
        left = (img.width - side) // 2
        top = (img.height - side) // 2
        img = img.crop((left, top, left + side, top + side))

    resample = downscale if max(img.size) > target else upscale
    if mode == "stretch":
        return img.resize((target, target), resample=resample)
    if mode == "crop_center":
        side = min(img.size)
        left = (img.width - side) // 2
        top = (img.height - side) // 2
        return img.crop((left, top, left + side, top + side)).resize((target, target), resample=resample)

    fill = int(ImageStat.Stat(img).median[0])
    resized = ImageOps.contain(img, (target, target), method=resample)
    canvas = Image.new("L", (target, target), fill)
    canvas.paste(resized, ((target - resized.width) // 2, (target - resized.height) // 2))
    return canvas


def _mutation_steps(mutations: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    steps: list[tuple[str, dict[str, Any]]] = []
    for mutation in mutations:
        if not mutation.get("enabled"):
            continue
        mid = str(mutation.get("id"))
        if mid not in ALLOWED_MUTATION_IDS:
            continue
        params = dict(mutation.get("params") or {})
        if mid in {"brightness", "contrast"}:
            lo = float(params.pop("min", 0.85))
            hi = float(params.pop("max", 1.15))
            params["factor_range"] = (lo, hi)
        elif mid == "zoom":
            params["scale_min"] = float(params.get("scale_min", 0.9))
            params["scale_max"] = float(params.get("scale_max", 1.1))
        steps.append((mid, params))
    return steps


def _subtype_name(filename: str) -> str:
    low = filename.lower()
    if "virus" in low:
        return "VIRUS"
    if "bacteria" in low:
        return "BACTERIA"
    return "UNKNOWN"


def _class_name_for(path_class: str, filename: str, label_mode: str) -> str | None:
    if label_mode == "binary":
        return path_class
    if label_mode == "normal_virus":
        if path_class.upper() == "NORMAL":
            return "NORMAL"
        subtype = _subtype_name(filename)
        return "VIRUS" if subtype == "VIRUS" else None
    if label_mode == "normal_bacteria":
        if path_class.upper() == "NORMAL":
            return "NORMAL"
        subtype = _subtype_name(filename)
        return "BACTERIA" if subtype == "BACTERIA" else None
    if label_mode == "subtype":
        if path_class.upper() == "NORMAL":
            return None
        subtype = _subtype_name(filename)
        return subtype if subtype in {"VIRUS", "BACTERIA"} else None
    
    if path_class.upper() == "NORMAL":
        return "NORMAL"
    subtype = _subtype_name(filename)
    if subtype in {"VIRUS", "BACTERIA"}:
        return subtype
    return None


def _target_name_for(path_class: str, filename: str) -> str:
    if path_class.upper() == "NORMAL":
        return "NORMAL"
    subtype = _subtype_name(filename)
    return subtype if subtype in {"VIRUS", "BACTERIA"} else "PNEUMONIA"


def _class_targets(payload: dict[str, Any] | None) -> dict[str, int]:
    targets: dict[str, int] = {}
    for key, value in (payload or {}).items():
        try:
            target = int(value)
        except (TypeError, ValueError):
            continue
        if target >= 0:
            targets[str(key).upper()] = target
    return targets


def _process_dataset(
    source_root: Path,
    output_root: Path,
    *,
    resize: dict[str, Any],
    mutations: list[dict[str, Any]],
    class_targets: dict[str, Any] | None,
    label_mode: str,
    seed: int,
) -> dict[str, Any]:
    if output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    mutation_steps = _mutation_steps(mutations)
    all_sources = [
        (split, source_class, path)
        for split, source_class, path in _iter_images(source_root)
        if _class_name_for(source_class, path.name, label_mode) is not None
    ]
    targets = _class_targets(class_targets)
    rng = random.Random(seed)
    sources: list[tuple[str, str, Path]] = []
    train_sources_by_class: dict[str, list[tuple[str, str, Path]]] = {}
    for split, source_class, path in all_sources:
        class_name = _class_name_for(source_class, path.name, label_mode)
        target_name = _target_name_for(source_class, path.name)
        if split == "train" and target_name in targets:
            train_sources_by_class.setdefault(target_name, []).append((split, source_class, path))
        else:
            sources.append((split, source_class, path))

    augmentation_plan: dict[Path, list[tuple[int, str, dict[str, Any]]]] = {}
    reduced_by_class: dict[str, int] = {}
    augmented_by_class: dict[str, int] = {}
    for class_name, class_sources in train_sources_by_class.items():
        shuffled = list(class_sources)
        rng.shuffle(shuffled)
        target_count = targets[class_name]
        kept = shuffled[:target_count] if len(shuffled) > target_count else shuffled
        reduced_by_class[class_name] = max(0, len(shuffled) - len(kept))
        sources.extend(kept)

        missing = max(0, target_count - len(kept))
        if missing and kept and mutation_steps:
            augmented_by_class[class_name] = missing
            for idx in range(missing):
                _split, _source_class, source_path = rng.choice(kept)
                name, params = rng.choice(mutation_steps)
                augmentation_plan.setdefault(source_path, []).append((idx + 1, name, params))
        elif missing:
            augmented_by_class[class_name] = 0

    default_aug = not targets
    target = len(sources) + (
        sum(1 for split, _source_class, _path in sources if split == "train") * len(mutation_steps)
        if default_aug
        else sum(len(items) for items in augmentation_plan.values())
    )
    counts: dict[str, dict[str, int]] = {}
    subtype_counts: dict[str, dict[str, int]] = {}
    unreadable: list[dict[str, str]] = []
    processed = 0
    augmented = 0
    written = 0
    _set_progress("running", 0, target, "Preparation du dataset...")

    for split, source_class, path in sources:
        class_name = _class_name_for(source_class, path.name, label_mode)
        if class_name is None:
            continue
        target_name = _target_name_for(source_class, path.name)
        out_dir = output_root / split / class_name
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = path.stem.replace(" ", "_")
        try:
            with Image.open(path) as raw:
                base = _resize_image(raw, resize)
            out_path = out_dir / f"{stem}.png"
            base.save(out_path)
            processed += 1
            written += 1
            _set_progress(
                "running",
                written,
                target,
                f"Image {written}/{target} traitee",
                str(out_path.relative_to(REPO_ROOT)),
            )
            counts.setdefault(split, {})
            counts[split][class_name] = counts[split].get(class_name, 0) + 1
            subtype_counts.setdefault(split, {})
            subtype_counts[split][target_name] = subtype_counts[split].get(target_name, 0) + 1

            if split == "train" and mutation_steps and default_aug:
                # Materialize one deterministic augmented variant per enabled mutation.
                for idx, (name, params) in enumerate(mutation_steps, start=1):
                    pipe = AugmentationPipeline([(name, params)], seed=rng.randint(0, 2**31 - 1))
                    aug = pipe(base)
                    aug_path = out_dir / f"{stem}__aug_{idx}_{name}.png"
                    aug.save(aug_path)
                    augmented += 1
                    written += 1
                    _set_progress(
                        "running",
                        written,
                        target,
                        f"Image {written}/{target} traitee",
                        str(aug_path.relative_to(REPO_ROOT)),
                    )
                    counts[split][class_name] = counts[split].get(class_name, 0) + 1
                    subtype_counts[split][target_name] = subtype_counts[split].get(target_name, 0) + 1
            elif split == "train" and path in augmentation_plan:
                for idx, name, params in augmentation_plan[path]:
                    pipe = AugmentationPipeline([(name, params)], seed=rng.randint(0, 2**31 - 1))
                    aug = pipe(base)
                    aug_path = out_dir / f"{stem}__target_aug_{idx}_{name}.png"
                    aug.save(aug_path)
                    augmented += 1
                    written += 1
                    _set_progress(
                        "running",
                        written,
                        target,
                        f"Image {written}/{target} traitee",
                        str(aug_path.relative_to(REPO_ROOT)),
                    )
                    counts[split][class_name] = counts[split].get(class_name, 0) + 1
                    subtype_counts[split][target_name] = subtype_counts[split].get(target_name, 0) + 1
        except Exception as exc:
            unreadable.append({"path": str(path.relative_to(REPO_ROOT)), "error": str(exc)})
            if default_aug:
                failed_attempts = 1 + (len(mutation_steps) if split == "train" else 0)
            else:
                failed_attempts = 1 + len(augmentation_plan.get(path, []))
            written += failed_attempts
            _set_progress(
                "running",
                written,
                target,
                f"Image {written}/{target} traitee (avec erreur)",
                str(path.relative_to(REPO_ROOT)),
            )

    _set_progress("completed", written, target, "Preparation terminee.")
    return {
        "processed_images": processed,
        "augmented_images": augmented,
        "total_output_images": processed + augmented,
        "counts": counts,
        "subtype_counts": subtype_counts,
        "class_targets": targets,
        "reduced_by_class": reduced_by_class,
        "augmented_by_class": augmented_by_class,
        "unreadable": unreadable[:50],
    }


def inspect_pneumonia_dataset(sample_limit: int = 800) -> dict[str, Any]:
    root = _dataset_root()
    by_split: dict[str, int] = {}
    by_class: dict[str, int] = {}
    by_split_class: dict[str, dict[str, int]] = {}
    by_subtype: dict[str, int] = {}
    by_split_subtype: dict[str, dict[str, int]] = {}
    widths: list[int] = []
    heights: list[int] = []
    file_sizes: list[int] = []
    modes: dict[str, int] = {}
    unreadable: list[dict[str, str]] = []
    total = 0

    for split, class_name, path in _iter_images(root):
        total += 1
        by_split[split] = by_split.get(split, 0) + 1
        by_class[class_name] = by_class.get(class_name, 0) + 1
        by_split_class.setdefault(split, {})
        by_split_class[split][class_name] = by_split_class[split].get(class_name, 0) + 1
        subtype = "NORMAL" if class_name.upper() == "NORMAL" else _subtype_name(path.name)
        by_subtype[subtype] = by_subtype.get(subtype, 0) + 1
        by_split_subtype.setdefault(split, {})
        by_split_subtype[split][subtype] = by_split_subtype[split].get(subtype, 0) + 1
        if len(widths) >= sample_limit:
            continue
        try:
            with Image.open(path) as img:
                widths.append(int(img.width))
                heights.append(int(img.height))
                modes[img.mode] = modes.get(img.mode, 0) + 1
            file_sizes.append(path.stat().st_size)
        except Exception as exc:
            unreadable.append({"path": str(path.relative_to(REPO_ROOT)), "error": str(exc)})

    def _num_stats(values: list[int]) -> dict[str, float | int | None]:
        if not values:
            return {"min": None, "max": None, "mean": None, "median": None}
        return {
            "min": min(values),
            "max": max(values),
            "mean": round(statistics.fmean(values), 2),
            "median": round(statistics.median(values), 2),
        }

    common_resolutions: dict[str, int] = {}
    for w, h in zip(widths, heights):
        key = f"{w}x{h}"
        common_resolutions[key] = common_resolutions.get(key, 0) + 1

    return {
        "root": str(root.relative_to(REPO_ROOT)),
        "total_images": total,
        "sampled_images": len(widths),
        "by_split": by_split,
        "by_class": by_class,
        "by_split_class": by_split_class,
        "by_subtype": by_subtype,
        "by_split_subtype": by_split_subtype,
        "width": _num_stats(widths),
        "height": _num_stats(heights),
        "file_size_bytes": _num_stats(file_sizes),
        "modes": modes,
        "common_resolutions": sorted(
            [{"resolution": k, "count": v} for k, v in common_resolutions.items()],
            key=lambda item: item["count"],
            reverse=True,
        )[:12],
        "unreadable": unreadable[:50],
        "generated_at": _now(),
    }


def available_mutations() -> list[dict[str, Any]]:
    return DEFAULT_MUTATIONS


def _allowed_mutations(mutations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [mutation for mutation in mutations if str(mutation.get("id")) in ALLOWED_MUTATION_IDS]


def _read_registry() -> list[dict[str, Any]]:
    if not REGISTRY_PATH.exists():
        return []
    with REGISTRY_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def _write_registry(items: list[dict[str, Any]]) -> None:
    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
    with REGISTRY_PATH.open("w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)


def _read_presets() -> list[dict[str, Any]]:
    if not PRESETS_PATH.exists():
        return []
    with PRESETS_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def _write_presets(items: list[dict[str, Any]]) -> None:
    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
    with PRESETS_PATH.open("w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)


def list_prepared_datasets() -> list[dict[str, Any]]:
    return _read_registry()


def list_preparation_presets() -> list[dict[str, Any]]:
    return _read_presets()


def save_preparation_preset(payload: dict[str, Any]) -> dict[str, Any]:
    preset_id = str(payload.get("id") or "") or str(uuid.uuid4())[:8]
    now = _now()
    items = [item for item in _read_presets() if item.get("id") != preset_id]
    existing = next((item for item in _read_presets() if item.get("id") == preset_id), None)
    item = {
        "id": preset_id,
        "name": (payload.get("name") or "Preset preparation").strip() or "Preset preparation",
        "created_at": existing.get("created_at") if existing else now,
        "updated_at": now,
        "resize": payload.get("resize", {}),
        "mutations": _allowed_mutations(payload.get("mutations", [])),
        "class_targets": _class_targets(payload.get("class_targets", {})),
        "balance": payload.get("balance", "none"),
        "label_mode": payload.get("label_mode", "binary"),
        "seed": int(payload.get("seed", 42)),
    }
    items.insert(0, item)
    _write_presets(items)
    return item


def delete_preparation_preset(preset_id: str) -> bool:
    items = _read_presets()
    kept = [item for item in items if item.get("id") != preset_id]
    if len(kept) == len(items):
        return False
    _write_presets(kept)
    return True


def rename_preparation_preset(preset_id: str, name: str) -> dict[str, Any] | None:
    next_name = name.strip()
    if not next_name:
        raise ValueError("Le nom du preset ne peut pas etre vide.")
    items = _read_presets()
    updated: dict[str, Any] | None = None
    for item in items:
        if item.get("id") == preset_id:
            item["name"] = next_name
            item["updated_at"] = _now()
            updated = item
            break
    if updated is None:
        return None
    _write_presets(items)
    return updated


def create_prepared_dataset(payload: dict[str, Any]) -> dict[str, Any]:
    stats = inspect_pneumonia_dataset(sample_limit=300)
    dataset_id = str(uuid.uuid4())[:8]
    artifact_dir = REGISTRY_DIR / dataset_id
    dataset_dir = artifact_dir / "dataset"
    mutations = _allowed_mutations(payload.get("mutations", []))
    class_targets = _class_targets(payload.get("class_targets", {}))
    process_stats = _process_dataset(
        _dataset_root(),
        dataset_dir,
        resize=payload.get("resize", {}),
        mutations=mutations,
        class_targets=class_targets,
        label_mode=payload.get("label_mode", "binary"),
        seed=int(payload.get("seed", 42)),
    )
    item = {
        "id": dataset_id,
        "name": payload.get("name") or f"Préparation {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "created_at": _now(),
        "source_root": stats["root"],
        "artifact_path": str(artifact_dir.relative_to(REPO_ROOT)),
        "dataset_path": str(dataset_dir.relative_to(REPO_ROOT)),
        "status": "ready",
        "stats": {
            "total_images": stats["total_images"],
            "by_split": stats["by_split"],
            "by_class": stats["by_class"],
            "by_subtype": stats["by_subtype"],
            "by_split_subtype": stats["by_split_subtype"],
            "width": stats["width"],
            "height": stats["height"],
        },
        "resize": payload.get("resize", {}),
        "mutations": mutations,
        "class_targets": class_targets,
        "balance": payload.get("balance", "none"),
        "label_mode": payload.get("label_mode", "binary"),
        "seed": int(payload.get("seed", 42)),
        "process_stats": process_stats,
    }
    with (artifact_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(item, f, indent=2, ensure_ascii=False)
    items = _read_registry()
    items.insert(0, item)
    _write_registry(items)
    return item


def delete_prepared_dataset(dataset_id: str) -> bool:
    items = _read_registry()
    kept = [item for item in items if item.get("id") != dataset_id]
    if len(kept) == len(items):
        return False
    artifact_dir = REGISTRY_DIR / dataset_id
    if artifact_dir.exists():
        shutil.rmtree(artifact_dir)
    _write_registry(kept)
    return True


def rename_prepared_dataset(dataset_id: str, name: str) -> dict[str, Any] | None:
    next_name = name.strip()
    if not next_name:
        raise ValueError("Le nom de la preparation ne peut pas etre vide.")

    items = _read_registry()
    updated: dict[str, Any] | None = None
    for item in items:
        if item.get("id") == dataset_id:
            item["name"] = next_name
            item["updated_at"] = _now()
            updated = item
            break
    if updated is None:
        return None

    manifest_path = REGISTRY_DIR / dataset_id / "manifest.json"
    if manifest_path.exists():
        with manifest_path.open(encoding="utf-8") as f:
            manifest = json.load(f)
        manifest["name"] = next_name
        manifest["updated_at"] = updated["updated_at"]
        with manifest_path.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

    _write_registry(items)
    return updated


def get_prepared_dataset(dataset_id: str | None) -> dict[str, Any] | None:
    if not dataset_id:
        return None
    for item in _read_registry():
        if item.get("id") == dataset_id:
            return item
    return None


def model_blueprint(
    algorithm: str,
    image_size: int = 64,
    n_classes: int = 2,
    hidden_layers: list[int] | None = None,
) -> dict[str, Any]:
    input_dim = image_size * image_size
    if algorithm == "baseline":
        layers = [
            {"type": "input", "units": input_dim, "shape": f"1x{image_size}x{image_size}"},
            {"type": "linear", "units": n_classes},
        ]
    elif algorithm == "mlp":
        hidden = hidden_layers or [128, 64]
        layers = [{"type": "input", "units": input_dim, "shape": f"1x{image_size}x{image_size}"}]
        layers += [{"type": "dense", "units": units, "activation": "sigmoid/relu"} for units in hidden]
        layers.append({"type": "dense", "units": n_classes, "activation": "softmax"})
    elif algorithm == "som":
        layers = [
            {"type": "input", "units": input_dim, "shape": f"1x{image_size}x{image_size}"},
            {"type": "prototype_grid", "units": 100, "shape": "10x10"},
        ]
    else:
        layers = [
            {"type": "input", "shape": f"1x{image_size}x{image_size}"},
            {"type": "conv", "filters": 16, "kernel": "5x5", "activation": "relu"},
            {"type": "pool", "mode": "max", "kernel": "2x2"},
            {"type": "conv", "filters": 32, "kernel": "3x3", "activation": "relu"},
            {"type": "pool", "mode": "max", "kernel": "2x2"},
            {"type": "conv", "filters": 64, "kernel": "3x3", "activation": "relu"},
            {"type": "pool", "mode": "max", "kernel": "2x2"},
            {"type": "conv", "filters": 128, "kernel": "3x3", "activation": "relu"},
            {"type": "pool", "mode": "max", "kernel": "2x2"},
            {"type": "global_average_pooling", "units": 128},
            {"type": "dense", "units": 64, "activation": "relu"},
            {"type": "dense", "units": n_classes, "activation": "softmax"},
        ]
    return {
        "algorithm": algorithm,
        "input_size": image_size,
        "n_classes": n_classes,
        "layers": layers,
        "node_count": sum(int(layer.get("units", 0)) for layer in layers),
    }
