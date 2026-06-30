from __future__ import annotations

import sys
import threading
import time
import traceback
import random
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import train_mnist
from model_io import load_training_state, save_training_state
from scripts import train_cnn  # build_pneumonia_network + load_pneumonia_split
from .dataset_prep_service import get_prepared_dataset

from .mnist_service import backend_from_network, set_model_cache
from .training_registry_service import record_training_result


MNIST_TRAIN_SAMPLES = 60000
PNEUMONIA_TRAIN_SAMPLES = 5216  # apres oversample : 7750 (3875 * 2). Suffit pour le calcul du progress %.
PROBE_MAX_SAMPLES = 200


def _n_classes_for_label_mode(label_mode: str) -> int:
    return 3 if label_mode == "trinary" else 2


def _label_names_for_mode(label_mode: str) -> dict[int, str]:
    if label_mode == "normal_virus":
        return {0: "NORMAL", 1: "VIRUS"}
    if label_mode == "normal_bacteria":
        return {0: "NORMAL", 1: "BACTERIA"}
    if label_mode == "subtype":
        return {0: "VIRUS", 1: "BACTERIA"}
    if label_mode == "trinary":
        return {0: "NORMAL", 1: "VIRUS", 2: "BACTERIA"}
    return {0: "NORMAL", 1: "PNEUMONIA"}


def _predict_labels_from_proba(proba, n_classes: int, threshold_enabled: bool, threshold: float):
    if n_classes == 2 and threshold_enabled:
        return (proba[:, 1] >= threshold).astype(int)
    return proba.argmax(axis=1)


def _predict_label_from_output(output, n_classes: int, threshold_enabled: bool, threshold: float) -> int:
    if n_classes == 2 and threshold_enabled:
        return 1 if float(output[1] if len(output) > 1 else output[0]) >= threshold else 0
    return train_mnist.argmax(output)


class TrainingManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._events_cond = threading.Condition(self._lock)
        self._events: deque[dict[str, Any]] = deque(maxlen=4000)
        self._event_id = 0

        self._thread: threading.Thread | None = None
        self._stop_flag: threading.Event | None = None
        self._pause_flag: threading.Event | None = None

        self._network = None
        self._running_total_steps = 0
        self._running_global_steps = 0

        self._status = "idle"
        self._message = "Prêt"
        self._started_at: datetime | None = None
        self._updated_at = self._now()

        self._session: dict[str, Any] = {}
        self._reset_session_locked()

    @staticmethod
    def _now() -> datetime:
        return datetime.now(timezone.utc)

    @staticmethod
    def _serialize_dt(value: datetime | None) -> str | None:
        return value.isoformat() if value is not None else None

    def _reset_session_locked(self) -> None:
        self._session = {
            "epoch_losses": [],
            "epoch_accuracies": [],
            "log_lines": [],
            "sample_images": [],
            "steps": [],
            "completed_epochs": 0,
            "last_step": 0,
            "total_epochs": 0,
            "is_paused": False,
            "backend_name": None,
            "algorithm": "custom_cnn",
            "dataset": "mnist",
            "learning_rate": 0.01,
            "lr_decay": 1.0,
            "train_limit": None,
            "test_limit": None,
            "save_path": "",
            "checkpoint_every": 0,
            "early_stop_patience": 0,
            "lr_reduce_patience": 0,
            "lr_reduce_factor": 0.5,
            "batch_size": 1,
            "shuffle": True,
            "prepared_dataset_id": None,
            "pneumonia_image_size": 64,
            "pneumonia_label_mode": "binary",
            "cnn_decision_threshold_enabled": False,
            "cnn_decision_threshold": 0.5,
            "cnn_architecture": train_cnn.DEFAULT_CNN_ARCHITECTURE,
            "best_epoch_loss": float("inf"),
            "patience_counter": 0,
            "current_epoch": 0,
            "current_step": 0,
            "current_loss": None,
            "progress_pct": 0,
            "step_losses": [],
            "step_accuracies": [],
            "current_step_losses": [],
            "current_step_accuracies": [],
            "current_speed": None,
            "step_speeds": [],
            "current_step_speeds": [],
        }

    def _build_training_meta_locked(self) -> dict[str, Any]:
        return {
            "completed_epochs": self._session["completed_epochs"],
            "last_step": self._session["last_step"],
            "total_epochs": self._session["total_epochs"],
            "epoch_losses": self._session["epoch_losses"],
            "epoch_accuracies": self._session["epoch_accuracies"],
            "step_losses": self._session["step_losses"],
            "step_accuracies": self._session["step_accuracies"],
            "log_lines": self._session["log_lines"][-200:],
            "best_epoch_loss": self._session["best_epoch_loss"],
            "patience_counter": self._session["patience_counter"],
            "backend_name": self._session["backend_name"],
            "algorithm": self._session.get("algorithm", "custom_cnn"),
            "dataset": self._session.get("dataset", "mnist"),
            "learning_rate": self._session["learning_rate"],
            "lr_decay": self._session["lr_decay"],
            "train_limit": self._session["train_limit"],
            "test_limit": self._session["test_limit"],
            "save_path": self._session["save_path"],
            "checkpoint_every": self._session["checkpoint_every"],
            "early_stop_patience": self._session["early_stop_patience"],
            "lr_reduce_patience": self._session.get("lr_reduce_patience", 0),
            "lr_reduce_factor": self._session.get("lr_reduce_factor", 0.5),
            "batch_size": self._session.get("batch_size", 1),
            "shuffle": self._session.get("shuffle", True),
            "prepared_dataset_id": self._session.get("prepared_dataset_id"),
            "pneumonia_image_size": self._session.get("pneumonia_image_size"),
            "pneumonia_label_mode": self._session.get("pneumonia_label_mode"),
            "cnn_decision_threshold_enabled": self._session.get("cnn_decision_threshold_enabled", False),
            "cnn_decision_threshold": self._session.get("cnn_decision_threshold", 0.5),
            "cnn_architecture": self._session.get("cnn_architecture", train_cnn.DEFAULT_CNN_ARCHITECTURE),
        }

    def _restore_session_from_meta_locked(self, meta: dict[str, Any]) -> None:
        self._session["completed_epochs"] = meta.get("completed_epochs", 0)
        self._session["last_step"] = meta.get("last_step", 0)
        self._session["total_epochs"] = meta.get("total_epochs", 0)
        self._session["epoch_losses"] = meta.get("epoch_losses", [])
        self._session["epoch_accuracies"] = meta.get("epoch_accuracies", [])
        self._session["step_losses"] = meta.get("step_losses", [])
        self._session["step_accuracies"] = meta.get("step_accuracies", [])
        self._session["current_step_losses"] = []
        self._session["current_step_accuracies"] = []
        self._session["log_lines"] = meta.get("log_lines", [])
        self._session["best_epoch_loss"] = meta.get("best_epoch_loss", float("inf"))
        self._session["patience_counter"] = meta.get("patience_counter", 0)
        self._session["backend_name"] = meta.get("backend_name")
        self._session["learning_rate"] = meta.get("learning_rate", 0.01)
        self._session["lr_decay"] = meta.get("lr_decay", 1.0)
        self._session["train_limit"] = meta.get("train_limit")
        self._session["test_limit"] = meta.get("test_limit")
        self._session["save_path"] = meta.get("save_path", "")
        self._session["checkpoint_every"] = meta.get("checkpoint_every", 0)
        self._session["early_stop_patience"] = meta.get("early_stop_patience", 0)
        self._session["lr_reduce_patience"] = meta.get("lr_reduce_patience", 0)
        self._session["lr_reduce_factor"] = meta.get("lr_reduce_factor", 0.5)
        self._session["batch_size"] = meta.get("batch_size", 1)
        self._session["shuffle"] = meta.get("shuffle", True)
        self._session["cnn_decision_threshold_enabled"] = meta.get("cnn_decision_threshold_enabled", False)
        self._session["cnn_decision_threshold"] = meta.get("cnn_decision_threshold", 0.5)
        self._session["cnn_architecture"] = meta.get("cnn_architecture", train_cnn.DEFAULT_CNN_ARCHITECTURE)
        self._session["current_speed"] = None
        self._session["step_speeds"] = []
        self._session["current_step_speeds"] = []
        self._session["is_paused"] = True

    def _state_snapshot_locked(self) -> dict[str, Any]:
        return {
            "status": self._status,
            "message": self._message,
            "started_at": self._serialize_dt(self._started_at),
            "updated_at": self._serialize_dt(self._updated_at),
            "completed_epochs": self._session["completed_epochs"],
            "last_step": self._session["last_step"],
            "total_epochs": self._session["total_epochs"],
            "progress_pct": int(self._session["progress_pct"]),
            "current_epoch": self._session["current_epoch"],
            "current_step": self._session["current_step"],
            "current_loss": self._session["current_loss"],
            "epoch_losses": list(self._session["epoch_losses"]),
            "epoch_accuracies": list(self._session["epoch_accuracies"]),
            "step_losses": list(self._session["step_losses"]),
            "step_accuracies": list(self._session["step_accuracies"]),
            "current_step_losses": list(self._session["current_step_losses"]),
            "current_step_accuracies": list(self._session["current_step_accuracies"]),
            "current_speed": self._session.get("current_speed"),
            "step_speeds": list(self._session.get("step_speeds", [])),
            "current_step_speeds": list(self._session.get("current_step_speeds", [])),
            "logs": list(self._session["log_lines"][-120:]),
            "sample_images": list(self._session.get("sample_images", [])),
            "steps": list(self._session.get("steps", [])),
        }

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return self._state_snapshot_locked()

    def _append_log_locked(self, message: str) -> None:
        self._session["log_lines"].append(message)
        if len(self._session["log_lines"]) > 600:
            self._session["log_lines"].pop(0)
        self._updated_at = self._now()

    def _set_status_locked(self, status: str, message: str) -> None:
        self._status = status
        self._message = message
        self._updated_at = self._now()

    def _training_steps(self, dataset_choice: str) -> list[dict[str, Any]]:
        dataset_label = "radiographies" if dataset_choice == "pneumonia" else "MNIST"
        return [
            {"id": "initialisation", "label": "Initialisation", "status": "pending", "detail": None, "progress_pct": 0},
            {"id": "preparation", "label": f"Préparation des images {dataset_label}", "status": "pending", "detail": None, "progress_pct": 0},
            {"id": "training", "label": "Entraînement", "status": "pending", "detail": None, "progress_pct": 0},
            {"id": "evaluation", "label": "Évaluation intermédiaire/finale", "status": "pending", "detail": None, "progress_pct": 0},
            {"id": "saving", "label": "Sauvegarde du checkpoint", "status": "pending", "detail": None, "progress_pct": 0},
        ]

    def _set_step_locked(
        self,
        step_id: str,
        status: str,
        detail: str | None = None,
        progress_pct: int | None = None,
    ) -> None:
        for step in self._session.get("steps", []):
            if step["id"] == step_id:
                previous_status = step.get("status")
                step["status"] = status
                step["detail"] = detail
                if progress_pct is not None:
                    step["progress_pct"] = max(0, min(100, int(progress_pct)))
                elif status == "completed":
                    step["progress_pct"] = 100
                elif status == "pending":
                    step["progress_pct"] = 0
                elif status == "running" and previous_status != "running":
                    step["progress_pct"] = 0
                break
        self._updated_at = self._now()

    def _complete_open_steps_locked(self) -> None:
        for step in self._session.get("steps", []):
            if step["status"] in {"pending", "running"}:
                step["status"] = "completed"
                step["progress_pct"] = 100

    def _mark_step_error_locked(self, detail: str) -> None:
        for step in self._session.get("steps", []):
            if step["status"] == "running":
                step["status"] = "error"
                step["detail"] = detail
                return
        for step in self._session.get("steps", []):
            if step["status"] == "pending":
                step["status"] = "error"
                step["detail"] = detail
                return

    def _set_step_progress_locked(self, step_id: str, progress_pct: int, detail: str | None = None) -> None:
        for step in self._session.get("steps", []):
            if step["id"] == step_id:
                step["progress_pct"] = max(0, min(99, int(progress_pct)))
                if detail:
                    step["detail"] = detail
                break
        self._updated_at = self._now()

    def _make_preparation_progress_callback(
        self,
        phases: dict[str, tuple[str, int, int]],
    ):
        last_emit_at: dict[str, float] = {}
        last_log_pct: dict[str, int] = {}

        def callback(phase: str, done: int, total: int) -> None:
            if total <= 0:
                return
            label, start_pct, end_pct = phases.get(phase, (phase, 0, 99))
            done = max(0, min(int(done), int(total)))
            span = max(end_pct - start_pct, 1)
            progress_pct = int(start_pct + (done / total) * span)
            detail = f"{label}: {done}/{total} images decodees"

            now = time.monotonic()
            previous_log_pct = last_log_pct.get(phase, -10)
            should_log = (
                done == 1
                or done == total
                or progress_pct >= previous_log_pct + 10
            )
            should_emit_state = (
                should_log
                or (now - last_emit_at.get(phase, 0.0)) >= 1.0
            )
            if not should_emit_state:
                return

            log_line = f"[decode] {detail}"
            with self._lock:
                self._set_step_progress_locked("preparation", progress_pct, detail)
                if should_log:
                    self._append_log_locked(log_line)
                    last_log_pct[phase] = progress_pct
                last_emit_at[phase] = now
            self._emit("log" if should_log else "state", message=log_line if should_log else detail)

        return callback

    def _emit(self, event_type: str, *, message: str = "", data: dict[str, Any] | None = None) -> None:
        with self._events_cond:
            self._event_id += 1
            event = {
                "id": self._event_id,
                "type": event_type,
                "timestamp": self._serialize_dt(self._now()),
                "message": message,
                "data": data or {},
                "state": self._state_snapshot_locked(),
            }
            self._events.append(event)
            self._events_cond.notify_all()

    def wait_for_events(self, last_event_id: int, timeout: float = 15.0) -> list[dict[str, Any]]:
        with self._events_cond:
            has_new = lambda: self._events and self._events[-1]["id"] > last_event_id
            if not has_new():
                self._events_cond.wait(timeout=timeout)
            return [event for event in self._events if event["id"] > last_event_id]

    def start(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("Un entraînement est déjà en cours.")

            self._stop_flag = threading.Event()
            self._pause_flag = threading.Event()
            self._running_global_steps = 0
            self._running_total_steps = 0

            self._set_status_locked("running", "Entraînement lancé")
            self._started_at = self._now()
            self._session["progress_pct"] = 0
            self._session["current_step"] = 0
            self._session["current_loss"] = None

            self._thread = threading.Thread(
                target=self._train_worker,
                args=(payload,),
                daemon=True,
                name="mnist-training-worker",
            )
            self._thread.start()

        self._emit("state", message="Entraînement lancé")
        return self.get_state()

    def pause(self) -> dict[str, Any]:
        with self._lock:
            if self._status != "running" or self._pause_flag is None:
                raise RuntimeError("Aucun entraînement n'est en cours.")
            self._pause_flag.set()
            self._set_status_locked("running", "Pause demandée")
            self._append_log_locked("[pause] demandée ; fin de l'étape courante.")

        self._emit("control", message="Pause demandée")
        return self.get_state()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            if self._status != "running" or self._stop_flag is None:
                raise RuntimeError("Aucun entraînement n'est en cours.")
            self._stop_flag.set()
            self._append_log_locked("[stop] demandé ; fin de l'étape courante.")
            self._set_status_locked("running", "Arrêt demandé")

        self._emit("control", message="Arrêt demandé")
        return self.get_state()

    def _update_progress_locked(self) -> None:
        if self._running_total_steps <= 0:
            self._session["progress_pct"] = 0
            return
        pct = int(min(100, (self._running_global_steps / self._running_total_steps) * 100))
        self._session["progress_pct"] = pct
        for step in self._session.get("steps", []):
            if step["id"] == "training" and step["status"] == "running":
                step["progress_pct"] = min(99, pct)
                break

    def _run_fast_gpu_training(self, *, dataset_choice, image_size, augment, balance,
                               label_mode, total_epochs, batch_size, train_limit, test_limit,
                               learning_rate, lr_decay, save_path, data_root: str | None = None,
                               device: str = "gpu", architecture: str = "compact",
                               decision_threshold_enabled: bool = False,
                               decision_threshold: float = 0.5) -> None:
        """Entraînement batché (GPU/CuPy ou CPU) via FastConvNet, streamé par epoch.

        Déclenché quand le backend choisi est ``gpu`` : ~10–100× plus rapide que
        le chemin par-image. Le streaming est par **epoch** (pas par step) — une
        epoch GPU dure ~1 s de toute façon. Supporte stop + sauvegarde ; le
        checkpoint est rechargeable par Evaluate/Predict (format unifié).
        """
        import time as _t

        import numpy as _np

        if dataset_choice != "pneumonia":
            raise ValueError("Le backend batché ne supporte que le dataset 'pneumonia'.")

        from cnn.fast_backend import build_fast_pneumonia_net
        from model_io import load_model
        from scripts.train_fast import _iter_split_batches, _streaming_split
        from .mnist_service import clear_model_cache

        def _flog(line: str) -> None:
            # Ajoute la ligne AU log ET la pousse immédiatement par SSE
            # (sinon rien ne s'affiche pendant le décodage / la 1re epoch).
            with self._lock:
                self._append_log_locked(line)
            self._emit("log", message=line)

        _flog(f"[fast] backend batché GPU architecture={architecture} image_size={image_size}")
        with self._lock:
            self._set_status_locked("running", "Décodage des images…")
            self._set_step_locked("initialisation", "completed", "Backend rapide initialisé.")
            self._set_step_locked("preparation", "running", "Décodage des images et lecture du cache disque.")
        self._emit("state", message="Decodage des images lance.")
        _flog("[fast] décodage des images… (~70 s au 1er run pour ce réglage, "
              "quasi instantané ensuite grâce au cache disque)")

        bal = None if balance == "none" else balance
        data = (REPO_ROOT / data_root) if data_root else next((REPO_ROOT / "data" / n for n in ("chest_Xray", "chest_xray")
                     if (REPO_ROOT / "data" / n).exists()), None)
        if data is None:
            raise FileNotFoundError("Dataset pneumonia absent — voir docs/INSTALL.md")
        if not data.exists():
            raise FileNotFoundError(f"Dataset préparé introuvable : {data}")
        
        n_classes = _n_classes_for_label_mode(label_mode)
        
        train_ds, train_indices = _streaming_split(
            data / "train", image_size, label_mode, train_limit, augment, bal, 42
        )
        test_ds, test_indices = _streaming_split(
            data / "test", image_size, label_mode, test_limit, False, None, 42
        )
        with self._lock:
            self._set_status_locked("running", "Entraînement streaming batché")
            self._set_step_progress_locked(
                "preparation",
                1,
                f"Index prêt : train={len(train_indices)} images ; test={len(test_indices)} images.",
            )
            self._set_step_locked("training", "running", "Décodage et entraînement par mini-batch.")
        self._emit("state", message="Index des images prêt.")

        label_names = _label_names_for_mode(label_mode)

        try:
            import base64 as _b64
            import io as _io

            from PIL import Image as _Image

            samples = []
            seen: set[int] = set()
            for Xb, yb, _done, _total in _iter_split_batches(train_ds, train_indices, 1, "preview"):
                label = int(yb[0])
                if label in seen:
                    continue
                seen.add(label)
                arr = (_np.clip(Xb[0, 0], 0.0, 1.0) * 255).astype("uint8")
                buf = _io.BytesIO()
                _Image.fromarray(arr, "L").save(buf, format="PNG")
                samples.append({
                    "image": "data:image/png;base64," + _b64.b64encode(buf.getvalue()).decode(),
                    "label": label_names.get(label, "?"),
                })
                if len(samples) >= n_classes:
                    break
            with self._lock:
                self._session["sample_images"] = samples
        except Exception:
            pass

        net = build_fast_pneumonia_net(image_size, n_classes, device=device, architecture=architecture)
        device = getattr(net, "device", "cpu")
        _flog(f"[fast] streaming train={len(train_indices)} test={len(test_indices)} device={device} - go")

        def _is_cuda_oom(exc: BaseException) -> bool:
            text = f"{type(exc).__name__}: {exc}".lower()
            return "out_of_memory" in text or "out of memory" in text or "cuda_error_out_of_memory" in text

        def _free_device_memory() -> None:
            xp = getattr(net, "xp", None)
            if xp is None or getattr(xp, "__name__", "") != "cupy":
                return
            try:
                xp.get_default_memory_pool().free_all_blocks()
                xp.get_default_pinned_memory_pool().free_all_blocks()
            except Exception:
                pass

        def _train_batch_resilient(Xb, yb, lr_value: float) -> float:
            try:
                return float(net.train_batch(Xb, yb, learning_rate=lr_value))
            except Exception as exc:
                if not _is_cuda_oom(exc):
                    raise
                _free_device_memory()
                if len(yb) <= 1:
                    raise RuntimeError(
                        "Mémoire GPU insuffisante même pour une seule image. "
                        f"Réduis la taille cible de la préparation (actuel: {image_size}px), "
                        "ou utilise NumPy CPU."
                    ) from exc
                mid = max(1, len(yb) // 2)
                _flog(
                    f"[gpu oom] batch de {len(yb)} trop grand ; retry en sous-batches "
                    f"{mid}+{len(yb) - mid}."
                )
                left = _train_batch_resilient(Xb[:mid], yb[:mid], lr_value)
                right = _train_batch_resilient(Xb[mid:], yb[mid:], lr_value)
                return float((left * mid + right * (len(yb) - mid)) / len(yb))

        def _predict_resilient(Xb):
            try:
                return net.predict_proba(Xb)
            except Exception as exc:
                if not _is_cuda_oom(exc):
                    raise
                _free_device_memory()
                if len(Xb) <= 1:
                    raise RuntimeError(
                        "Mémoire GPU insuffisante pour évaluer une seule image. "
                        f"Réduis la taille cible de la préparation (actuel: {image_size}px)."
                    ) from exc
                mid = max(1, len(Xb) // 2)
                _flog(
                    f"[gpu oom] batch d'évaluation de {len(Xb)} trop grand ; retry en sous-batches."
                )
                return _np.concatenate([_predict_resilient(Xb[:mid]), _predict_resilient(Xb[mid:])], axis=0)

        best_acc = -1.0
        saved_best = False
        for ep in range(total_epochs):
            if self._stop_flag and self._stop_flag.is_set():
                break
            lr = learning_rate * (lr_decay ** ep)
            t0 = _t.monotonic()
            epoch_indices = list(train_indices)
            _np.random.default_rng(42 + ep).shuffle(epoch_indices)
            train_loss_sum = 0.0
            train_seen = 0

            for Xb, yb, done, total in _iter_split_batches(
                train_ds, epoch_indices, batch_size, "train"
            ):
                if self._stop_flag and self._stop_flag.is_set():
                    break
                loss_batch = _train_batch_resilient(Xb, yb, lr)
                train_loss_sum += loss_batch * len(yb)
                train_seen += len(yb)
                decode_pct = int((done / max(total, 1)) * 80)
                global_pct = int(((ep + (done / max(total, 1))) / max(total_epochs, 1)) * 100)
                with self._lock:
                    self._session["current_epoch"] = ep + 1
                    self._session["current_step"] = done
                    self._session["current_loss"] = float(loss_batch)
                    self._session["progress_pct"] = global_pct
                    self._set_step_progress_locked(
                        "preparation",
                        decode_pct,
                        f"Epoch {ep + 1}/{total_epochs}: train {done}/{total} images décodées par batch.",
                    )
                    self._set_step_progress_locked(
                        "training",
                        global_pct,
                        f"Epoch {ep + 1}/{total_epochs}: batch {done}/{total}, loss={loss_batch:.4f}.",
                    )
                if done == total or done % max(batch_size * 10, 1) == 0:
                    self._emit("state", message=f"Décodage train {done}/{total}")

            dt = max(_t.monotonic() - t0, 1e-9)
            correct = 0
            test_seen = 0
            for Xb, yb, done, total in _iter_split_batches(
                test_ds, test_indices, max(batch_size, 32), "test"
            ):
                proba = _predict_resilient(Xb)
                pred = _predict_labels_from_proba(
                    proba, n_classes, decision_threshold_enabled, decision_threshold
                )
                correct += int((pred == yb).sum())
                test_seen += len(yb)
                decode_pct = 80 + int((done / max(total, 1)) * 18)
                with self._lock:
                    self._set_step_progress_locked(
                        "preparation",
                        decode_pct,
                        f"Epoch {ep + 1}/{total_epochs}: test {done}/{total} images décodées par batch.",
                    )
                if done == total:
                    self._emit("state", message=f"Décodage test {done}/{total}")

            acc = float(correct / max(test_seen, 1))
            loss = float(train_loss_sum / max(train_seen, 1))
            speed = train_seen / dt
            with self._lock:
                self._session["current_epoch"] = ep + 1
                self._session["completed_epochs"] = ep + 1
                self._session["epoch_losses"].append(loss)
                self._session["epoch_accuracies"].append(acc)
                self._session["progress_pct"] = int((ep + 1) / max(total_epochs, 1) * 100)
                self._set_step_progress_locked(
                    "preparation",
                    99 if ep + 1 < total_epochs else 100,
                    f"Dernier décodage batch terminé pour epoch {ep + 1}/{total_epochs}.",
                )
                self._set_step_progress_locked(
                    "training",
                    self._session["progress_pct"],
                    f"Époque {ep + 1}/{total_epochs} terminée.",
                )
            _flog(f"[epoch {ep + 1}/{total_epochs}] loss={loss:.4f} "
                  f"test_acc={acc * 100:.2f}% ({speed:.0f} img/s, {device})")

            if save_path and acc > best_acc:
                best_acc = acc
                net.save(save_path)
                saved_best = True
                _flog(f"[best] epoch {ep + 1} test_acc={acc * 100:.2f}% - meilleur, sauvegardé")
            self._emit("epoch_end", data={"epoch": ep})

        stopped = bool(self._stop_flag and self._stop_flag.is_set())
        with self._lock:
            self._set_step_locked("preparation", "completed", "Décodage batch terminé.")
            if stopped:
                self._set_step_locked("training", "stopped", "Entraînement arrêté.")
            else:
                self._set_step_locked("training", "completed", "Toutes les époques batchées sont terminées.")
                self._set_step_locked("evaluation", "completed", "Accuracy test calculée par batches.")
            if save_path:
                self._set_step_locked("saving", "running", "Sauvegarde du meilleur checkpoint.")
                if not saved_best:
                    net.save(save_path)
                try:
                    pi = load_model(save_path)
                    set_model_cache(pi, save_path, backend_from_network(pi))
                except Exception:
                    clear_model_cache()
                self._append_log_locked(
                    f"[{'stopped' if stopped else 'done'}] meilleur test_acc="
                    f"{max(best_acc, 0) * 100:.2f}% sauvegardé -> {save_path}.json")
                self._set_step_locked("saving", "completed", "Meilleur checkpoint sauvegardé.")
            if not stopped:
                self._session["progress_pct"] = 100
                self._complete_open_steps_locked()
            self._record_result_from_session_locked(status="stopped" if stopped else "completed")
            self._set_status_locked(
                "stopped" if stopped else "completed",
                "Entraînement arrêté" if stopped else "Entraînement terminé")
        self._emit("stopped" if stopped else "completed", message=self._message)
        return

    def _record_result_from_session_locked(self, *, status: str, duration_sec: float | None = None) -> None:
        accuracies = list(self._session.get("epoch_accuracies", []))
        losses = list(self._session.get("epoch_losses", []))
        try:
            record_training_result({
                "name": self._session.get("save_path") or f"{self._session.get('algorithm')} run",
                "algorithm": self._session.get("algorithm", "custom_cnn"),
                "backend": self._session.get("backend_name"),
                "dataset": self._session.get("dataset"),
                "prepared_dataset_id": self._session.get("prepared_dataset_id"),
                "image_size": self._session.get("pneumonia_image_size"),
                "label_mode": self._session.get("pneumonia_label_mode"),
                "decision_threshold_enabled": self._session.get("cnn_decision_threshold_enabled", False),
                "decision_threshold": self._session.get("cnn_decision_threshold", 0.5),
                "epochs": self._session.get("completed_epochs") or self._session.get("total_epochs"),
                "batch_size": self._session.get("batch_size"),
                "learning_rate": self._session.get("learning_rate"),
                "save_path": self._session.get("save_path"),
                "status": status,
                "best_accuracy": max(accuracies) if accuracies else None,
                "final_accuracy": accuracies[-1] if accuracies else None,
                "final_loss": losses[-1] if losses else None,
                "duration_sec": duration_sec,
                "settings": self._build_training_meta_locked(),
            })
        except Exception as exc:
            self._append_log_locked(f"[results] impossible d'enregistrer le resultat: {exc}")

    def _run_streaming_numba_pneumonia_training(
        self,
        *,
        image_size: int,
        augment: bool,
        balance: str,
        label_mode: str,
        total_epochs: int,
        start_epoch: int,
        batch_size: int,
        train_limit: int | None,
        test_limit: int | None,
        learning_rate: float,
        lr_decay: float,
        save_path: str,
        data_root: str | None = None,
        resuming: bool = False,
        architecture: str = "compact",
        decision_threshold_enabled: bool = False,
        decision_threshold: float = 0.5,
    ) -> None:
        """Train the historical Numba CNN without preloading the full X-ray set."""
        import time as _t

        import numpy as _np

        from scripts.train_fast import _iter_split_batches, _streaming_split

        def _flog(line: str) -> None:
            with self._lock:
                self._append_log_locked(line)
            self._emit("log", message=line)

        with self._lock:
            self._set_status_locked("running", "Indexation des radiographies...")
            self._set_step_locked("initialisation", "running", "Verification du backend Numba/CUDA.")
        self._emit("state", message="Initialisation Numba")

        try:
            cnn_root_text = str(REPO_ROOT / "cnn")
            sys.path[:] = [entry for entry in sys.path if entry != cnn_root_text]
            shadowed_numba = sys.modules.get("numba")
            shadowed_file = getattr(shadowed_numba, "__file__", "") if shadowed_numba is not None else ""
            if shadowed_file and str(Path(shadowed_file).resolve()).startswith(str((REPO_ROOT / "cnn").resolve())):
                del sys.modules["numba"]
            from numba import cuda

            if not cuda.is_available():
                raise RuntimeError(
                    "Backend Numba demande, mais CUDA n'est pas disponible. "
                    "Verifie le driver NVIDIA, le CUDA Toolkit et l'installation de numba."
                )
            cuda.current_context()
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Backend Numba demande, mais le package Python 'numba' n'est pas installe "
                "dans l'interpreteur qui lance l'API. Installe les requirements dans cette venv."
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                "Backend Numba demande, mais le GPU CUDA n'est pas utilisable. "
                "Aucun fallback CPU n'est applique."
            ) from exc

        backend_module = train_mnist.load_backend(backend="numba")
        n_classes = _n_classes_for_label_mode(label_mode)
        network = self._network if (resuming and self._network is not None) else train_cnn.build_pneumonia_network(
            backend_module,
            image_size=image_size,
            n_classes=n_classes,
            architecture=architecture,
        )

        bal = None if balance == "none" else balance
        data = (REPO_ROOT / data_root) if data_root else next(
            (REPO_ROOT / "data" / name for name in ("chest_Xray", "chest_xray")
             if (REPO_ROOT / "data" / name).exists()),
            None,
        )
        if data is None:
            raise FileNotFoundError("Dataset pneumonia absent - voir docs/INSTALL.md")
        if not data.exists():
            raise FileNotFoundError(f"Dataset prepare introuvable : {data}")

        with self._lock:
            self._set_step_locked("initialisation", "completed", "Backend Numba/CUDA pret.")
            self._set_step_locked("preparation", "running", "Indexation du dataset sans chargement complet en RAM.")

        train_ds, train_indices = _streaming_split(
            data / "train", image_size, label_mode, train_limit, augment, bal, 42
        )
        test_ds, test_indices = _streaming_split(
            data / "test", image_size, label_mode, test_limit, False, None, 42
        )
        if not train_indices:
            raise ValueError("Aucune image train disponible pour l'entrainement Numba.")
        if not test_indices:
            raise ValueError("Aucune image test disponible pour l'evaluation Numba.")

        def _one_hot_batch(labels) -> list[list[float]]:
            return [
                [1.0 if c == int(label) else 0.0 for c in range(n_classes)]
                for label in labels
            ]

        def _as_legacy_samples(batch) -> list:
            return [sample.tolist() for sample in batch]

        def _sync_cuda() -> None:
            try:
                cuda.synchronize()
            except Exception:
                pass

        def _evaluate_stream(indices, max_samples: int | None = None) -> float:
            selected = list(indices)
            if max_samples is not None:
                selected = selected[:max_samples]
            correct = 0
            seen = 0
            eval_batch = max(1, min(batch_size, 32))
            for Xb, yb, done, total in _iter_split_batches(test_ds, selected, eval_batch, "test"):
                for sample, label in zip(Xb, yb):
                    predicted = _predict_label_from_output(
                        network.predict(sample.tolist()),
                        n_classes,
                        decision_threshold_enabled,
                        decision_threshold,
                    )
                    correct += int(predicted == int(label))
                    seen += 1
                with self._lock:
                    self._set_step_progress_locked(
                        "preparation",
                        80 + int((done / max(total, 1)) * 18),
                        f"Evaluation: {done}/{total} images decodees par batch.",
                    )
                _sync_cuda()
            return float(correct / max(seen, 1))

        try:
            import base64 as _b64
            import io as _io

            from PIL import Image as _Image

            samples = []
            seen_labels: set[int] = set()
            for Xb, yb, _done, _total in _iter_split_batches(train_ds, train_indices, 1, "preview"):
                label = int(yb[0])
                if label in seen_labels:
                    continue
                seen_labels.add(label)
                arr = (_np.clip(Xb[0, 0], 0.0, 1.0) * 255).astype("uint8")
                buf = _io.BytesIO()
                _Image.fromarray(arr, "L").save(buf, format="PNG")
                samples.append({
                    "image": "data:image/png;base64," + _b64.b64encode(buf.getvalue()).decode(),
                    "label": _label_names_for_mode(label_mode).get(label, "?"),
                })
                if len(samples) >= n_classes:
                    break
            with self._lock:
                self._session["sample_images"] = samples
        except Exception:
            pass

        with self._lock:
            self._set_step_progress_locked(
                "preparation",
                1,
                f"Index pret : train={len(train_indices)} images ; test={len(test_indices)} images.",
            )
            self._set_step_locked("training", "running", "Entrainement Numba par mini-batches streamés.")
            self._set_status_locked("running", "Entrainement Numba streaming")
        _flog(
            f"[numba streaming] train={len(train_indices)} test={len(test_indices)} "
            f"batch_size={batch_size} image_size={image_size}"
        )

        best_acc = -1.0
        best_epoch_loss = self._session.get("best_epoch_loss", float("inf"))
        patience_counter = self._session.get("patience_counter", 0)
        final_event = "completed"

        for ep in range(start_epoch, total_epochs):
            if (self._stop_flag and self._stop_flag.is_set()) or (
                self._pause_flag and self._pause_flag.is_set()
            ):
                break

            lr = learning_rate * (lr_decay ** max(ep - start_epoch, 0))
            epoch_indices = list(train_indices)
            if self._session.get("shuffle", True):
                random.Random(42 + ep).shuffle(epoch_indices)

            with self._lock:
                self._session["current_epoch"] = ep + 1
                self._session["current_step"] = 0
                self._session["step_losses"].append([])
                self._session["step_accuracies"].append([])
                self._session["step_speeds"].append([])
                self._session["current_step_losses"] = []
                self._session["current_step_accuracies"] = []
                self._session["current_step_speeds"] = []
                self._append_log_locked(f"[epoch {ep + 1}/{total_epochs}] lr={lr:.6f}")
            self._emit("epoch_start", data={"epoch": ep})

            t0 = _t.monotonic()
            loss_sum = 0.0
            seen = 0
            last_loss = 0.0

            for Xb, yb, done, total in _iter_split_batches(
                train_ds, epoch_indices, max(1, batch_size), "train"
            ):
                if (self._stop_flag and self._stop_flag.is_set()) or (
                    self._pause_flag and self._pause_flag.is_set()
                ):
                    break

                batch_loss: list[float] = []

                def _batch_epoch_end(_epoch: int, mean_loss: float, _lr: float) -> float:
                    batch_loss.append(float(mean_loss))
                    return _lr

                network.train(
                    dataset=_as_legacy_samples(Xb),
                    true_labels=_one_hot_batch(yb),
                    epochs=1,
                    learning_rate=lr,
                    on_epoch_end=_batch_epoch_end,
                    batch_size=max(1, min(batch_size, len(yb))),
                    shuffle=False,
                )
                _sync_cuda()

                last_loss = float(batch_loss[-1]) if batch_loss else last_loss
                loss_sum += last_loss * len(yb)
                seen += len(yb)
                elapsed = max(_t.monotonic() - t0, 1e-9)
                speed = seen / elapsed
                global_pct = int(((ep - start_epoch + (done / max(total, 1))) / max(total_epochs - start_epoch, 1)) * 100)

                with self._lock:
                    self._session["last_step"] = done
                    self._session["current_step"] = done
                    self._session["current_loss"] = last_loss
                    self._session["current_speed"] = round(speed, 2)
                    self._session["progress_pct"] = global_pct
                    self._session["current_step_losses"].append(last_loss)
                    self._session["current_step_speeds"].append(round(speed, 2))
                    self._set_step_progress_locked(
                        "preparation",
                        int((done / max(total, 1)) * 80),
                        f"Epoch {ep + 1}/{total_epochs}: train {done}/{total} images decodees par batch.",
                    )
                    self._set_step_progress_locked(
                        "training",
                        global_pct,
                        f"Epoch {ep + 1}/{total_epochs}: batch {done}/{total}, loss={last_loss:.4f}.",
                    )
                if done == total or done % max(batch_size * 10, 1) == 0:
                    self._emit("state", message=f"Numba train {done}/{total}")

            paused_now = self._pause_flag.is_set() if self._pause_flag is not None else False
            stopped_now = self._stop_flag.is_set() if self._stop_flag is not None else False
            if paused_now or stopped_now:
                break

            mean_loss = float(loss_sum / max(seen, 1))
            probe_acc = _evaluate_stream(test_indices, max_samples=min(PROBE_MAX_SAMPLES, len(test_indices)))
            progress_pct = int(((ep + 1) / max(total_epochs, 1)) * 100)

            if mean_loss < best_epoch_loss:
                best_epoch_loss = mean_loss
                patience_counter = 0
            else:
                patience_counter += 1

            with self._lock:
                self._session["completed_epochs"] = ep + 1
                self._session["epoch_losses"].append(mean_loss)
                self._session["epoch_accuracies"].append(probe_acc)
                self._session["best_epoch_loss"] = best_epoch_loss
                self._session["patience_counter"] = patience_counter
                self._session["progress_pct"] = progress_pct
                self._set_step_progress_locked(
                    "training",
                    progress_pct,
                    f"Epoque {ep + 1}/{total_epochs} terminee.",
                )
                self._append_log_locked(
                    f"[epoch {ep + 1}/{total_epochs}] mean_loss={mean_loss:.4f} "
                    f"test_probe_acc={probe_acc * 100:.2f}%"
                )
            self._emit("epoch_end", data={"epoch": ep})

            if save_path and probe_acc > best_acc:
                best_acc = probe_acc
                with self._lock:
                    meta = self._build_training_meta_locked()
                save_training_state(network, save_path, training_meta=meta)
                _flog(f"[best] epoch {ep + 1} test_probe_acc={probe_acc * 100:.2f}% - sauvegarde")

            if self._session.get("early_stop_patience", 0) > 0 and patience_counter >= self._session["early_stop_patience"]:
                _flog(
                    f"[early stop] no improvement for {patience_counter} epochs "
                    f"(best={best_epoch_loss:.4f})."
                )
                break

        paused = self._pause_flag.is_set() if self._pause_flag is not None else False
        stopped = self._stop_flag.is_set() if self._stop_flag is not None else False

        final_test_acc: float | None = None
        if not paused and not stopped:
            with self._lock:
                self._set_step_locked("evaluation", "running", "Evaluation finale streaming sur le test.")
            final_test_acc = _evaluate_stream(test_indices, max_samples=None)

        with self._lock:
            self._network = network
            if save_path:
                set_model_cache(network, save_path, backend_from_network(network))

            if paused:
                self._set_step_locked("training", "stopped", "Entrainement mis en pause.")
                self._session["is_paused"] = True
                if save_path:
                    self._set_step_locked("saving", "running", "Sauvegarde du checkpoint de pause.")
                    meta = self._build_training_meta_locked()
                    save_training_state(network, save_path, training_meta=meta)
                    self._append_log_locked(f"[paused] saved {save_path}.json")
                    self._set_step_locked("saving", "completed", "Checkpoint de pause sauvegarde.")
                self._set_status_locked("paused", "Entrainement en pause")
                final_event = "paused"
            elif stopped:
                self._set_step_locked("training", "stopped", "Entrainement arrete.")
                if save_path:
                    self._set_step_locked("saving", "running", "Sauvegarde du checkpoint d'arret.")
                    meta = self._build_training_meta_locked()
                    save_training_state(network, save_path, training_meta=meta)
                    self._append_log_locked(f"[stopped] saved {save_path}.json")
                    self._set_step_locked("saving", "completed", "Checkpoint d'arret sauvegarde.")
                self._set_status_locked("stopped", "Entrainement arrete")
                final_event = "stopped"
            else:
                self._set_step_locked("training", "completed", "Toutes les epoques Numba streaming sont terminees.")
                if final_test_acc is not None:
                    self._append_log_locked(f"[final test] accuracy={final_test_acc * 100:.2f}%")
                self._set_step_locked("evaluation", "completed", "Evaluation finale calculee par batches.")
                if save_path:
                    self._set_step_locked("saving", "running", "Sauvegarde du checkpoint final.")
                    meta = self._build_training_meta_locked()
                    save_training_state(network, save_path, training_meta=meta)
                    self._append_log_locked(f"[done] saved {save_path}.json")
                    self._set_step_locked("saving", "completed", "Checkpoint final sauvegarde.")
                self._session["progress_pct"] = 100
                self._complete_open_steps_locked()
                self._set_status_locked("completed", "Entrainement termine")

        self._emit(final_event, message=self._message)

    def _train_worker(self, payload: dict[str, Any]) -> None:
        with self._lock:
            epochs = int(payload["epochs"])
            learning_rate = float(payload["learning_rate"])
            lr_decay = float(payload["lr_decay"])
            train_limit_val = None if int(payload["train_limit"]) == 0 else int(payload["train_limit"])
            test_limit_val = None if int(payload["test_limit"]) == 0 else int(payload["test_limit"])
            checkpoint_every = int(payload["checkpoint_every"])
            early_stop_patience = int(payload["early_stop_patience"])
            lr_reduce_patience = int(payload.get("lr_reduce_patience", 0))
            lr_reduce_factor = float(payload.get("lr_reduce_factor", 0.5))
            batch_size = int(payload.get("batch_size", 1))
            shuffle = bool(payload.get("shuffle", True))
            save_path = str(payload["save_base_path"]).strip()
            backend = str(payload["backend"])
            resume_from_disk = bool(payload.get("resume_from_disk", False))

            dataset_choice = str(payload.get("dataset", "mnist"))
            algorithm = str(payload.get("algorithm", "custom_cnn"))
            mlp_hidden_size = int(payload.get("mlp_hidden_size", 32))
            pneumonia_augment = bool(payload.get("pneumonia_augment", False))
            pneumonia_balance = str(payload.get("pneumonia_balance", "none"))
            pneumonia_image_size = int(payload.get("pneumonia_image_size", 64))
            pneumonia_label_mode = str(payload.get("pneumonia_label_mode", "binary"))
            cnn_decision_threshold_enabled = bool(payload.get("cnn_decision_threshold_enabled", False))
            cnn_decision_threshold = max(0.0, min(1.0, float(payload.get("cnn_decision_threshold", 0.5))))
            cnn_architecture = train_cnn.normalize_cnn_architecture(payload.get("cnn_architecture"))
            prepared_dataset_id = payload.get("prepared_dataset_id")
            prepared_dataset = get_prepared_dataset(str(prepared_dataset_id)) if prepared_dataset_id else None
            prepared_dataset_root: str | None = None
            if prepared_dataset is not None:
                resize_cfg = prepared_dataset.get("resize", {})
                pneumonia_image_size = int(resize_cfg.get("target_size") or pneumonia_image_size)
                pneumonia_label_mode = str(prepared_dataset.get("label_mode") or pneumonia_label_mode)
                pneumonia_balance = str(prepared_dataset.get("balance") or pneumonia_balance)
                pneumonia_augment = False
                prepared_dataset_root = str(prepared_dataset.get("dataset_path") or "")
            self._session["steps"] = self._training_steps(dataset_choice)
            self._set_step_locked("initialisation", "running", "Lecture des paramètres d'entraînement.")
            if prepared_dataset is not None:
                self._append_log_locked(
                    f"[data] préparation sélectionnée: {prepared_dataset.get('name')} "
                    f"(id={prepared_dataset.get('id')}, image_size={pneumonia_image_size}, "
                    f"balance={pneumonia_balance}, dataset={prepared_dataset_root})"
                )
            if dataset_choice == "pneumonia":
                train_cnn.validate_pneumonia_image_size(pneumonia_image_size, cnn_architecture)

            resuming = False
            start_epoch = 0
            start_step = 0
            disk_resume_error: str | None = None

            if resume_from_disk and save_path:
                try:
                    session_json = str(Path(save_path).with_suffix(".json"))
                    network, meta = load_training_state(session_json, backend=backend)
                    self._restore_session_from_meta_locked(meta)
                    self._network = network
                    set_model_cache(network, session_json, self._session["backend_name"] or backend)
                    start_epoch = self._session["completed_epochs"]
                    start_step = self._session["last_step"]
                    self._session["total_epochs"] = start_epoch + epochs
                    resuming = True
                except Exception as exc:  # pragma: no cover - IO/env dependent
                    disk_resume_error = str(exc)

            if not resuming and self._session["is_paused"] and self._network is not None:
                start_epoch = self._session["completed_epochs"]
                start_step = self._session["last_step"]
                self._session["total_epochs"] = start_epoch + epochs
                resuming = True

            if not resuming:
                self._reset_session_locked()
                self._session["steps"] = self._training_steps(dataset_choice)
                self._session["total_epochs"] = epochs
                self._session["backend_name"] = backend
                self._session["algorithm"] = algorithm
                self._session["mlp_hidden_size"] = mlp_hidden_size
                self._session["dataset"] = dataset_choice
                self._session["learning_rate"] = learning_rate
                self._session["lr_decay"] = lr_decay
                self._session["train_limit"] = train_limit_val
                self._session["test_limit"] = test_limit_val
                self._session["save_path"] = save_path
                self._session["checkpoint_every"] = checkpoint_every
                self._session["early_stop_patience"] = early_stop_patience
                self._session["lr_reduce_patience"] = lr_reduce_patience
                self._session["lr_reduce_factor"] = lr_reduce_factor
                self._session["batch_size"] = batch_size
                self._session["shuffle"] = shuffle
                self._session["prepared_dataset_id"] = prepared_dataset_id
                self._session["pneumonia_image_size"] = pneumonia_image_size
                self._session["pneumonia_label_mode"] = pneumonia_label_mode
                self._session["cnn_decision_threshold_enabled"] = cnn_decision_threshold_enabled
                self._session["cnn_decision_threshold"] = cnn_decision_threshold
                self._session["cnn_architecture"] = cnn_architecture

            s_backend = self._session["backend_name"] or backend
            s_lr = self._session["learning_rate"]
            s_lr_decay = self._session["lr_decay"]
            s_train_limit = self._session["train_limit"]
            s_test_limit = self._session["test_limit"]
            s_save_path = self._session["save_path"]
            s_ckpt_every = self._session["checkpoint_every"]
            s_es_patience = self._session["early_stop_patience"]
            s_lr_reduce_patience = self._session.get("lr_reduce_patience", 0)
            s_lr_reduce_factor = self._session.get("lr_reduce_factor", 0.5)
            s_batch_size = self._session.get("batch_size", 1)
            s_shuffle = self._session.get("shuffle", True)
            s_algorithm = self._session.get("algorithm", "custom_cnn")
            s_cnn_architecture = self._session.get("cnn_architecture", train_cnn.DEFAULT_CNN_ARCHITECTURE)
            s_threshold_enabled = bool(self._session.get("cnn_decision_threshold_enabled", False))
            s_threshold = float(self._session.get("cnn_decision_threshold", 0.5))
            s_mlp_hidden_size = self._session.get("mlp_hidden_size", 32)
            total_epochs = self._session["total_epochs"]

            self._session["is_paused"] = False
            self._set_step_locked("initialisation", "completed", "Paramètres validés.")
            self._set_step_locked("preparation", "running", "Chargement et préparation des images.")
            self._session["current_epoch"] = start_epoch
            self._session["current_step"] = start_step
            self._session["current_loss"] = None

            dataset_total = (
                PNEUMONIA_TRAIN_SAMPLES if dataset_choice == "pneumonia" else MNIST_TRAIN_SAMPLES
            )
            total_steps_per_epoch = (
                dataset_total
                if s_train_limit is None
                else min(max(int(s_train_limit), 0), dataset_total)
            )
            remaining = max(total_epochs - start_epoch, 0)
            initial_offset = min(max(start_step, 0), total_steps_per_epoch) if remaining > 0 else 0
            self._running_total_steps = max(remaining * total_steps_per_epoch - initial_offset, 0)
            self._running_global_steps = 0
            self._update_progress_locked()

            if disk_resume_error is not None:
                self._append_log_locked(
                    "[resume] disk checkpoint load failed; starting a new run. "
                    f"Raison : {disk_resume_error}"
                )

            action = "resume" if resuming else "start"
            self._append_log_locked(
                f"[{action}] backend={s_backend} epochs={start_epoch}->{total_epochs} "
                f"lr={s_lr} lr_decay={s_lr_decay} train_limit={s_train_limit} "
                f"test_limit={s_test_limit} step={start_step}"
            )

            epoch_losses = self._session["epoch_losses"]
            epoch_accuracies = self._session["epoch_accuracies"]
            best_epoch_loss = self._session["best_epoch_loss"]
            patience_counter = self._session["patience_counter"]

        self._emit("log", message="Configuration de l'entraînement terminée")

        loss_history: list[float] = []
        running_loss_sum = 0.0
        current_first_step = 0
        current_epoch_total_steps = 1
        step_log_interval = 1
        probe_interval_steps = 1
        lr_plateau_counter = 0
        current_lr = [s_lr]  # mutable box so on_epoch_end closure can update it
        _last_step_time: list[float] = [0.0]  # mutable box for timing

        def on_epoch_end(epoch: int, mean_loss: float, lr: float) -> float | None:
            """Called by the network after every epoch.

            Handles:
            - mean epoch loss bookkeeping & SSE emission
            - early stopping (s_es_patience)
            - ReduceLROnPlateau (s_lr_reduce_patience / s_lr_reduce_factor)

            Returns the new learning rate, or ``None`` to abort training.
            """
            nonlocal best_epoch_loss, patience_counter, lr_plateau_counter

            acc = _evaluate_with_decision(monitor_dataset, monitor_raw)

            with self._lock:
                self._session["last_step"] = 0
                self._session["completed_epochs"] = epoch + 1
                epoch_losses.append(float(mean_loss))
                epoch_accuracies.append(float(acc))
                self._append_log_locked(
                    f"[epoch {epoch + 1}/{total_epochs}] mean_loss={mean_loss:.4f} "
                    f"{monitor_name}_acc={acc * 100:.2f}%"
                )

            # --- Early stopping ---
            if s_es_patience > 0:
                if mean_loss < best_epoch_loss:
                    best_epoch_loss = mean_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= s_es_patience:
                        with self._lock:
                            self._append_log_locked(
                                f"[early stop] no improvement for {patience_counter} epochs "
                                f"(best={best_epoch_loss:.4f})."
                            )
                            self._session["best_epoch_loss"] = best_epoch_loss
                            self._session["patience_counter"] = patience_counter
                        self._emit("epoch_end", data={"epoch": epoch})
                        return None  # signals the nn to abort

            # --- ReduceLROnPlateau ---
            new_lr = lr
            if s_lr_reduce_patience > 0:
                if mean_loss < best_epoch_loss:
                    lr_plateau_counter = 0
                else:
                    lr_plateau_counter += 1
                    if lr_plateau_counter >= s_lr_reduce_patience:
                        new_lr = lr * s_lr_reduce_factor
                        lr_plateau_counter = 0
                        with self._lock:
                            self._session["learning_rate"] = new_lr
                            self._append_log_locked(
                                f"[lr_reduce] plateau for {s_lr_reduce_patience} epochs "
                                f"— lr {lr:.6f} → {new_lr:.6f}"
                            )

            # Update best loss *after* both checks so both share the same threshold
            if mean_loss < best_epoch_loss:
                best_epoch_loss = mean_loss

            with self._lock:
                self._session["best_epoch_loss"] = best_epoch_loss
                self._session["patience_counter"] = patience_counter

            current_lr[0] = new_lr

            if s_save_path and s_ckpt_every > 0 and (epoch + 1) % s_ckpt_every == 0:
                with self._lock:
                    meta = self._build_training_meta_locked()
                ckpt_path = f"{s_save_path}_ep{epoch + 1}"
                save_training_state(network, ckpt_path, training_meta=meta)
                with self._lock:
                    self._append_log_locked(f"[checkpoint] saved {ckpt_path}.json")

            self._emit("epoch_end", data={"epoch": epoch})
            return new_lr
        probe_dataset: list[Any] = []
        probe_labels: list[int] = []
        monitor_dataset: list[Any] = []
        monitor_raw: list[int] = []
        monitor_name = "test"
        final_test_dataset: list[Any] = []
        final_test_raw: list[int] = []
        network = None

        def _evaluate_with_decision(dataset: list[Any], labels: list[int]) -> float:
            if not dataset:
                return 0.0
            n_classes = _n_classes_for_label_mode(pneumonia_label_mode) if dataset_choice == "pneumonia" else 10
            correct = 0
            for sample, label in zip(dataset, labels):
                out = network.predict(sample)
                pred = _predict_label_from_output(out, n_classes, s_threshold_enabled, s_threshold)
                correct += int(pred == label)
            return correct / max(len(labels), 1)

        def on_step(epoch: int, step: int, total_steps: int, loss: float) -> bool:
            nonlocal running_loss_sum
            now = time.monotonic()
            elapsed = now - _last_step_time[0] if _last_step_time[0] > 0 else 0.0
            speed = round(1.0 / elapsed, 2) if elapsed > 0 else None
            _last_step_time[0] = now

            loss_history.append(float(loss))
            running_loss_sum += float(loss)
            with self._lock:
                self._session["last_step"] = step + 1
                if self._session["step_losses"]:
                    self._session["step_losses"][-1].append(float(loss))
                self._session["current_step_losses"].append(float(loss))
                self._session["current_epoch"] = epoch + 1
                self._session["current_step"] = step + 1
                self._session["current_loss"] = float(loss)
                self._running_global_steps += 1
                self._update_progress_locked()
                if speed is not None:
                    self._session["current_speed"] = speed
                    if self._session.get("step_speeds") and self._session["step_speeds"]:
                        self._session["step_speeds"][-1].append(speed)
                    self._session["current_step_speeds"].append(speed)

                stop_flag = self._stop_flag.is_set() if self._stop_flag is not None else False
                pause_flag = self._pause_flag.is_set() if self._pause_flag is not None else False

            if stop_flag or pause_flag:
                return True

            steps_in_epoch = max(step - current_first_step + 1, 1)
            should_log_progress = (
                steps_in_epoch == 1
                or steps_in_epoch % step_log_interval == 0
                or steps_in_epoch == current_epoch_total_steps
            )
            if should_log_progress:
                running_mean_loss = running_loss_sum / max(steps_in_epoch, 1)
                probe_acc: float | None = None
                should_probe = (
                    len(probe_dataset) > 0
                    and (
                        steps_in_epoch % probe_interval_steps == 0
                        or steps_in_epoch == current_epoch_total_steps
                    )
                )
                if should_probe:
                    probe_acc = _evaluate_with_decision(probe_dataset, probe_labels)
                    with self._lock:
                        if self._session["step_accuracies"]:
                            self._session["step_accuracies"][-1].append(float(probe_acc))
                        self._session["current_step_accuracies"].append(float(probe_acc))

                log_line = (
                    f"[epoch {epoch + 1}/{total_epochs} step {steps_in_epoch}/{current_epoch_total_steps}] "
                    f"running_loss={running_mean_loss:.4f}"
                )
                if probe_acc is not None:
                    log_line += f" probe_{monitor_name}_acc={probe_acc * 100:.2f}%"

                with self._lock:
                    self._append_log_locked(log_line)
                self._emit(
                    "log",
                    message=log_line,
                    data={
                        "epoch": epoch,
                        "step": step,
                        "steps_in_epoch": steps_in_epoch,
                        "total_steps_in_epoch": current_epoch_total_steps,
                        "running_loss": running_mean_loss,
                        "probe_test_acc": probe_acc,
                        "probe_accuracy": probe_acc,
                        "probe_dataset": monitor_name,
                    },
                )

            if (step + 1) % 25 == 0 or (step + 1) == total_steps:
                self._emit(
                    "step",
                    data={
                        "epoch": epoch,
                        "step": step,
                        "total_steps": total_steps,
                        "loss": float(loss),
                    },
                )
            return False

        try:
            if dataset_choice == "pneumonia" and s_backend in {"gpu", "numpy"}:
                # Chemin batché streaming. GPU utilise CuPy/CUDA ; NumPy utilise CPU,
                # mais les deux évitent de précharger toutes les images en RAM.
                self._run_fast_gpu_training(
                    dataset_choice=dataset_choice, image_size=pneumonia_image_size,
                    augment=pneumonia_augment, balance=pneumonia_balance,
                    label_mode=pneumonia_label_mode,
                    total_epochs=total_epochs, batch_size=s_batch_size,
                    train_limit=s_train_limit, test_limit=s_test_limit,
                    learning_rate=s_lr, lr_decay=s_lr_decay, save_path=s_save_path,
                    data_root=prepared_dataset_root,
                    device="gpu" if s_backend == "gpu" else "cpu",
                    architecture=s_cnn_architecture,
                    decision_threshold_enabled=s_threshold_enabled,
                    decision_threshold=s_threshold,
                )
                return

            # s_backend ∈ {"python", "numpy", "numba"} — load_backend route les 3.
            if dataset_choice == "pneumonia" and s_backend == "numba":
                self._run_streaming_numba_pneumonia_training(
                    image_size=pneumonia_image_size,
                    augment=pneumonia_augment,
                    balance=pneumonia_balance,
                    label_mode=pneumonia_label_mode,
                    total_epochs=total_epochs,
                    start_epoch=start_epoch,
                    batch_size=s_batch_size,
                    train_limit=s_train_limit,
                    test_limit=s_test_limit,
                    learning_rate=s_lr,
                    lr_decay=s_lr_decay,
                    save_path=s_save_path,
                    data_root=prepared_dataset_root,
                    resuming=resuming,
                    architecture=s_cnn_architecture,
                    decision_threshold_enabled=s_threshold_enabled,
                    decision_threshold=s_threshold,
                )
                return

            backend_module = train_mnist.load_backend(backend=s_backend)

            if dataset_choice == "mnist":
                data_dir = REPO_ROOT / "data" / "mnist"

                tr_images_path = train_mnist.resolve_mnist_path(
                    data_dir, "train-images.idx3-ubyte", "train-images-idx3-ubyte"
                )
                tr_labels_path = train_mnist.resolve_mnist_path(
                    data_dir, "train-labels.idx1-ubyte", "train-labels-idx1-ubyte"
                )
                te_images_path = train_mnist.resolve_mnist_path(
                    data_dir, "t10k-images.idx3-ubyte", "t10k-images-idx3-ubyte"
                )
                te_labels_path = train_mnist.resolve_mnist_path(
                    data_dir, "t10k-labels.idx1-ubyte", "t10k-labels-idx1-ubyte"
                )

                tr_imgs, tr_rows, tr_cols = train_mnist.read_idx_images(tr_images_path)
                tr_lbls = train_mnist.read_idx_labels(tr_labels_path)
                te_imgs, te_rows, te_cols = train_mnist.read_idx_images(te_images_path)
                te_lbls = train_mnist.read_idx_labels(te_labels_path)

                tr_dataset, tr_targets, _ = train_mnist.build_subset(
                    tr_imgs, tr_lbls, tr_rows, tr_cols, None  # full pool; epoch_limit slices per epoch
                )
                te_dataset, _, te_raw = train_mnist.build_subset(
                    te_imgs, te_lbls, te_rows, te_cols, s_test_limit
                )
                monitor_dataset = te_dataset
                monitor_raw = te_raw
                monitor_name = "test"
                if s_algorithm == "baseline":
                    from .legacy_models import BaselineWrapper
                    build_network_fn = lambda: BaselineWrapper(input_size=28*28)
                elif s_algorithm == "mlp":
                    from .legacy_models import MLPWrapper
                    build_network_fn = lambda: MLPWrapper(input_size=28*28, mlp_hidden_size=s_mlp_hidden_size)
                else:
                    build_network_fn = lambda: train_mnist.build_network(backend_module)
            elif dataset_choice == "pneumonia":
                # Loader unifie. balance="none" -> None pour PneumoniaDataset.
                bal: str | None = None if pneumonia_balance == "none" else pneumonia_balance
                prep_progress = self._make_preparation_progress_callback({
                    "train": ("train", 0, 70),
                    "validation": ("validation", 70, 85),
                    "test": ("test", 85, 98),
                })
                tr_dataset, tr_targets, _, va_dataset, _, va_raw = train_cnn.load_pneumonia_train_val(
                    image_size=pneumonia_image_size,
                    label_mode=pneumonia_label_mode,
                    augment=pneumonia_augment,
                    balance=bal,
                    train_limit=None,  # epoch_limit slice apres
                    val_ratio=0.15,
                    seed=42,
                    verbose=False,
                    progress_callback=prep_progress,
                    dataset_root=prepared_dataset_root,
                )
                monitor_dataset = va_dataset
                monitor_raw = va_raw
                monitor_name = "val"
                final_test_dataset, _, final_test_raw = train_cnn.load_pneumonia_split(
                    "test",
                    image_size=pneumonia_image_size,
                    label_mode=pneumonia_label_mode,
                    augment=False,  # jamais d'aug sur test
                    balance=None,
                    limit=s_test_limit,
                    seed=42,
                    verbose=False,
                    progress_callback=prep_progress,
                    dataset_root=prepared_dataset_root,
                )
                if s_algorithm == "baseline":
                    from .legacy_models import BaselineWrapper
                    build_network_fn = lambda: BaselineWrapper(input_size=pneumonia_image_size * pneumonia_image_size)
                elif s_algorithm == "mlp":
                    from .legacy_models import MLPWrapper
                    build_network_fn = lambda: MLPWrapper(input_size=pneumonia_image_size * pneumonia_image_size, mlp_hidden_size=s_mlp_hidden_size)
                else:
                    build_network_fn = lambda: train_cnn.build_pneumonia_network(
                        backend_module,
                        image_size=pneumonia_image_size,
                        n_classes=_n_classes_for_label_mode(pneumonia_label_mode),
                        architecture=s_cnn_architecture,
                    )
            else:
                raise ValueError(f"dataset inconnu : {dataset_choice}")

            probe_count = min(len(monitor_dataset), PROBE_MAX_SAMPLES)
            probe_dataset = monitor_dataset[:probe_count]
            probe_labels = monitor_raw[:probe_count]

            with self._lock:
                self._set_step_locked(
                    "preparation",
                    "completed",
                    f"{len(tr_dataset)} images d'entraînement prêtes ; {len(monitor_dataset)} images de validation/test prêtes.",
                )
                self._set_step_locked("training", "running", "Construction du réseau et démarrage des époques.")
            self._emit("state", message="Préparation des images terminée.")

            network = self._network if (resuming and self._network is not None) else build_network_fn()
            remaining_epochs = max(total_epochs - start_epoch, 0)

            for ep_offset in range(remaining_epochs):
                ep = start_epoch + ep_offset

                if (self._stop_flag and self._stop_flag.is_set()) or (
                    self._pause_flag and self._pause_flag.is_set()
                ):
                    break

                # Apply exponential lr_decay schedule on top of whatever
                # ReduceLROnPlateau has set so far.
                effective_lr = current_lr[0] * (s_lr_decay ** ep_offset)
                first_step = start_step if ep_offset == 0 else 0

                with self._lock:
                    self._append_log_locked(
                        f"[epoch {ep + 1}/{total_epochs}] lr={effective_lr:.6f}"
                        + (f" resume_step={first_step}" if first_step else "")
                    )
                    self._session["current_epoch"] = ep + 1
                    self._session["current_step"] = first_step
                    self._session["step_losses"].append([])
                    self._session["step_accuracies"].append([])
                    self._session["step_speeds"].append([])
                    self._session["current_step_losses"] = []
                    self._session["current_step_accuracies"] = []
                    self._session["current_step_speeds"] = []
                self._emit("epoch_start", data={"epoch": ep})

                loss_history.clear()
                running_loss_sum = 0.0
                _last_step_time[0] = 0.0
                current_first_step = first_step
                epoch_size = (
                    min(s_train_limit, len(tr_dataset)) if s_train_limit is not None else len(tr_dataset)
                )
                current_epoch_total_steps = max(epoch_size - first_step, 1)
                step_log_interval = max(1, current_epoch_total_steps // 8)
                probe_interval_steps = max(1, current_epoch_total_steps // 4)
                network.train(
                    dataset=tr_dataset,
                    true_labels=tr_targets,
                    epochs=1,
                    learning_rate=effective_lr,
                    on_step=on_step,
                    on_epoch_end=on_epoch_end,
                    start_epoch=ep,
                    start_step=first_step,
                    batch_size=s_batch_size,
                    shuffle=s_shuffle,
                    epoch_limit=s_train_limit,
                )

            paused_now = self._pause_flag.is_set() if self._pause_flag is not None else False
            stopped_now = self._stop_flag.is_set() if self._stop_flag is not None else False
            final_test_acc: float | None = None
            if (
                dataset_choice == "pneumonia"
                and not paused_now
                and not stopped_now
                and final_test_dataset
            ):
                with self._lock:
                    self._set_step_locked("training", "completed", "Toutes les époques sont terminées.")
                    self._set_step_locked("evaluation", "running", "Évaluation sur le test officiel.")
                self._emit("state", message="Évaluation finale en cours.")
                final_test_acc = _evaluate_with_decision(final_test_dataset, final_test_raw)

            with self._lock:
                self._network = network
                if s_save_path:
                    set_model_cache(network, s_save_path, backend_from_network(network))

                paused = paused_now
                stopped = stopped_now

                if paused:
                    self._set_step_locked("training", "stopped", "Entraînement mis en pause.")
                    self._session["is_paused"] = True
                    if s_save_path:
                        self._set_step_locked("saving", "running", "Sauvegarde du checkpoint de pause.")
                        meta = self._build_training_meta_locked()
                        save_training_state(network, s_save_path, training_meta=meta)
                        self._append_log_locked(f"[paused] saved {s_save_path}.json")
                        self._set_step_locked("saving", "completed", "Checkpoint de pause sauvegardé.")
                    self._set_status_locked("paused", "Entraînement en pause")
                    final_event = "paused"
                elif stopped:
                    self._set_step_locked("training", "stopped", "Entraînement arrêté.")
                    if s_save_path:
                        self._set_step_locked("saving", "running", "Sauvegarde du checkpoint d'arrêt.")
                        meta = self._build_training_meta_locked()
                        save_training_state(network, s_save_path, training_meta=meta)
                        self._append_log_locked(f"[stopped] saved {s_save_path}.json")
                        self._set_step_locked("saving", "completed", "Checkpoint d'arrêt sauvegardé.")
                    self._set_status_locked("stopped", "Entraînement arrêté")
                    final_event = "stopped"
                else:
                    self._session["progress_pct"] = 100
                    self._set_step_locked("training", "completed", "Toutes les époques sont terminées.")
                    if final_test_acc is not None:
                        self._append_log_locked(
                            f"[final test] accuracy={final_test_acc * 100:.2f}%"
                        )
                        self._set_step_locked("evaluation", "completed", "Métriques finales calculées.")
                    else:
                        self._set_step_locked("evaluation", "completed", "Accuracy de suivi calculée pendant les époques.")
                    if s_save_path:
                        self._set_step_locked("saving", "running", "Sauvegarde du checkpoint final.")
                        meta = self._build_training_meta_locked()
                        save_training_state(network, s_save_path, training_meta=meta)
                        self._append_log_locked(f"[done] saved {s_save_path}.json")
                        self._set_step_locked("saving", "completed", "Checkpoint final sauvegardé.")
                    self._complete_open_steps_locked()
                    self._record_result_from_session_locked(status="completed")
                    self._set_status_locked("completed", "Entraînement terminé")
                    final_event = "completed"

            self._emit(final_event, message=self._message)

        except Exception as exc:  # pragma: no cover - depends on runtime env
            trace_lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
            trace_text = "".join(trace_lines).rstrip()
            with self._lock:
                self._append_log_locked(f"[error] {exc}")
                for line in trace_text.splitlines():
                    self._append_log_locked(f"[trace] {line}")
                self._mark_step_error_locked(trace_text)
                self._set_status_locked("error", f"Échec de l'entraînement : {exc}")
            self._emit("error", message=trace_text)
