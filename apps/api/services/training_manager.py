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
                               device: str = "gpu") -> None:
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

        _flog(f"[fast] backend batché GPU image_size={image_size}")
        with self._lock:
            self._set_status_locked("running", "Décodage des images…")
            self._set_step_locked("initialisation", "completed", "Backend rapide initialisé.")
            self._set_step_locked("preparation", "running", "Décodage des images et lecture du cache disque.")
        self._emit("state", message="Decodage des images lance.")
        _approx = "tout le train (~38 000 images)" if train_limit in (None, 0) else f"{int(train_limit)} images"
        _flog(f"[fast] décodage de {_approx} à {image_size}px (1er run uniquement ; "
              f"le temps croît avec image_size² × nombre d'images, puis quasi "
              f"instantané grâce au cache disque)")

        bal = None if balance == "none" else balance
        data = (REPO_ROOT / data_root) if data_root else next((REPO_ROOT / "data" / n for n in ("chest_Xray", "chest_xray")
                     if (REPO_ROOT / "data" / n).exists()), None)
        if data is None:
            raise FileNotFoundError("Dataset pneumonia absent — voir docs/INSTALL.md")
        if not data.exists():
            raise FileNotFoundError(f"Dataset préparé introuvable : {data}")
        
        n_classes = 3 if label_mode == "trinary" else 2
        
        train_ds, train_indices = _streaming_split(
            data / "train", image_size, label_mode, train_limit, augment, bal, 42
        )
        test_ds, test_indices = _streaming_split(
            data / "test", image_size, label_mode, test_limit, False, None, 42
        )
        train_indices = self._cap_decode_indices(image_size, train_indices, _flog)
        with self._lock:
            self._set_status_locked("running", "Entraînement streaming batché")
            self._set_step_progress_locked(
                "preparation",
                1,
                f"Index prêt : train={len(train_indices)} images ; test={len(test_indices)} images.",
            )
            self._set_step_locked("training", "running", "Décodage et entraînement par mini-batch.")
        self._emit("state", message="Index des images prêt.")

        label_names = ({0: "NORMAL", 1: "PNEUMONIA"} if n_classes == 2
                       else {0: "NORMAL", 1: "VIRUS", 2: "BACTERIA"})

        try:
            import base64 as _b64
            import io as _io

            from PIL import Image as _Image

            samples = []
            seen: set[int] = set()
            for Xb, yb, _done, _total in _iter_split_batches(train_ds, train_indices, 1, "preview"):
                if self._stop_flag and self._stop_flag.is_set():
                    break  # stop demandé pendant la préparation : on n'attend pas la fin du décodage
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

        net = build_fast_pneumonia_net(image_size, n_classes, device=device)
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
                correct += int((proba.argmax(axis=1) == yb).sum())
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

    def _save_simple_model(self, net, algorithm: str, input_size: int, save_path: str) -> str:
        """Sauvegarde un modèle MLP/Baseline dans un JSON taggé model_type.

        Format léger, distinct du checkpoint CNN unifié ; relu par un loader
        format-aware côté Evaluate/Predict."""
        import json as _json
        from pathlib import Path as _Path

        p = _Path(save_path)
        if p.suffix != ".json":
            p = p.with_suffix(".json")
        p.parent.mkdir(parents=True, exist_ok=True)
        if algorithm == "baseline":
            payload = {
                "format_version": 1, "model_type": "baseline", "input_size": input_size,
                "w": net.w.tolist(), "b": float(net.b),
            }
        else:
            payload = {
                "format_version": 1, "model_type": "mlp", "input_size": input_size,
                "hidden": int(net.hidden), "hidden_activation": net.hidden_activation,
                "W1": net.W1.tolist(), "B1": net.B1.tolist(),
                "W2": net.W2.tolist(), "B2": float(net.B2),
            }
        p.write_text(_json.dumps(payload))
        return str(p)

    def _cap_decode_indices(self, image_size: int, indices, flog) -> list:
        """Plafonne le nombre d'images décodées d'après le BUDGET RÉEL (sur le
        nombre d'images réellement indexées, pas une constante) : image_size² × N.

        Évite que des datasets étendus (ex. 38k images à 128px ≈ 0.6 Gpx) saturent
        la RAM/GPU même quand le garde-fou au niveau worker (basé sur une constante)
        ne s'est pas déclenché."""
        budget = 500_000_000
        cap = max(1, budget // max(image_size * image_size, 1))
        indices = list(indices)
        if len(indices) > cap:
            flog(f"[guard] {image_size}px × {len(indices)} images dépasse le budget de décodage ; "
                 f"plafonné à {cap}. Baisse l'image_size ou fixe un train_limit plus petit.")
            return indices[:cap]
        return indices

    def _run_simple_pneumonia_training(self, *, algorithm, mlp_hidden_size, image_size,
                                       augment, balance, label_mode, total_epochs,
                                       batch_size, train_limit, test_limit,
                                       learning_rate, lr_decay, save_path,
                                       data_root: str | None = None) -> None:
        """Entraînement streaming MLP / Baseline (régression) sur pneumonia.

        Modèles de comparaison binaires (NORMAL vs PNEUMONIA), entraînés par
        mini-batch via leur ``train_step`` avec le même streaming par epoch que
        le chemin CNN rapide. Pur NumPy/Python (pas de GPU). Évite la boucle
        générique ``network.train`` que ces wrappers n'implémentent pas."""
        import time as _t

        import numpy as _np

        from scripts.train_fast import _iter_split_batches, _streaming_split
        from .legacy_models import BaselineWrapper, MLPWrapper
        from .mnist_service import clear_model_cache, set_model_cache

        def _flog(line: str) -> None:
            with self._lock:
                self._append_log_locked(line)
            self._emit("log", message=line)

        # Ces modèles sont binaires : trinary/subtype non supportés ici.
        if label_mode != "binary":
            _flog(f"[simple] {algorithm} est binaire — entraînement forcé en NORMAL vs PNEUMONIA "
                  f"(mode '{label_mode}' ignoré).")
            label_mode = "binary"

        input_size = image_size * image_size
        _flog(f"[simple] {algorithm} input={input_size} (NORMAL vs PNEUMONIA)")
        with self._lock:
            self._set_status_locked("running", "Décodage des images…")
            self._set_step_locked("initialisation", "completed", "Modèle de comparaison initialisé.")
            self._set_step_locked("preparation", "running", "Décodage des images.")
        self._emit("state", message="Decodage des images lance.")
        _approx = "tout le train (~38 000 images)" if train_limit in (None, 0) else f"{int(train_limit)} images"
        _flog(f"[simple] décodage de {_approx} à {image_size}px…")

        bal = None if balance == "none" else balance
        data = (REPO_ROOT / data_root) if data_root else next(
            (REPO_ROOT / "data" / n for n in ("chest_Xray", "chest_xray")
             if (REPO_ROOT / "data" / n).exists()), None)
        if data is None or not data.exists():
            raise FileNotFoundError("Dataset pneumonia absent — voir docs/INSTALL.md")

        train_ds, train_indices = _streaming_split(
            data / "train", image_size, label_mode, train_limit, augment, bal, 42)
        test_ds, test_indices = _streaming_split(
            data / "test", image_size, label_mode, test_limit, False, None, 42)
        train_indices = self._cap_decode_indices(image_size, train_indices, _flog)
        # Décodage UNIQUE en mémoire : ces modèles vectorisés réutilisent les
        # mêmes vecteurs à chaque époque -> pas de re-décodage JPEG par époque
        # (c'était le vrai goulot d'étranglement, pas le calcul).
        def _decode_all(ds, indices, phase, pct_to):
            xs: list = []
            ys: list = []
            for Xb, yb, done, total in _iter_split_batches(ds, indices, 256, phase):
                if self._stop_flag and self._stop_flag.is_set():
                    break
                xs.append(_np.asarray(Xb, dtype="float32").reshape(len(yb), -1))
                ys.append(_np.asarray(yb))
                with self._lock:
                    self._set_step_progress_locked(
                        "preparation", int(done / max(total, 1) * pct_to),
                        f"Décodage {phase} {done}/{total}.")
            if not xs:
                return _np.empty((0, input_size), dtype="float32"), _np.empty((0,))
            return _np.concatenate(xs, axis=0), _np.concatenate(ys, axis=0)

        net = (BaselineWrapper(input_size=input_size) if algorithm == "baseline"
               else MLPWrapper(input_size=input_size, mlp_hidden_size=mlp_hidden_size))
        Xtr, ytr = _decode_all(train_ds, train_indices, "train", 85)
        Xte, yte = _decode_all(test_ds, test_indices, "test", 100)
        with self._lock:
            self._set_step_locked("preparation", "completed", "Décodage terminé (en mémoire).")
            self._set_step_locked("training", "running", "Entraînement par mini-batch.")
        _flog(f"[simple] décodé train={len(Xtr)} test={len(Xte)} en mémoire - go")
        self._emit("state", message="Décodage terminé.")

        rng = _np.random.default_rng(42)
        best_acc = -1.0
        lr = float(learning_rate)
        n = len(Xtr)
        for ep in range(total_epochs):
            if self._stop_flag and self._stop_flag.is_set():
                break
            t0 = _t.monotonic()
            order = rng.permutation(n) if n else _np.empty((0,), dtype=int)
            train_loss_sum = 0.0
            for start in range(0, n, batch_size):
                if self._stop_flag and self._stop_flag.is_set():
                    break
                sel = order[start:start + batch_size]
                loss_batch = float(net.train_step(Xtr[sel], ytr[sel], lr))
                train_loss_sum += loss_batch * len(sel)
                done = min(start + batch_size, n)
                global_pct = int(((ep + (done / max(n, 1))) / max(total_epochs, 1)) * 100)
                with self._lock:
                    self._session["current_epoch"] = ep + 1
                    self._session["current_step"] = done
                    self._session["current_loss"] = loss_batch
                    self._session["progress_pct"] = global_pct
                    self._set_step_progress_locked(
                        "training", global_pct,
                        f"Epoch {ep + 1}/{total_epochs}: {done}/{n}, loss={loss_batch:.4f}.")

            acc = float((_np.asarray(net.forward(Xte)).argmax(axis=1) == yte).mean()) if len(Xte) else 0.0
            loss = float(train_loss_sum / max(n, 1))
            speed = n / max(_t.monotonic() - t0, 1e-9)
            with self._lock:
                self._session["completed_epochs"] = ep + 1
                self._session["epoch_losses"].append(loss)
                self._session["epoch_accuracies"].append(acc)
                self._session["progress_pct"] = int((ep + 1) / max(total_epochs, 1) * 100)
                self._set_step_progress_locked(
                    "training", self._session["progress_pct"],
                    f"Époque {ep + 1}/{total_epochs} terminée.")
            _flog(f"[epoch {ep + 1}/{total_epochs}] loss={loss:.4f} "
                  f"test_acc={acc * 100:.2f}% ({speed:.0f} img/s)")
            best_acc = max(best_acc, acc)
            lr *= float(lr_decay)
            self._emit("epoch_end", data={"epoch": ep})

        stopped = bool(self._stop_flag and self._stop_flag.is_set())
        with self._lock:
            self._set_step_locked("preparation", "completed", "Décodage terminé.")
            if stopped:
                self._set_step_locked("training", "stopped", "Entraînement arrêté.")
            else:
                self._set_step_locked("training", "completed", "Toutes les époques sont terminées.")
                self._set_step_locked("evaluation", "completed", "Accuracy test calculée.")
            if save_path:
                self._set_step_locked("saving", "running", "Sauvegarde du modèle.")
                saved = self._save_simple_model(net, algorithm, input_size, save_path)
                try:
                    set_model_cache(net, saved, "numpy")
                except Exception:
                    clear_model_cache()
                self._append_log_locked(
                    f"[{'stopped' if stopped else 'done'}] meilleur test_acc="
                    f"{max(best_acc, 0) * 100:.2f}% sauvegardé -> {saved}")
                self._set_step_locked("saving", "completed", "Modèle sauvegardé.")
            if not stopped:
                self._session["progress_pct"] = 100
                self._complete_open_steps_locked()
            self._record_result_from_session_locked(status="stopped" if stopped else "completed")
            self._set_status_locked(
                "stopped" if stopped else "completed",
                "Entraînement arrêté" if stopped else "Entraînement terminé")
        self._emit("stopped" if stopped else "completed", message=self._message)
        return

    def _train_fast_stage(self, *, data, image_size, label_mode, augment, balance,
                          stage_epochs, batch_size, train_limit, test_limit,
                          learning_rate, lr_decay, device, stage_name,
                          epoch_offset, epoch_total_all, tmp_path):
        """Entraîne UN étage CNN (FastConvNet, 2 classes) et renvoie (best_net, best_acc).

        La progression est décalée par ``epoch_offset`` sur ``epoch_total_all``
        pour qu'une cascade à 2 étages remplisse une seule barre 0→100 %."""
        import time as _t

        import numpy as _np

        from cnn.fast_backend import FastConvNet, build_fast_pneumonia_net
        from scripts.train_fast import _iter_split_batches, _streaming_split

        def _flog(line: str) -> None:
            with self._lock:
                self._append_log_locked(line)
            self._emit("log", message=line)

        bal = None if balance == "none" else balance
        _flog(f"[cascade:{stage_name}] décodage ({label_mode})…")
        train_ds, train_idx = _streaming_split(data / "train", image_size, label_mode, train_limit, augment, bal, 42)
        test_ds, test_idx = _streaming_split(data / "test", image_size, label_mode, test_limit, False, None, 42)
        train_idx = self._cap_decode_indices(image_size, train_idx, _flog)
        _flog(f"[cascade:{stage_name}] train={len(train_idx)} test={len(test_idx)} images")

        net = build_fast_pneumonia_net(image_size, 2, device=device)
        dev = getattr(net, "device", "cpu")
        best_acc = -1.0
        lr = float(learning_rate)
        for ep in range(stage_epochs):
            if self._stop_flag and self._stop_flag.is_set():
                break
            t0 = _t.monotonic()
            loss_sum = 0.0
            seen = 0
            for Xb, yb, done, total in _iter_split_batches(train_ds, train_idx, batch_size, "train"):
                if self._stop_flag and self._stop_flag.is_set():
                    break
                loss_batch = float(net.train_batch(Xb, yb, learning_rate=lr))
                loss_sum += loss_batch * len(yb)
                seen += len(yb)
                gpct = int(((epoch_offset + ep + done / max(total, 1)) / max(epoch_total_all, 1)) * 100)
                with self._lock:
                    self._session["current_epoch"] = epoch_offset + ep + 1
                    self._session["current_step"] = done
                    self._session["current_loss"] = loss_batch
                    self._session["progress_pct"] = gpct
                    self._set_step_progress_locked(
                        "training", gpct,
                        f"{stage_name} epoch {ep + 1}/{stage_epochs}: batch {done}/{total}, loss={loss_batch:.4f}.")
                if done == total or done % max(batch_size * 10, 1) == 0:
                    self._emit("state", message=f"{stage_name} train {done}/{total}")

            correct = 0
            tseen = 0
            for Xb, yb, _d, _t2 in _iter_split_batches(test_ds, test_idx, max(batch_size, 32), "test"):
                proba = _np.asarray(net.predict_proba(Xb))
                correct += int((proba.argmax(axis=1) == _np.asarray(yb)).sum())
                tseen += len(yb)
            acc = float(correct / max(tseen, 1))
            loss = float(loss_sum / max(seen, 1))
            speed = seen / max(_t.monotonic() - t0, 1e-9)
            with self._lock:
                self._session["completed_epochs"] = epoch_offset + ep + 1
                self._session["epoch_losses"].append(loss)
                self._session["epoch_accuracies"].append(acc)
            _flog(f"[cascade:{stage_name}] epoch {ep + 1}/{stage_epochs} loss={loss:.4f} "
                  f"acc={acc * 100:.2f}% ({speed:.0f} img/s, {dev})")
            if acc > best_acc:
                best_acc = acc
                net.save(tmp_path)
            lr *= float(lr_decay)
            self._emit("epoch_end", data={"epoch": epoch_offset + ep})

        if best_acc >= 0:
            net = FastConvNet.load(tmp_path, n_classes=2, device=device)
        return net, best_acc

    def _run_hierarchical_training(self, *, image_size, augment, balance, total_epochs,
                                   batch_size, train_limit, test_limit, learning_rate,
                                   lr_decay, save_path, data_root: str | None = None,
                                   device: str = "cpu") -> None:
        """Cascade à 2 étages : CNN binaire NORMAL/PNEUMONIA puis CNN VIRUS/BACTERIA.

        Chaque étage est entraîné séparément (même trainer CNN), puis emballé via
        ``HierarchicalClassifier.save`` (dossier + cascade_meta.json). Utilise
        toujours le dataset brut (les sous-types viennent des noms de fichiers)."""
        from pathlib import Path as _Path

        from src.models.hierarchical import HierarchicalClassifier
        from .mnist_service import clear_model_cache, set_model_cache

        def _flog(line: str) -> None:
            with self._lock:
                self._append_log_locked(line)
            self._emit("log", message=line)

        if data_root:
            _flog("[cascade] préparation ignorée : la cascade entraîne sur le dataset brut "
                  "(sous-types VIRUS/BACTERIA déduits des noms de fichiers).")
        data = next((REPO_ROOT / "data" / n for n in ("chest_Xray", "chest_xray")
                     if (REPO_ROOT / "data" / n).exists()), None)
        if data is None or not data.exists():
            raise FileNotFoundError("Dataset pneumonia absent — voir docs/INSTALL.md")

        save_dir = _Path(save_path)
        if save_dir.suffix:
            save_dir = save_dir.with_suffix("")
        epochs_per_stage = max(1, int(total_epochs))
        epoch_total_all = 2 * epochs_per_stage
        with self._lock:
            self._session["total_epochs"] = epoch_total_all
            self._set_status_locked("running", "Cascade hiérarchique : 2 étages.")
            self._set_step_locked("initialisation", "completed", "Cascade initialisée.")
            self._set_step_locked("preparation", "running", "Décodage et entraînement étage 1.")
            self._set_step_locked("training", "running", "Étage 1 : NORMAL vs PNEUMONIA.")
        self._emit("state", message="Cascade lancée.")

        stage1_net, acc1 = self._train_fast_stage(
            data=data, image_size=image_size, label_mode="binary", augment=augment,
            balance=balance, stage_epochs=epochs_per_stage, batch_size=batch_size,
            train_limit=train_limit, test_limit=test_limit, learning_rate=learning_rate,
            lr_decay=lr_decay, device=device, stage_name="stage1", epoch_offset=0,
            epoch_total_all=epoch_total_all, tmp_path=str(save_dir / "_tmp_stage1"))

        stopped = bool(self._stop_flag and self._stop_flag.is_set())
        stage2_net = None
        acc2 = -1.0
        if not stopped:
            with self._lock:
                self._set_step_locked("training", "running", "Étage 2 : VIRUS vs BACTERIA.")
            stage2_net, acc2 = self._train_fast_stage(
                data=data, image_size=image_size, label_mode="subtype", augment=augment,
                balance=balance, stage_epochs=epochs_per_stage, batch_size=batch_size,
                train_limit=train_limit, test_limit=test_limit, learning_rate=learning_rate,
                lr_decay=lr_decay, device=device, stage_name="stage2", epoch_offset=epochs_per_stage,
                epoch_total_all=epoch_total_all, tmp_path=str(save_dir / "_tmp_stage2"))
            stopped = bool(self._stop_flag and self._stop_flag.is_set())

        with self._lock:
            packaged = stage2_net is not None
            if packaged:
                self._set_step_locked("evaluation", "completed",
                                      f"Étage 1 acc={acc1 * 100:.1f}% · étage 2 acc={acc2 * 100:.1f}%.")
                self._set_step_locked("saving", "running", "Assemblage et sauvegarde de la cascade.")
                try:
                    clf = HierarchicalClassifier(stage1_net, stage2_net)
                    clf.save(str(save_dir))
                    for tmp in ("_tmp_stage1.json", "_tmp_stage2.json"):
                        (save_dir / tmp).unlink(missing_ok=True)
                    set_model_cache(clf, str(save_dir), device if device == "gpu" else "numpy")
                    self._append_log_locked(f"[cascade] sauvegardée -> {save_dir} (cascade_meta.json + 2 étages)")
                    self._set_step_locked("saving", "completed", "Cascade sauvegardée.")
                except Exception as exc:
                    clear_model_cache()
                    self._append_log_locked(f"[cascade] échec sauvegarde: {exc}")
                    self._set_step_locked("saving", "error", "Échec de la sauvegarde de la cascade.")
            self._set_step_locked(
                "training",
                "completed" if packaged else "stopped",
                "Cascade terminée." if packaged else "Cascade arrêtée avant l'étage 2.")
            if not stopped:
                self._session["progress_pct"] = 100
                self._complete_open_steps_locked()
            self._record_result_from_session_locked(status="stopped" if stopped else "completed")
            self._set_status_locked(
                "stopped" if stopped else "completed",
                "Cascade arrêtée" if stopped else "Cascade entraînée")
        self._emit("stopped" if stopped else "completed", message=self._message)
        return

    def _run_som_training(self, *, image_size, augment, balance, label_mode, total_epochs,
                          train_limit, test_limit, save_path, width, height,
                          pca_components, learning_rate, data_root: str | None = None) -> None:
        """Carte auto-organisatrice (Kohonen) — apprentissage NON supervisé.

        Décode les images → PCA → entraînement compétitif. La seule métrique de
        progression est l'erreur de quantification (qe), streamée comme "perte".
        Un étiquetage majoritaire post-entraînement donne une accuracy indicative.
        Produit U-matrix + hit-map en images. Sauvegarde SOM (+ PCA à côté)."""
        import base64 as _b64
        import io as _io
        from pathlib import Path as _Path

        import numpy as _np
        from PIL import Image as _Image

        from scripts.train_fast import _iter_split_batches, _streaming_split
        from src.dataset.pca import PCA
        from src.models.som import SelfOrganizingMap

        def _flog(line: str) -> None:
            with self._lock:
                self._append_log_locked(line)
            self._emit("log", message=line)

        if label_mode != "binary":
            _flog(f"[som] étiquetage binaire NORMAL vs PNEUMONIA (mode '{label_mode}' ignoré).")
            label_mode = "binary"
        if learning_rate < 0.05:
            _flog(f"[som] learning_rate={learning_rate} trop bas pour une SOM — utilisé 0.3.")
            learning_rate = 0.3

        SOM_SAMPLE_CAP = 3000  # borne la boucle pure-Python de la carte
        _flog(f"[som] carte {width}x{height}, PCA={pca_components}, image_size={image_size}")
        with self._lock:
            self._set_status_locked("running", "Décodage + PCA…")
            self._set_step_locked("initialisation", "completed", "SOM initialisée.")
            self._set_step_locked("preparation", "running", "Décodage des images et PCA.")
        self._emit("state", message="SOM : décodage.")

        bal = None if balance == "none" else balance
        data = (REPO_ROOT / data_root) if data_root else next(
            (REPO_ROOT / "data" / n for n in ("chest_Xray", "chest_xray")
             if (REPO_ROOT / "data" / n).exists()), None)
        if data is None or not data.exists():
            raise FileNotFoundError("Dataset pneumonia absent — voir docs/INSTALL.md")

        def _collect(split: str, lim, aug):
            ds, idx = _streaming_split(
                data / split, image_size, label_mode, lim, aug,
                bal if split == "train" else None, 42)
            if split == "train":
                idx = self._cap_decode_indices(image_size, idx, _flog)
            xs: list = []
            ys: list[int] = []
            for Xb, yb, done, total in _iter_split_batches(ds, idx, 64, split):
                for xi, yi in zip(Xb, yb):
                    xs.append(_np.asarray(xi).reshape(-1).tolist())
                    ys.append(int(yi))
                with self._lock:
                    self._set_step_progress_locked(
                        "preparation", min(55, int(done / max(total, 1) * 55)),
                        f"Décodage {split} {done}/{total}.")
            return xs, ys

        trX, trY = _collect("train", train_limit, augment)
        if len(trX) > SOM_SAMPLE_CAP:
            _flog(f"[som] échantillon train plafonné à {SOM_SAMPLE_CAP} (sur {len(trX)}).")
            trX, trY = trX[:SOM_SAMPLE_CAP], trY[:SOM_SAMPLE_CAP]
        teX, teY = _collect("test", test_limit, False)
        if not trX:
            raise RuntimeError("Aucune image décodée pour la SOM.")
        _flog(f"[som] train={len(trX)} test={len(teX)} — PCA fit…")

        n_comp = max(2, min(int(pca_components), len(trX) - 1, image_size * image_size))
        pca = PCA(n_components=n_comp)
        tr_low = pca.fit_transform(trX)
        te_low = pca.transform(teX) if teX else []
        with self._lock:
            self._set_step_progress_locked("preparation", 100, f"PCA {n_comp} composantes prête.")
            self._set_step_locked("preparation", "completed", "Décodage + PCA terminés.")
            self._set_step_locked("training", "running", "Apprentissage compétitif (SOM).")
            self._session["total_epochs"] = total_epochs

        som = SelfOrganizingMap(width=width, height=height, input_size=n_comp,
                                learning_rate=learning_rate, seed=42)

        def _on_epoch(epoch: int, qe: float) -> None:
            pct = int((epoch + 1) / max(total_epochs, 1) * 100)
            with self._lock:
                self._session["current_epoch"] = epoch + 1
                self._session["completed_epochs"] = epoch + 1
                self._session["current_loss"] = float(qe)
                self._session["epoch_losses"].append(float(qe))
                self._session["progress_pct"] = pct
                self._set_step_progress_locked(
                    "training", pct,
                    f"Époque {epoch + 1}/{total_epochs} : erreur de quantification={qe:.4f}.")
            _flog(f"[som] epoch {epoch + 1}/{total_epochs} quantization_error={qe:.4f}")
            self._emit("epoch_end", data={"epoch": epoch})

        def _should_stop() -> bool:
            return bool(self._stop_flag and self._stop_flag.is_set())

        som.train(tr_low, epochs=total_epochs, on_epoch_end=_on_epoch, should_stop=_should_stop)

        acc = None
        try:
            som.fit_labels(tr_low, trY)
            if te_low:
                report = som.evaluate(te_low, teY, class_names=["NORMAL", "PNEUMONIA"])
                acc = float(report.get("accuracy")) if isinstance(report, dict) and report.get("accuracy") is not None else None
                if acc is not None:
                    with self._lock:
                        self._session["epoch_accuracies"].append(acc)
                    _flog(f"[som] exactitude (vote majoritaire) sur test = {acc * 100:.2f}%")
        except Exception as exc:
            _flog(f"[som] étiquetage/évaluation ignoré : {exc}")

        try:
            def _grid_png(grid, label: str) -> dict:
                arr = _np.asarray(grid, dtype="float64")
                mn, mx = float(arr.min()), float(arr.max())
                norm = (((arr - mn) / (mx - mn)) * 255).astype("uint8") if mx > mn else _np.zeros_like(arr, dtype="uint8")
                buf = _io.BytesIO()
                _Image.fromarray(norm, "L").resize((width * 16, height * 16), _Image.NEAREST).save(buf, format="PNG")
                return {"image": "data:image/png;base64," + _b64.b64encode(buf.getvalue()).decode(), "label": label}

            with self._lock:
                self._session["sample_images"] = [
                    _grid_png(som.u_matrix(), "U-matrix"),
                    _grid_png(som.hit_map(tr_low), "hit-map"),
                ]
        except Exception as exc:
            _flog(f"[som] rendu U-matrix/hit-map ignoré : {exc}")

        stopped = _should_stop()
        with self._lock:
            if stopped:
                self._set_step_locked("training", "stopped", "SOM arrêtée.")
            else:
                self._set_step_locked("training", "completed", "Carte entraînée.")
                self._set_step_locked("evaluation", "completed",
                                      "Erreur de quantification + vote majoritaire calculés.")
            if save_path:
                self._set_step_locked("saving", "running", "Sauvegarde de la SOM.")
                som_path = som.save(save_path)
                try:
                    pca.save(str(_Path(save_path).with_suffix("")) + "_pca.json")
                except Exception:
                    pass
                self._append_log_locked(f"[som] sauvegardée -> {som_path} (+ PCA _pca.json)")
                self._set_step_locked("saving", "completed", "SOM sauvegardée.")
            if not stopped:
                self._session["progress_pct"] = 100
                self._complete_open_steps_locked()
            self._record_result_from_session_locked(status="stopped" if stopped else "completed")
            self._set_status_locked(
                "stopped" if stopped else "completed",
                "SOM arrêtée" if stopped else "SOM entraînée")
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
        n_classes = 3 if label_mode == "trinary" else 2
        network = self._network if (resuming and self._network is not None) else train_cnn.build_pneumonia_network(
            backend_module,
            image_size=image_size,
            n_classes=n_classes,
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
                    predicted = train_mnist.argmax(network.predict(sample.tolist()))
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
                    "label": ({0: "NORMAL", 1: "PNEUMONIA"} if n_classes == 2 else {
                        0: "NORMAL", 1: "VIRUS", 2: "BACTERIA"
                    }).get(label, "?"),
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
            # La validation porte sur l'architecture du CNN numpy (les couches
            # conv/pool peuvent s'effondrer à petite taille). MLP/Baseline/SOM
            # n'utilisent pas cette pile → pas de contrainte de taille minimale.
            if dataset_choice == "pneumonia" and backend != "gpu" and algorithm == "custom_cnn":
                train_cnn.validate_pneumonia_image_size(pneumonia_image_size)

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
            s_mlp_hidden_size = self._session.get("mlp_hidden_size", 32)
            total_epochs = self._session["total_epochs"]

            # Garde-fou anti-blocage : décoder N images à image_size² pixels peut
            # saturer la RAM (ex. ~38k images à 512px ≈ 10 Gpx → ~1 h de thrashing).
            # On plafonne le nombre d'images d'entraînement quand le budget de
            # décodage est dépassé, avec un log explicite.
            if dataset_choice == "pneumonia":
                px_budget = 500_000_000  # ~3× un run plein à 64px
                px_per_image = max(1, pneumonia_image_size * pneumonia_image_size)
                effective_train = (
                    PNEUMONIA_TRAIN_SAMPLES if s_train_limit is None
                    else min(int(s_train_limit), PNEUMONIA_TRAIN_SAMPLES)
                )
                est_px = px_per_image * effective_train
                if est_px > px_budget:
                    capped = max(1, px_budget // px_per_image)
                    self._append_log_locked(
                        f"[guard] {pneumonia_image_size}px × {effective_train} images "
                        f"≈ {est_px / 1e9:.1f} Gpx dépasse le budget de décodage ; "
                        f"train_limit plafonné à {capped}. Baisse l'image_size ou fixe "
                        f"un train_limit plus petit pour éviter ce plafond."
                    )
                    s_train_limit = capped
                    self._session["train_limit"] = capped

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

            acc = train_mnist.evaluate_accuracy(network, monitor_dataset, monitor_raw)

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
                    probe_acc = train_mnist.evaluate_accuracy(network, probe_dataset, probe_labels)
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
            if dataset_choice == "pneumonia" and s_algorithm in {"mlp", "baseline"}:
                # Modèles de comparaison : chemin dédié (les wrappers n'implémentent
                # pas le contrat network.train de la boucle générique).
                self._run_simple_pneumonia_training(
                    algorithm=s_algorithm, mlp_hidden_size=s_mlp_hidden_size,
                    image_size=pneumonia_image_size, augment=pneumonia_augment,
                    balance=pneumonia_balance, label_mode=pneumonia_label_mode,
                    total_epochs=total_epochs, batch_size=s_batch_size,
                    train_limit=s_train_limit, test_limit=s_test_limit,
                    learning_rate=s_lr, lr_decay=s_lr_decay, save_path=s_save_path,
                    data_root=prepared_dataset_root,
                )
                return

            if dataset_choice == "pneumonia" and s_algorithm == "hierarchical":
                # Cascade 2 étages (CNN binaire puis CNN sous-type). Dataset brut.
                self._run_hierarchical_training(
                    image_size=pneumonia_image_size, augment=pneumonia_augment,
                    balance=pneumonia_balance, total_epochs=total_epochs,
                    batch_size=s_batch_size, train_limit=s_train_limit, test_limit=s_test_limit,
                    learning_rate=s_lr, lr_decay=s_lr_decay, save_path=s_save_path,
                    data_root=prepared_dataset_root,
                    device="gpu" if s_backend == "gpu" else "cpu",
                )
                return

            if dataset_choice == "pneumonia" and s_algorithm == "som":
                # Carte auto-organisatrice (non supervisée) : décodage + PCA + Kohonen.
                self._run_som_training(
                    image_size=pneumonia_image_size, augment=pneumonia_augment,
                    balance=pneumonia_balance, label_mode=pneumonia_label_mode,
                    total_epochs=total_epochs, train_limit=s_train_limit, test_limit=s_test_limit,
                    save_path=s_save_path,
                    width=int(payload.get("som_width", 10)),
                    height=int(payload.get("som_height", 10)),
                    pca_components=int(payload.get("som_pca_components", 50)),
                    learning_rate=s_lr,
                    data_root=prepared_dataset_root,
                )
                return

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
                    n_classes=2,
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
                    n_classes=2,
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
                        backend_module, image_size=pneumonia_image_size, n_classes=3 if pneumonia_label_mode == "trinary" else 2,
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
                final_test_acc = train_mnist.evaluate_accuracy(
                    network, final_test_dataset, final_test_raw
                )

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
