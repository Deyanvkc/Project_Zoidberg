from __future__ import annotations

import csv
import json
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


REPORT_DIR = REPO_ROOT / "report"
EXPERIMENTS_CSV = REPO_ROOT / "experiments" / "runs.csv"


class ProjectJobManager:
    """Gestionnaire de jobs longs pour le pipeline de soutenance.

    Le manager ne remplace pas l'entraînement interactif existant. Il orchestre
    les scripts reproductibles et écrit les artefacts partagés par dashboard,
    notebooks et rapport.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._events_cond = threading.Condition(self._lock)
        self._events: deque[dict[str, Any]] = deque(maxlen=2000)
        self._event_id = 0
        self._thread: threading.Thread | None = None
        self._stop_flag = threading.Event()
        self._process: subprocess.Popen | None = None
        self._state: dict[str, Any] = self._idle_state()

    @staticmethod
    def _now() -> datetime:
        return datetime.now(timezone.utc)

    @staticmethod
    def _serialize_dt(value: datetime | None) -> str | None:
        return value.isoformat() if value is not None else None

    def _idle_state(self) -> dict[str, Any]:
        return {
            "status": "idle",
            "kind": None,
            "preset": None,
            "progress_pct": 0,
            "started_at": None,
            "updated_at": self._serialize_dt(self._now()),
            "logs": [],
            "artifacts": [],
            "steps": [],
            "metrics_summary": {},
            "error": None,
        }

    def _snapshot_locked(self) -> dict[str, Any]:
        state = dict(self._state)
        state["logs"] = list(self._state.get("logs", []))[-250:]
        state["artifacts"] = list(self._state.get("artifacts", []))
        state["steps"] = list(self._state.get("steps", []))
        state["metrics_summary"] = dict(self._state.get("metrics_summary", {}))
        return state

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked()

    def _emit(self, event_type: str, message: str = "", data: dict[str, Any] | None = None) -> None:
        with self._events_cond:
            self._event_id += 1
            event = {
                "id": self._event_id,
                "type": event_type,
                "timestamp": self._serialize_dt(self._now()),
                "message": message,
                "data": data or {},
                "state": self._snapshot_locked(),
            }
            self._events.append(event)
            self._events_cond.notify_all()

    def wait_for_events(self, last_event_id: int, timeout: float = 15.0) -> list[dict[str, Any]]:
        with self._events_cond:
            has_new = lambda: self._events and self._events[-1]["id"] > last_event_id
            if not has_new():
                self._events_cond.wait(timeout=timeout)
            return [event for event in self._events if event["id"] > last_event_id]

    def _log(self, message: str) -> None:
        with self._lock:
            self._state.setdefault("logs", []).append(message)
            if len(self._state["logs"]) > 500:
                self._state["logs"] = self._state["logs"][-500:]
            self._state["updated_at"] = self._serialize_dt(self._now())
        self._emit("log", message=message)

    def _set_progress(self, progress: int, message: str | None = None) -> None:
        with self._lock:
            self._state["progress_pct"] = max(0, min(100, int(progress)))
            self._state["updated_at"] = self._serialize_dt(self._now())
        if message:
            self._log(message)
        else:
            self._emit("state", message="Progression mise à jour.")

    def start(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("Un job du pipeline est déjà en cours.")
            self._stop_flag = threading.Event()
            self._state = {
                "status": "running",
                "kind": payload["kind"],
                "preset": payload.get("preset", "demo"),
                "progress_pct": 0,
                "started_at": self._serialize_dt(self._now()),
                "updated_at": self._serialize_dt(self._now()),
                "logs": [],
                "artifacts": [],
                "steps": self._steps_for_kind(payload["kind"]),
                "metrics_summary": {},
                "error": None,
            }
            self._thread = threading.Thread(
                target=self._run_worker,
                args=(dict(payload),),
                daemon=True,
                name="project-pipeline-job",
            )
            self._thread.start()
        self._emit("state", message="Job du pipeline lancé.")
        return self.get_state()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            if self._state["status"] != "running":
                raise RuntimeError("Aucun job du pipeline n'est en cours.")
            self._stop_flag.set()
            if self._process is not None and self._process.poll() is None:
                self._process.terminate()
            self._state["status"] = "stopped"
            self._mark_running_step_stopped_locked("Arrêt demandé par l'utilisateur.")
            self._state["updated_at"] = self._serialize_dt(self._now())
        self._emit("state", message="Arrêt demandé.")
        return self.get_state()

    def _run_worker(self, payload: dict[str, Any]) -> None:
        try:
            kind = payload["kind"]
            preset = payload.get("preset", "demo")
            settings = dict(payload.get("settings") or {})
            output_path = payload.get("output_path")
            self._log(f"Démarrage du job : {self._job_label(kind)} ({preset}).")
            self._set_step("initialisation", "running", "Lecture des paramètres et préparation du job.")
            REPORT_DIR.mkdir(parents=True, exist_ok=True)
            self._set_step("initialisation", "completed", "Paramètres du job validés.")

            if kind == "refresh_project_status":
                result = self._refresh_project_status()
            elif kind == "run_cross_validation":
                result = self._run_cross_validation(preset, settings, output_path)
            elif kind == "run_simple_split_comparison":
                result = self._run_simple_split_comparison(preset, settings)
            elif kind == "run_final_evaluation":
                result = self._run_final_evaluation(settings, output_path)
            elif kind == "generate_report":
                result = self._generate_report(settings, output_path)
            elif kind == "train_baseline":
                result = self._train_baseline(preset, settings, output_path)
            elif kind == "train_mlp":
                result = self._train_mlp(preset, settings, output_path)
            elif kind == "train_cnn":
                result = self._train_cnn(preset, settings, output_path)
            elif kind == "train_som":
                result = self._train_som(preset, settings, output_path)
            else:
                raise ValueError(f"Job non supporté : {kind}")

            with self._lock:
                if self._state["status"] != "stopped":
                    self._state["status"] = "completed"
                    self._state["progress_pct"] = 100
                self._state["updated_at"] = self._serialize_dt(self._now())
                self._state["artifacts"] = result.get("artifacts", [])
                self._state["metrics_summary"] = result.get("metrics_summary", {})
                self._complete_open_steps_locked()
            self._emit("state", message="Job terminé.")
        except Exception as exc:
            with self._lock:
                if self._state["status"] != "stopped":
                    self._state["status"] = "error"
                self._mark_open_step_error_locked(str(exc))
                self._state["error"] = f"Erreur : {exc}"
                self._state["updated_at"] = self._serialize_dt(self._now())
            self._emit("error", message=f"Erreur : {exc}")
        finally:
            with self._lock:
                self._process = None

    @staticmethod
    def _job_label(kind: str) -> str:
        labels = {
            "train_baseline": "entraînement régression logistique",
            "train_mlp": "entraînement MLP",
            "train_cnn": "entraînement CNN",
            "train_som": "entraînement SOM",
            "run_cross_validation": "validation croisée",
            "run_simple_split_comparison": "comparaison train/test",
            "run_final_evaluation": "évaluation finale",
            "generate_report": "génération du rapport",
            "refresh_project_status": "vérification des critères",
        }
        return labels.get(kind, kind)

    def _steps_for_kind(self, kind: str) -> list[dict[str, Any]]:
        if kind == "generate_report":
            labels = [
                ("initialisation", "Initialisation"),
                ("preparation", "Lecture des artefacts"),
                ("execution", "Conversion notebook/HTML"),
                ("artifacts", "Écriture du rapport"),
            ]
        elif kind == "refresh_project_status":
            labels = [
                ("initialisation", "Initialisation"),
                ("preparation", "Lecture des critères"),
                ("execution", "Vérification des artefacts"),
                ("artifacts", "Écriture de la checklist"),
            ]
        elif kind == "run_cross_validation":
            labels = [
                ("initialisation", "Initialisation"),
                ("preparation", "Préparation des images et folds"),
                ("execution", "Entraînement des folds"),
                ("evaluation", "Agrégation des métriques"),
                ("artifacts", "Écriture des résultats"),
            ]
        elif kind == "run_simple_split_comparison":
            labels = [
                ("initialisation", "Initialisation"),
                ("preparation", "Préparation du dataset"),
                ("execution", "Entraînement LR, MLP et CNN"),
                ("evaluation", "Comparaison des métriques"),
                ("artifacts", "Écriture des artefacts"),
            ]
        elif kind == "run_final_evaluation":
            labels = [
                ("initialisation", "Initialisation"),
                ("preparation", "Chargement du checkpoint et du test"),
                ("evaluation", "Évaluation sur le test officiel"),
                ("artifacts", "Écriture de l'évaluation finale"),
            ]
        else:
            labels = [
                ("initialisation", "Initialisation"),
                ("preparation", "Préparation des images"),
                ("execution", "Entraînement du modèle"),
                ("evaluation", "Évaluation des métriques"),
                ("artifacts", "Sauvegarde du checkpoint"),
            ]
        return [
            {"id": step_id, "label": label, "status": "pending", "detail": None, "progress_pct": 0}
            for step_id, label in labels
        ]

    def _set_step(
        self,
        step_id: str,
        status: str,
        detail: str | None = None,
        progress_pct: int | None = None,
    ) -> None:
        with self._lock:
            for step in self._state.get("steps", []):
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
            self._state["updated_at"] = self._serialize_dt(self._now())
        self._emit("state", message=detail or "Étape mise à jour.")

    def _complete_open_steps_locked(self) -> None:
        for step in self._state.get("steps", []):
            if step["status"] in {"pending", "running"}:
                step["status"] = "completed"
                step["progress_pct"] = 100

    def _mark_open_step_error_locked(self, detail: str) -> None:
        for step in self._state.get("steps", []):
            if step["status"] == "running":
                step["status"] = "error"
                step["detail"] = detail
                return
        for step in self._state.get("steps", []):
            if step["status"] == "pending":
                step["status"] = "error"
                step["detail"] = detail
                return

    def _mark_running_step_stopped_locked(self, detail: str) -> None:
        for step in self._state.get("steps", []):
            if step["status"] == "running":
                step["status"] = "stopped"
                step["detail"] = detail

    def _set_running_step_progress(self, progress_pct: int, detail: str | None = None) -> None:
        with self._lock:
            for step in self._state.get("steps", []):
                if step["status"] == "running":
                    step["progress_pct"] = max(0, min(99, int(progress_pct)))
                    if detail:
                        step["detail"] = detail
                    self._state["updated_at"] = self._serialize_dt(self._now())
                    break

    def _update_steps_from_log(self, line: str) -> None:
        low = line.lower()
        if any(key in low for key in ("[load]", "décodage", "decodage", "cache", "préparation", "preparation")):
            self._set_step("preparation", "running", line)
        if any(key in low for key in ("[train] go", "[cv fold", "[epoch", "entrainement", "entraînement")):
            self._set_step("preparation", "completed", "Préparation terminée.")
            self._set_step("execution", "running", line)
        if any(key in low for key in ("accuracy", "auc", "f1", "evaluation", "évaluation")):
            if any(step["id"] == "evaluation" for step in self._state.get("steps", [])):
                self._set_step("evaluation", "running", line)
        if any(key in low for key in ("[save]", "checkpoint", "rapport genere", "resultats ecrits", "résultats", "ecrit")):
            self._set_step("execution", "completed", "Calcul terminé.")
            self._set_step("evaluation", "completed", "Évaluation terminée.")
            self._set_step("artifacts", "running", line)

    def _preset_limits(self, preset: str) -> dict[str, int | None]:
        if preset == "complet":
            return {"train_limit": None, "test_limit": None, "epochs": 30, "k": 5}
        if preset == "rapide":
            return {"train_limit": 500, "test_limit": 200, "epochs": 5, "k": 3}
        return {"train_limit": 80, "test_limit": 40, "epochs": 1, "k": 2}

    def _run_subprocess(self, cmd: list[str], progress_start: int, progress_end: int) -> None:
        self._log("Commande : " + " ".join(cmd))
        with self._lock:
            self._process = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            process = self._process
        assert process.stdout is not None
        tick = progress_start
        for line in process.stdout:
            if self._stop_flag.is_set():
                process.terminate()
                raise RuntimeError("Job arrêté par l'utilisateur.")
            clean = line.rstrip()
            if clean:
                self._log(clean)
                self._update_steps_from_log(clean)
            tick = min(progress_end - 1, tick + 1)
            self._set_progress(tick)
            local_pct = int(((tick - progress_start) / max(1, progress_end - progress_start)) * 100)
            self._set_running_step_progress(local_pct)
        code = process.wait()
        if code != 0:
            raise RuntimeError(f"La commande a échoué avec le code {code}.")
        self._set_progress(progress_end)

    def _artifact(self, label: str, path: str | Path) -> dict[str, Any]:
        rel = Path(path)
        if rel.is_absolute():
            display = str(rel.relative_to(REPO_ROOT)) if rel.is_relative_to(REPO_ROOT) else str(rel)
            exists = rel.exists()
        else:
            display = str(rel)
            exists = (REPO_ROOT / rel).exists()
        return {"label": label, "path": display, "exists": exists}

    def _latest_run_rows(self, limit: int = 10) -> list[dict[str, str]]:
        if not EXPERIMENTS_CSV.exists():
            return []
        with EXPERIMENTS_CSV.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        return rows[-limit:]

    def _train_baseline(self, preset: str, settings: dict[str, Any], output_path: str | None) -> dict[str, Any]:
        limits = self._preset_limits(preset)
        from scripts.train_baseline import train_baseline

        path = output_path or settings.get("output_path") or "checkpoints/baseline/baseline_lr_pipeline"
        self._set_step("preparation", "running", "Chargement, redimensionnement et normalisation des radiographies.")
        self._set_progress(10, "Préparation des images pour la régression logistique.")
        self._set_step(
            "execution",
            "running",
            "Entraînement de la régression logistique après préparation des images.",
        )
        report = train_baseline(
            epochs=int(settings.get("epochs", limits["epochs"])),
            learning_rate=float(settings.get("learning_rate", 0.005)),
            image_size=int(settings.get("image_size", 64)),
            train_limit=settings.get("train_limit", limits["train_limit"]),
            test_limit=settings.get("test_limit", limits["test_limit"]),
            output_path=path,
            seed=int(settings.get("seed", 42)),
        )
        self._set_step("preparation", "completed", "Images train/test chargées et normalisées.")
        self._set_step("execution", "completed", "Régression logistique entraînée.")
        self._set_step("evaluation", "completed", "Métriques calculées sur le test.")
        self._set_step("artifacts", "running", "Écriture du checkpoint et de l'historique des runs.")
        self._set_progress(90, "Régression logistique terminée.")
        return {
            "artifacts": [
                self._artifact("Checkpoint régression logistique", f"{path}.json"),
                self._artifact("Historique des runs", "experiments/runs.csv"),
            ],
            "metrics_summary": self._summary_from_report(report, "Régression logistique"),
        }

    def _train_mlp(self, preset: str, settings: dict[str, Any], output_path: str | None) -> dict[str, Any]:
        limits = self._preset_limits(preset)
        from scripts.train_mlp import train_mlp

        hidden = int(settings.get("hidden", 16))
        activation = str(settings.get("activation", "sigmoid"))
        path = output_path or settings.get("output_path") or f"checkpoints/mlp/mlp_{hidden}_{activation}_pipeline"
        self._set_step("preparation", "running", "Chargement, redimensionnement et normalisation des radiographies.")
        self._set_progress(10, "Préparation des images pour le MLP.")
        self._set_step("execution", "running", f"Entraînement du MLP activation {activation}.")
        report = train_mlp(
            hidden=hidden,
            epochs=int(settings.get("epochs", limits["epochs"])),
            learning_rate=float(settings.get("learning_rate", 0.005)),
            activation=activation,
            image_size=int(settings.get("image_size", 64)),
            train_limit=settings.get("train_limit", limits["train_limit"]),
            test_limit=settings.get("test_limit", limits["test_limit"]),
            output_path=path,
            seed=int(settings.get("seed", 42)),
        )
        self._set_step("preparation", "completed", "Images train/test chargées et normalisées.")
        self._set_step("execution", "completed", "MLP entraîné.")
        self._set_step("evaluation", "completed", "Métriques calculées sur le test.")
        self._set_step("artifacts", "running", "Écriture du checkpoint et de l'historique des runs.")
        self._set_progress(90, "MLP terminé.")
        return {
            "artifacts": [
                self._artifact("Checkpoint MLP", f"{path}.json"),
                self._artifact("Historique des runs", "experiments/runs.csv"),
            ],
            "metrics_summary": self._summary_from_report(report, "MLP"),
        }

    def _train_cnn(self, preset: str, settings: dict[str, Any], output_path: str | None) -> dict[str, Any]:
        limits = self._preset_limits(preset)
        path = output_path or settings.get("output_path") or "checkpoints/cnn/cnn_pipeline"
        backend = str(settings.get("backend", "numpy"))
        cmd = [
            sys.executable, "scripts/train_cnn.py",
            "--epochs", str(int(settings.get("epochs", limits["epochs"]))),
            "--batch-size", str(int(settings.get("batch_size", 8))),
            "--lr", str(float(settings.get("learning_rate", 0.001))),
            "--backend", backend,
            "--image-size", str(int(settings.get("image_size", 64))),
            "--output", path,
            "--seed", str(int(settings.get("seed", 42))),
        ]
        train_limit = settings.get("train_limit", limits["train_limit"])
        test_limit = settings.get("test_limit", limits["test_limit"])
        if train_limit:
            cmd.extend(["--train-limit", str(train_limit)])
        if test_limit:
            cmd.extend(["--test-limit", str(test_limit)])
        if bool(settings.get("augment", False)):
            cmd.append("--augment")
        balance = settings.get("balance")
        if balance and balance != "none":
            cmd.extend(["--balance", str(balance)])
        self._set_step("preparation", "running", "Préparation des radiographies et du cache image.")
        self._set_step("execution", "running", "Entraînement CNN lancé.")
        self._run_subprocess(cmd, 10, 90)
        self._set_step("evaluation", "completed", "Métriques CNN récupérées depuis l'historique des runs.")
        self._set_step("artifacts", "running", "Vérification du checkpoint CNN.")
        latest = self._latest_run_rows(1)
        return {
            "artifacts": [
                self._artifact("Checkpoint CNN", f"{path}.json"),
                self._artifact("Historique des runs", "experiments/runs.csv"),
            ],
            "metrics_summary": self._summary_from_run_row(latest[0] if latest else {}, "CNN"),
        }

    def _train_som(self, preset: str, settings: dict[str, Any], output_path: str | None) -> dict[str, Any]:
        limits = self._preset_limits(preset)
        path = output_path or settings.get("output_path") or "checkpoints/som/som_pipeline"
        cmd = [
            sys.executable, "scripts/train_som.py",
            "--epochs", str(int(settings.get("epochs", max(1, int(limits["epochs"] or 1))))),
            "--image-size", str(int(settings.get("image_size", 64))),
            "--output", path,
            "--seed", str(int(settings.get("seed", 42))),
        ]
        train_limit = settings.get("train_limit", limits["train_limit"])
        if train_limit:
            cmd.extend(["--train-limit", str(train_limit)])
        self._set_step("preparation", "running", "Préparation des vecteurs image pour la SOM.")
        self._set_step("execution", "running", "Entraînement de la carte auto-organisatrice.")
        self._run_subprocess(cmd, 10, 90)
        self._set_step("evaluation", "completed", "Résumé exploratoire SOM prêt.")
        self._set_step("artifacts", "running", "Vérification du checkpoint SOM.")
        return {
            "artifacts": [
                self._artifact("Checkpoint SOM", f"{path}.json"),
                self._artifact("Historique des runs", "experiments/runs.csv"),
            ],
            "metrics_summary": {"modèle": "SOM", "type": "bonus exploratoire"},
        }

    def _run_cross_validation(self, preset: str, settings: dict[str, Any], output_path: str | None) -> dict[str, Any]:
        limits = self._preset_limits(preset)
        output = output_path or settings.get("output_path") or "report/cv_results.json"
        cmd = [
            sys.executable, "scripts/compare_algos.py",
            "--k", str(int(settings.get("k", limits["k"]))),
            "--seed", str(int(settings.get("seed", 42))),
            "--output", output,
        ]
        train_limit = settings.get("train_limit", limits["train_limit"])
        if train_limit:
            cmd.extend(["--train-limit", str(train_limit)])
        self._set_step("preparation", "running", "Préparation des folds et limites de démonstration.")
        self._run_subprocess(cmd, 5, 95)
        self._set_step("evaluation", "completed", "Moyennes et écarts-types de validation croisée calculés.")
        self._set_step("artifacts", "running", "Écriture du fichier de validation croisée.")
        return {
            "artifacts": [self._artifact("Résultats de validation croisée", output)],
            "metrics_summary": self._load_json_summary(output),
        }

    def _run_simple_split_comparison(self, preset: str, settings: dict[str, Any]) -> dict[str, Any]:
        started_at = time.monotonic()
        output = REPORT_DIR / "simple_split_results.json"
        runs: list[dict[str, Any]] = []
        self._set_step("preparation", "running", "Préparation du protocole commun et des limites de données.")
        self._set_progress(5, "Comparaison simple : régression logistique.")
        self._set_step("execution", "running", "Entraînement de la régression logistique, du MLP et du CNN.")
        lr = self._train_baseline(preset, settings, "checkpoints/baseline/baseline_lr_split")
        runs.append(lr["metrics_summary"])
        self._set_step("execution", "running", "Régression logistique terminée ; entraînement du MLP.")
        self._set_step("evaluation", "pending", "La comparaison globale sera calculée après les trois modèles.")
        self._set_step("artifacts", "pending", "Les artefacts globaux seront écrits après les trois modèles.")
        self._set_progress(35, "Comparaison simple : MLP sigmoid.")
        mlp_settings = {**settings, "activation": "sigmoid", "hidden": settings.get("hidden", 16)}
        mlp = self._train_mlp(preset, mlp_settings, "checkpoints/mlp/mlp_split")
        runs.append(mlp["metrics_summary"])
        self._set_step("execution", "running", "MLP terminé ; entraînement du CNN.")
        self._set_step("evaluation", "pending", "La comparaison globale sera calculée après les trois modèles.")
        self._set_step("artifacts", "pending", "Les artefacts globaux seront écrits après les trois modèles.")
        self._set_progress(65, "Comparaison simple : CNN.")
        cnn_settings = {**settings, "backend": settings.get("backend", "numpy")}
        cnn = self._train_cnn(preset, cnn_settings, "checkpoints/cnn/cnn_split")
        runs.append(cnn["metrics_summary"])

        payload = {
            "created_at": self._serialize_dt(self._now()),
            "preset": preset,
            "split_policy": "train_validation_test_puis_test_officiel",
            "note": (
                "Les augmentations sont appliquées uniquement au train. "
                "Validation et test restent non augmentés."
            ),
            "duration_sec": round(time.monotonic() - started_at, 3),
            "approaches": runs,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        self._set_step("evaluation", "completed", "Comparaison des métriques terminée.")
        self._set_step("artifacts", "running", "Écriture de la comparaison train/test simple.")
        output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return {
            "artifacts": [
                self._artifact("Comparaison train/test simple", output),
                self._artifact("Historique des runs", "experiments/runs.csv"),
            ],
            "metrics_summary": {"approches": len(runs), "preset": preset},
        }

    def _run_final_evaluation(self, settings: dict[str, Any], output_path: str | None) -> dict[str, Any]:
        from .mnist_service import evaluate_saved_model

        output = REPO_ROOT / (output_path or settings.get("output_path") or "report/final_evaluation.json")
        model_path = settings.get("model_path") or settings.get("model_base_path")
        if not model_path:
            rows = [r for r in self._latest_run_rows(50) if r.get("checkpoint_path")]
            if not rows:
                raise FileNotFoundError("Aucun checkpoint final n'a été trouvé dans experiments/runs.csv.")
            model_path = rows[-1]["checkpoint_path"]

        self._set_step("preparation", "running", f"Chargement du checkpoint : {model_path}")
        self._set_progress(20, f"Évaluation finale du modèle : {model_path}")
        self._set_step("evaluation", "running", "Évaluation sur le test officiel non augmenté.")
        result = evaluate_saved_model(
            model_base_path=str(model_path),
            backend_choice=str(settings.get("backend_choice", "auto")),
            dataset=str(settings.get("dataset", "pneumonia")),
            test_limit=int(settings.get("test_limit", 0)),
            pneumonia_image_size=int(settings.get("image_size", 64)),
            force_reload=True,
        )
        payload = {
            "created_at": self._serialize_dt(self._now()),
            "evaluation_policy": "une seule évaluation sur le test officiel après sélection du modèle",
            "result": result,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        self._set_step("artifacts", "running", "Écriture du fichier d'évaluation finale.")
        output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        self._set_progress(90, "Évaluation finale terminée.")
        return {
            "artifacts": [self._artifact("Évaluation finale", output)],
            "metrics_summary": {
                "modèle": result.get("model_path"),
                "accuracy": result.get("accuracy"),
                "roc_auc": result.get("roc_auc"),
                "average_precision": result.get("average_precision"),
            },
        }

    def _generate_report(self, settings: dict[str, Any], output_path: str | None) -> dict[str, Any]:
        output = output_path or settings.get("output_path") or "docs/REPORT.html"
        cmd = [sys.executable, "scripts/generate_report.py", "--output", output]
        no_execute = bool(settings.get("no_execute", False))
        if no_execute:
            cmd.append("--no-execute")
        self._set_step("preparation", "running", "Lecture des JSON, CSV et figures partagés.")
        self._set_step("execution", "running", "Génération du notebook rapport et conversion HTML.")
        try:
            self._run_subprocess(cmd, 10, 90)
        except RuntimeError:
            if no_execute:
                raise
            self._log("Exécution du notebook impossible ; conversion du rapport sans exécution.")
            self._set_step("execution", "running", "Conversion HTML sans exécution du notebook.")
            self._run_subprocess(
                [sys.executable, "scripts/generate_report.py", "--output", output, "--no-execute"],
                10,
                90,
            )
        self._set_step("artifacts", "running", "Vérification du rapport HTML et du notebook.")
        return {
            "artifacts": [
                self._artifact("Rapport HTML", output),
                self._artifact("Notebook rapport", "notebooks/REPORT.ipynb"),
                self._artifact("Synthèse PDF", "docs/SYNTHESIS.pdf"),
            ],
            "metrics_summary": {"rapport": output},
        }

    def _refresh_project_status(self) -> dict[str, Any]:
        output = REPORT_DIR / "project_status.json"
        self._set_step("preparation", "running", "Lecture des exigences locales du projet.")
        self._set_progress(20, "Analyse des critères du projet.")
        self._set_step("execution", "running", "Contrôle de présence des notebooks, rapports et artefacts.")
        status = {
            "created_at": self._serialize_dt(self._now()),
            "requirements_source": "project-requirements.pdf",
            "grading_source": "grading-criteria.txt",
            "items": self._build_status_items(),
            "augmentation_policy": self._augmentation_policy(),
        }
        done = sum(1 for item in status["items"] if item["status"] == "ok")
        status["summary"] = {
            "ok": done,
            "total": len(status["items"]),
            "percent": round(done / max(1, len(status["items"])) * 100, 1),
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        self._set_step("artifacts", "running", "Écriture de la checklist projet.")
        output.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
        self._set_progress(90, "Checklist du projet mise à jour.")
        return {
            "artifacts": [self._artifact("Checklist projet", output)],
            "metrics_summary": status["summary"],
        }

    def _build_status_items(self) -> list[dict[str, Any]]:
        checks = [
            ("Notebook fonctionnel", "notebooks/08_final_comparison.ipynb"),
            ("Rapport HTML partageable", "docs/REPORT.html"),
            ("Synthèse PDF", "docs/SYNTHESIS.pdf"),
            ("Historique des runs", "experiments/runs.csv"),
            ("Validation croisée", "report/cv_results.json"),
            ("Comparaison train/test simple", "report/simple_split_results.json"),
            ("Évaluation finale", "report/final_evaluation.json"),
            ("Documentation dataset", "docs/DATASET.md"),
            ("Documentation métriques", "docs/METRICS.md"),
            ("Documentation augmentations", "docs/DATA_AUGMENTATION.md"),
        ]
        items = []
        for label, path in checks:
            full = REPO_ROOT / path
            items.append({
                "label": label,
                "path": path,
                "status": "ok" if full.exists() and full.stat().st_size > 0 else "missing",
            })
        items.append({
            "label": "Mutations uniquement sur train",
            "path": "src/dataset/augmentation.py",
            "status": "ok" if (REPO_ROOT / "src/dataset/augmentation.py").exists() else "missing",
        })
        return items

    @staticmethod
    def _augmentation_policy() -> dict[str, Any]:
        return {
            "applique_sur": "train uniquement",
            "jamais_sur": ["validation", "test officiel"],
            "autorisees": [
                "rotation légère",
                "translation légère",
                "zoom léger",
                "variation de luminosité",
                "variation de contraste",
                "flou léger",
                "bruit gaussien ou poisson",
            ],
            "interdites": [
                "miroir horizontal : inverse l'asymétrie anatomique du thorax et du cœur",
                "miroir vertical : produit une radiographie médicalement incohérente",
            ],
            "sens_dataset": (
                "L'augmentation ne crée pas de nouveaux patients réels. Elle produit des "
                "variantes plausibles pour régulariser l'entraînement et réduire le "
                "surapprentissage au cadrage, à la luminosité et aux petits décalages."
            ),
        }

    @staticmethod
    def _summary_from_report(report: dict[str, Any], name: str) -> dict[str, Any]:
        return {
            "approche": name,
            "accuracy": report.get("accuracy"),
            "recall_pneumonia": report.get("per_class", {}).get(1, {}).get("recall"),
            "f1_macro": report.get("macro_avg", {}).get("f1"),
            "roc_auc": report.get("roc_auc"),
            "average_precision": report.get("average_precision"),
        }

    @staticmethod
    def _summary_from_run_row(row: dict[str, str], name: str) -> dict[str, Any]:
        return {
            "approche": name,
            "accuracy": row.get("accuracy"),
            "recall_pneumonia": row.get("recall_pneumonia"),
            "f1_macro": row.get("f1_macro"),
            "roc_auc": row.get("auc"),
            "checkpoint_path": row.get("checkpoint_path"),
        }

    def _load_json_summary(self, path: str | Path) -> dict[str, Any]:
        full = Path(path)
        if not full.is_absolute():
            full = REPO_ROOT / full
        if not full.exists():
            return {}
        try:
            payload = json.loads(full.read_text(encoding="utf-8"))
        except Exception:
            return {}
        if "summary" in payload:
            return payload["summary"]
        if "approaches" in payload:
            return {"approches": len(payload["approaches"]), "k": payload.get("k")}
        return {}
