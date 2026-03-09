#!/usr/bin/env python3
"""MNIST CNN Workbench – Gradio UI with live streaming, rich settings and usability improvements.

Live training updates are streamed via Gradio's generator/SSE mechanism (no external
WebSocket server needed – Gradio wraps the generator in a WebSocket/SSE transport
automatically).  A background thread runs the actual training and posts updates into a
``queue.Queue``; the Gradio generator drains that queue and yields UI state updates.
"""

import queue
import threading
import traceback
from pathlib import Path

import numpy as np

import train_mnist
from model_io import load_model, save_model, save_training_state, load_training_state

try:
    import gradio as gr
except ModuleNotFoundError as exc:
    raise RuntimeError(
        "Gradio is required to run this UI. Install it with: pip install gradio"
    ) from exc


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_BASE = REPO_ROOT / "checkpoints" / "mnist_cnn"
MNIST_TRAIN_SAMPLES = 60000
SUPPORTED_BACKENDS = {"auto", "python", "numba"}

# ---------------------------------------------------------------------------
# Global mutable state shared across Gradio callbacks
# ---------------------------------------------------------------------------

STATE = {
    "network": None,
    "model_path": None,
    "backend": None,
}

# Training session state that persists across pause / resume cycles.
# All fields are reset when "Start (new)" is clicked, and preserved when
# "Pause" is clicked so "Resume" can continue where it left off.
TRAIN_SESSION = {
    # Control flags (threading.Event) – created per-run
    "stop_flag": None,       # set → abort + save
    "pause_flag": None,      # set → pause after current step

    # Accumulated metrics (persist across pause/resume)
    "epoch_losses": [],
    "epoch_accuracies": [],
    "log_lines": [],

    # Position within the training loop
    "completed_epochs": 0,   # how many full epochs are done
    "last_step": 0,          # last completed step within the current epoch
    "total_epochs": 0,       # target total epochs requested
    "is_paused": False,      # True when the user clicked Pause and the loop stopped

    # Dataset config used for this session (so resume uses the same data)
    "backend_name": None,
    "learning_rate": 0.01,
    "lr_decay": 1.0,
    "train_limit": None,
    "test_limit": None,
    "seed": 42,
    "save_path": "",
    "checkpoint_every": 0,
    "early_stop_patience": 0,

    # Early-stop tracking
    "best_epoch_loss": float("inf"),
    "patience_counter": 0,
}


# ---------------------------------------------------------------------------
# Backend helpers
# ---------------------------------------------------------------------------

def _backend_to_flags(backend_value):
    return {"use_numba": backend_value == "numba"}


def _normalize_model_path(model_path):
    raw_path = str(model_path).strip() if model_path is not None else ""
    if not raw_path:
        raise ValueError("Model base path is empty.")
    return str(Path(raw_path).with_suffix(".json"))


def _backend_from_network(network):
    module_name = network.__class__.__module__
    return "numba" if module_name.startswith("cnn.numba") else "python"


def _clear_model_cache():
    STATE["network"] = None
    STATE["model_path"] = None
    STATE["backend"] = None


def _load_or_reuse_model(model_path, backend_choice, *, force_reload=False):
    if backend_choice not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unsupported backend choice '{backend_choice}'. "
            f"Expected one of {sorted(SUPPORTED_BACKENDS)}."
        )

    normalized = _normalize_model_path(model_path)
    if not Path(normalized).exists():
        raise FileNotFoundError(f"Model checkpoint not found: {normalized}")

    if (
        not force_reload
        and STATE["network"] is not None
        and STATE["model_path"] == normalized
        and (backend_choice == "auto" or STATE["backend"] == backend_choice)
    ):
        return STATE["network"], STATE["backend"]

    backend_arg = None if backend_choice == "auto" else backend_choice
    network = load_model(normalized, backend=backend_arg)

    selected_backend = _backend_from_network(network)

    STATE["network"] = network
    STATE["model_path"] = normalized
    STATE["backend"] = selected_backend
    return network, selected_backend


# ---------------------------------------------------------------------------
# MNIST data helpers
# ---------------------------------------------------------------------------

def _load_test_subset(test_limit, seed):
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
        test_images, test_labels, rows, cols, test_limit, seed
    )
    return test_dataset, test_raw_labels


# ---------------------------------------------------------------------------
# Image preprocessing for the draw-digit tab
# ---------------------------------------------------------------------------

def _extract_image_array(image_input):
    if image_input is None:
        return None
    if isinstance(image_input, dict):
        if image_input.get("composite") is not None:
            image_input = image_input["composite"]
        elif image_input.get("layers"):
            image_input = image_input["layers"][-1]
        elif image_input.get("background") is not None:
            image_input = image_input["background"]
    return np.asarray(image_input)


def _preprocess_drawn_image(image_input):
    from PIL import Image

    image = _extract_image_array(image_input)
    if image is None:
        raise ValueError("No drawing provided.")

    if image.ndim == 3:
        image = image[..., :3].mean(axis=2)

    image = image.astype(np.float32)
    if image.max() > 1.0:
        image /= 255.0

    # Avoid random predictions when nothing is drawn.
    if float(image.max() - image.min()) < 0.02:
        raise ValueError("Canvas appears empty. Draw a digit before predicting.")

    # Invert if background is light (MNIST is white-on-black)
    if image.mean() > 0.5:
        image = 1.0 - image

    image = np.clip(image, 0.0, 1.0)
    pil_image = Image.fromarray((image * 255.0).astype(np.uint8), mode="L")
    pil_image = pil_image.resize((28, 28), Image.Resampling.BILINEAR)
    arr = np.asarray(pil_image, dtype=np.float32) / 255.0
    return [arr.tolist()]


# ---------------------------------------------------------------------------
# Training with live-streaming + pause / resume / stop-and-save
# ---------------------------------------------------------------------------

def _reset_session():
    """Wipe the persistent training session so the next run starts fresh."""
    TRAIN_SESSION["stop_flag"] = None
    TRAIN_SESSION["pause_flag"] = None
    TRAIN_SESSION["epoch_losses"] = []
    TRAIN_SESSION["epoch_accuracies"] = []
    TRAIN_SESSION["log_lines"] = []
    TRAIN_SESSION["completed_epochs"] = 0
    TRAIN_SESSION["last_step"] = 0
    TRAIN_SESSION["total_epochs"] = 0
    TRAIN_SESSION["is_paused"] = False
    TRAIN_SESSION["best_epoch_loss"] = float("inf")
    TRAIN_SESSION["patience_counter"] = 0


def _build_training_meta() -> dict:
    """Snapshot everything needed to resume later (written to session JSON)."""
    return {
        "completed_epochs": TRAIN_SESSION["completed_epochs"],
        "last_step": TRAIN_SESSION["last_step"],
        "total_epochs": TRAIN_SESSION["total_epochs"],
        "epoch_losses": TRAIN_SESSION["epoch_losses"],
        "epoch_accuracies": TRAIN_SESSION["epoch_accuracies"],
        "log_lines": TRAIN_SESSION["log_lines"][-200:],
        "best_epoch_loss": TRAIN_SESSION["best_epoch_loss"],
        "patience_counter": TRAIN_SESSION["patience_counter"],
        "backend_name": TRAIN_SESSION["backend_name"],
        "learning_rate": TRAIN_SESSION["learning_rate"],
        "lr_decay": TRAIN_SESSION["lr_decay"],
        "train_limit": TRAIN_SESSION["train_limit"],
        "test_limit": TRAIN_SESSION["test_limit"],
        "seed": TRAIN_SESSION["seed"],
        "save_path": TRAIN_SESSION["save_path"],
        "checkpoint_every": TRAIN_SESSION["checkpoint_every"],
        "early_stop_patience": TRAIN_SESSION["early_stop_patience"],
    }


def _restore_session_from_meta(meta: dict):
    """Populate TRAIN_SESSION from a loaded meta dict."""
    TRAIN_SESSION["completed_epochs"] = meta.get("completed_epochs", 0)
    TRAIN_SESSION["last_step"] = meta.get("last_step", 0)
    TRAIN_SESSION["total_epochs"] = meta.get("total_epochs", 0)
    TRAIN_SESSION["epoch_losses"] = meta.get("epoch_losses", [])
    TRAIN_SESSION["epoch_accuracies"] = meta.get("epoch_accuracies", [])
    TRAIN_SESSION["log_lines"] = meta.get("log_lines", [])
    TRAIN_SESSION["best_epoch_loss"] = meta.get("best_epoch_loss", float("inf"))
    TRAIN_SESSION["patience_counter"] = meta.get("patience_counter", 0)
    TRAIN_SESSION["backend_name"] = meta.get("backend_name")
    TRAIN_SESSION["learning_rate"] = meta.get("learning_rate", 0.01)
    TRAIN_SESSION["lr_decay"] = meta.get("lr_decay", 1.0)
    TRAIN_SESSION["train_limit"] = meta.get("train_limit")
    TRAIN_SESSION["test_limit"] = meta.get("test_limit")
    TRAIN_SESSION["seed"] = meta.get("seed", 42)
    TRAIN_SESSION["save_path"] = meta.get("save_path", "")
    TRAIN_SESSION["checkpoint_every"] = meta.get("checkpoint_every", 0)
    TRAIN_SESSION["early_stop_patience"] = meta.get("early_stop_patience", 0)
    TRAIN_SESSION["is_paused"] = True  # mark as paused so resume kicks in


def train_from_ui(
    backend,
    epochs,
    learning_rate,
    lr_decay,
    train_limit,
    test_limit,
    seed,
    save_base_path,
    checkpoint_every,
    early_stop_patience,
    resume_from_disk,
):
    """Generator that yields incremental UI updates during training.

    Gradio's ``gr.Button.click(…)`` with a generator function streams partial
    updates to the browser via WebSocket/SSE, giving real-time feedback.

    ``resume_from_disk``
        If *True*, the function tries to load a ``_session.json`` sidecar next
        to the model checkpoint and continue from where training left off.
        If *False* **and** TRAIN_SESSION["is_paused"] is True we still resume
        the in-memory session.
    """
    # ---- Normalise parameters ----
    epochs = int(epochs)
    learning_rate = float(learning_rate)
    lr_decay = float(lr_decay)
    train_limit_val = None if int(train_limit) == 0 else int(train_limit)
    test_limit_val = None if int(test_limit) == 0 else int(test_limit)
    seed = int(seed)
    checkpoint_every = int(checkpoint_every)
    early_stop_patience = int(early_stop_patience)
    save_path = save_base_path.strip() if isinstance(save_base_path, str) else ""

    # ---- Decide: fresh start, in-memory resume, or disk resume ----
    resuming = False
    start_epoch = 0
    start_step = 0

    disk_resume_error = None
    disk_resume_requested = bool(resume_from_disk and save_path)

    if disk_resume_requested:
        # Try loading session from disk
        try:
            session_json = str(Path(save_path).with_suffix(".json"))
            network, meta = load_training_state(session_json, backend=backend)
            _restore_session_from_meta(meta)
            STATE["network"] = network
            STATE["model_path"] = session_json
            STATE["backend"] = TRAIN_SESSION["backend_name"] or backend
            start_epoch = TRAIN_SESSION["completed_epochs"]
            start_step = TRAIN_SESSION["last_step"]
            # Respect UI epochs override: total_epochs = start_epoch + user-requested
            TRAIN_SESSION["total_epochs"] = start_epoch + epochs
            resuming = True
        except Exception as exc:
            # No valid session on disk – fall through to fresh start
            disk_resume_error = str(exc)

    if (
        not resuming
        and not disk_resume_requested
        and TRAIN_SESSION["is_paused"]
        and STATE["network"] is not None
    ):
        # Resume from in-memory pause
        start_epoch = TRAIN_SESSION["completed_epochs"]
        start_step = TRAIN_SESSION["last_step"]
        TRAIN_SESSION["total_epochs"] = start_epoch + epochs
        resuming = True

    if not resuming:
        _reset_session()
        TRAIN_SESSION["total_epochs"] = epochs
        TRAIN_SESSION["backend_name"] = backend
        TRAIN_SESSION["learning_rate"] = learning_rate
        TRAIN_SESSION["lr_decay"] = lr_decay
        TRAIN_SESSION["train_limit"] = train_limit_val
        TRAIN_SESSION["test_limit"] = test_limit_val
        TRAIN_SESSION["seed"] = seed
        TRAIN_SESSION["save_path"] = save_path
        TRAIN_SESSION["checkpoint_every"] = checkpoint_every
        TRAIN_SESSION["early_stop_patience"] = early_stop_patience

    # Use session values (they may differ on resume)
    s_backend = TRAIN_SESSION["backend_name"] or backend
    s_lr = TRAIN_SESSION["learning_rate"]
    s_lr_decay = TRAIN_SESSION["lr_decay"]
    s_train_limit = TRAIN_SESSION["train_limit"]
    s_test_limit = TRAIN_SESSION["test_limit"]
    s_seed = TRAIN_SESSION["seed"]
    s_save_path = TRAIN_SESSION["save_path"]
    s_ckpt_every = TRAIN_SESSION["checkpoint_every"]
    s_es_patience = TRAIN_SESSION["early_stop_patience"]
    total_epochs = TRAIN_SESSION["total_epochs"]

    TRAIN_SESSION["is_paused"] = False

    # ---- shared state between training thread and this generator ----
    result_queue: queue.Queue = queue.Queue()
    stop_flag = threading.Event()
    pause_flag = threading.Event()
    TRAIN_SESSION["stop_flag"] = stop_flag
    TRAIN_SESSION["pause_flag"] = pause_flag

    loss_history: list = []        # per-step within a single epoch
    epoch_losses = TRAIN_SESSION["epoch_losses"]
    epoch_accuracies = TRAIN_SESSION["epoch_accuracies"]
    log_lines = TRAIN_SESSION["log_lines"]

    best_epoch_loss = TRAIN_SESSION["best_epoch_loss"]
    patience_counter = TRAIN_SESSION["patience_counter"]

    def _append_log(msg: str):
        log_lines.append(msg)
        if len(log_lines) > 500:
            log_lines.pop(0)

    # ---- live chart ----
    def _make_loss_plot():
        try:
            import plotly.graph_objects as go  # type: ignore

            fig = go.Figure()
            if epoch_losses:
                fig.add_trace(
                    go.Scatter(
                        x=list(range(1, len(epoch_losses) + 1)),
                        y=epoch_losses,
                        mode="lines+markers",
                        name="Mean epoch loss",
                        line={"color": "#4C8BF5"},
                    )
                )
            if epoch_accuracies:
                fig.add_trace(
                    go.Scatter(
                        x=list(range(1, len(epoch_accuracies) + 1)),
                        y=epoch_accuracies,
                        mode="lines+markers",
                        name="Test accuracy",
                        yaxis="y2",
                        line={"color": "#F5A623"},
                    )
                )
            fig.update_layout(
                title="Training curves",
                xaxis_title="Epoch",
                yaxis_title="Loss",
                yaxis2={
                    "title": "Accuracy",
                    "overlaying": "y",
                    "side": "right",
                    "range": [0, 1],
                },
                margin={"l": 40, "r": 40, "t": 40, "b": 30},
                height=300,
            )
            return fig
        except ImportError:
            return None

    def _fmt_log():
        return "\n".join(log_lines[-60:])

    # ---- per-step callback (runs inside training thread) ----
    def on_step(epoch, step, total_steps, loss):
        loss_history.append(loss)
        # Record position so pause can snapshot it
        TRAIN_SESSION["last_step"] = step + 1  # +1 = this step is done
        if stop_flag.is_set() or pause_flag.is_set():
            return True  # abort the inner loop
        result_queue.put(
            {
                "type": "step",
                "epoch": epoch,
                "step": step,
                "total_steps": total_steps,
                "loss": loss,
            }
        )
        return False

    # ---- training worker thread ----
    def _train_worker():
        nonlocal best_epoch_loss, patience_counter

        try:
            action = "resume" if resuming else "start"
            if disk_resume_error is not None:
                _append_log(
                    "[resume] disk checkpoint load failed; starting a new run. "
                    f"Reason: {disk_resume_error}"
                )
            _append_log(
                f"[{action}] backend={s_backend}  epochs={start_epoch}→{total_epochs}"
                f"  lr={s_lr}  lr_decay={s_lr_decay}"
                f"  train_limit={s_train_limit}  test_limit={s_test_limit}"
                f"  seed={s_seed}  step={start_step}"
            )
            result_queue.put({"type": "log", "text": _fmt_log()})

            flags = _backend_to_flags(s_backend)
            _backend_mod = train_mnist.load_backend(**flags)
            data_dir = REPO_ROOT / "data" / "mnist"

            # Load data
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
                tr_imgs, tr_lbls, tr_rows, tr_cols, s_train_limit, s_seed
            )
            te_dataset, _, te_raw = train_mnist.build_subset(
                te_imgs, te_lbls, te_rows, te_cols, s_test_limit, s_seed + 1
            )

            # Build or reuse network
            if resuming and STATE["network"] is not None:
                network = STATE["network"]
            else:
                network = train_mnist.build_network(_backend_mod)

            remaining_epochs = total_epochs - start_epoch

            for ep_offset in range(remaining_epochs):
                ep = start_epoch + ep_offset

                if stop_flag.is_set() or pause_flag.is_set():
                    break

                effective_lr = s_lr * (s_lr_decay ** ep)
                first_step = start_step if ep_offset == 0 else 0

                _append_log(f"[epoch {ep + 1}/{total_epochs}] lr={effective_lr:.6f}"
                            + (f"  resuming from step {first_step}" if first_step else ""))
                result_queue.put({"type": "epoch_start", "epoch": ep, "text": _fmt_log()})

                loss_history.clear()

                network.train(
                    dataset=tr_dataset,
                    true_labels=tr_targets,
                    epochs=1,
                    learning_rate=effective_lr,
                    on_step=on_step,
                    start_epoch=ep,
                    start_step=first_step,
                )

                if stop_flag.is_set() or pause_flag.is_set():
                    # We didn't finish this epoch fully
                    break

                # Epoch completed
                TRAIN_SESSION["last_step"] = 0  # reset for next epoch
                TRAIN_SESSION["completed_epochs"] = ep + 1

                mean_loss = (sum(loss_history) / len(loss_history)) if loss_history else float("nan")
                epoch_losses.append(mean_loss)

                acc = train_mnist.evaluate_accuracy(network, te_dataset, te_raw)
                epoch_accuracies.append(acc)

                _append_log(
                    f"[epoch {ep + 1}/{total_epochs}] mean_loss={mean_loss:.4f}  "
                    f"test_acc={acc * 100:.2f}%"
                )

                # Periodic checkpoint
                if s_save_path and s_ckpt_every > 0 and (ep + 1) % s_ckpt_every == 0:
                    ckpt_path = f"{s_save_path}_ep{ep + 1}"
                    saved_m, saved_s = save_training_state(
                        network, ckpt_path, training_meta=_build_training_meta()
                    )
                    _append_log(f"[checkpoint] saved → {saved_m}")

                # Early stopping
                if s_es_patience > 0:
                    if mean_loss < best_epoch_loss:
                        best_epoch_loss = mean_loss
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        if patience_counter >= s_es_patience:
                            _append_log(
                                f"[early stop] no improvement for {patience_counter} epochs — stopping."
                            )
                            TRAIN_SESSION["best_epoch_loss"] = best_epoch_loss
                            TRAIN_SESSION["patience_counter"] = patience_counter
                            result_queue.put({"type": "epoch_end", "epoch": ep, "text": _fmt_log()})
                            break

                TRAIN_SESSION["best_epoch_loss"] = best_epoch_loss
                TRAIN_SESSION["patience_counter"] = patience_counter
                result_queue.put({"type": "epoch_end", "epoch": ep, "text": _fmt_log()})

            # ---- Determine outcome: paused, stopped, or done ----
            STATE["network"] = network
            STATE["backend"] = s_backend

            if pause_flag.is_set():
                TRAIN_SESSION["is_paused"] = True
                if s_save_path:
                    saved_m, saved_s = save_training_state(
                        network, s_save_path, training_meta=_build_training_meta()
                    )
                    _append_log(f"[paused] model + session saved → {saved_m}")
                    STATE["model_path"] = str(Path(s_save_path).with_suffix(".json"))
                else:
                    _append_log("[paused] session kept in memory (no save path).")
                result_queue.put({"type": "paused", "text": _fmt_log()})

            elif stop_flag.is_set():
                if s_save_path:
                    saved_m, saved_s = save_training_state(
                        network, s_save_path, training_meta=_build_training_meta()
                    )
                    _append_log(f"[stopped] model + session saved → {saved_m}")
                    STATE["model_path"] = str(Path(s_save_path).with_suffix(".json"))
                else:
                    _append_log("[stopped] training aborted (no save path).")
                result_queue.put({"type": "stopped", "text": _fmt_log()})

            else:
                # Natural finish
                if s_save_path:
                    saved_m, saved_s = save_training_state(
                        network, s_save_path, training_meta=_build_training_meta()
                    )
                    _append_log(f"[done] final model + session saved → {saved_m}")
                    STATE["model_path"] = str(Path(s_save_path).with_suffix(".json"))
                else:
                    _append_log("[done] training complete (not saved – empty path).")
                result_queue.put({"type": "done", "text": _fmt_log()})

        except Exception as exc:
            err = f"Training failed: {exc}\n\n{traceback.format_exc()}"
            _append_log(err)
            result_queue.put({"type": "error", "text": _fmt_log()})

    thread = threading.Thread(target=_train_worker, daemon=True)
    thread.start()

    # ---- generator: drain queue and stream updates to Gradio ----
    # outputs: [train_log, train_progress, train_chart,
    #           start_btn, pause_btn, stop_btn, resume_disk_chk]
    total_steps_per_epoch = (
        MNIST_TRAIN_SAMPLES
        if s_train_limit is None
        else min(max(int(s_train_limit), 0), MNIST_TRAIN_SAMPLES)
    )
    remaining = max(total_epochs - start_epoch, 0)
    initial_offset = min(max(start_step, 0), total_steps_per_epoch) if remaining > 0 else 0
    total_steps = max(remaining * total_steps_per_epoch - initial_offset, 0)
    global_step = 0

    # Initial UI state
    yield (
        gr.update(value="⏳ " + ("Resuming" if resuming else "Starting") + " training…"),
        gr.update(value=0),
        gr.update(value=_make_loss_plot()),
        gr.update(interactive=False),   # start btn
        gr.update(interactive=True),    # pause btn
        gr.update(interactive=True),    # stop btn
        gr.update(interactive=False),   # resume checkbox
    )

    while True:
        try:
            event = result_queue.get(timeout=0.15)
        except queue.Empty:
            pct = min(100, int(global_step / max(total_steps, 1) * 100))
            yield (
                gr.update(),
                gr.update(value=pct),
                gr.update(value=_make_loss_plot()),
                gr.update(interactive=False),
                gr.update(interactive=True),
                gr.update(interactive=True),
                gr.update(interactive=False),
            )
            continue

        etype = event.get("type", "")

        if etype in ("done", "error"):
            final_text = event.get("text", _fmt_log())
            progress_update = gr.update(value=100) if etype == "done" else gr.update()
            yield (
                gr.update(value=final_text),
                progress_update,
                gr.update(value=_make_loss_plot()),
                gr.update(interactive=True, value="▶ Start (new)"),
                gr.update(interactive=False),
                gr.update(interactive=False),
                gr.update(interactive=True),
            )
            break

        if etype in ("paused", "stopped"):
            final_text = event.get("text", _fmt_log())
            is_paused = etype == "paused"
            yield (
                gr.update(value=final_text),
                gr.update(),
                gr.update(value=_make_loss_plot()),
                gr.update(interactive=True,
                          value="▶ Resume" if is_paused else "▶ Start (new)"),
                gr.update(interactive=False),
                gr.update(interactive=False),
                gr.update(interactive=True),
            )
            break

        if etype == "step":
            global_step += 1
            pct = min(100, int(global_step / max(total_steps, 1) * 100))
            step_info = (
                f"Epoch {event['epoch'] + 1}/{total_epochs} | "
                f"Step {event['step'] + 1}/{event['total_steps']} | "
                f"Loss {event['loss']:.4f}"
            )
            yield (
                gr.update(value=step_info),
                gr.update(value=pct),
                gr.update(value=_make_loss_plot()),
                gr.update(interactive=False),
                gr.update(interactive=True),
                gr.update(interactive=True),
                gr.update(interactive=False),
            )

        elif etype in ("log", "epoch_start", "epoch_end"):
            pct = min(100, int(global_step / max(total_steps, 1) * 100))
            yield (
                gr.update(value=event.get("text", "")),
                gr.update(value=pct),
                gr.update(value=_make_loss_plot()),
                gr.update(interactive=False),
                gr.update(interactive=True),
                gr.update(interactive=True),
                gr.update(interactive=False),
            )


# ---- Button handlers for Pause / Stop & Save ----

def _pause_training_fn():
    """Signal the training loop to pause after the current step."""
    flag = TRAIN_SESSION.get("pause_flag")
    if flag is not None:
        flag.set()
    return gr.update(value="⏸ Pause requested — finishing current step…")


def _stop_and_save_training_fn():
    """Signal the training loop to stop and save everything."""
    flag = TRAIN_SESSION.get("stop_flag")
    if flag is not None:
        flag.set()
    return gr.update(value="⛔ Stop & save requested — finishing current step…")


# ---------------------------------------------------------------------------
# Evaluate saved model (per-class breakdown)
# ---------------------------------------------------------------------------

def test_saved_model(model_base_path, backend_choice, test_limit, seed, force_reload):
    try:
        network, backend_used = _load_or_reuse_model(
            model_base_path,
            backend_choice,
            force_reload=bool(force_reload),
        )
        test_dataset, test_labels = _load_test_subset(
            None if int(test_limit) == 0 else int(test_limit),
            int(seed),
        )
        accuracy = train_mnist.evaluate_accuracy(network, test_dataset, test_labels)

        class_correct = [0] * 10
        class_total = [0] * 10
        for sample, true_label in zip(test_dataset, test_labels):
            pred = network.predict(sample)
            predicted = int(np.argmax(pred))
            class_total[true_label] += 1
            if predicted == true_label:
                class_correct[true_label] += 1

        lines = [
            f"Model      : {Path(model_base_path).with_suffix('.json')}",
            f"Backend    : {backend_used}",
            f"Samples    : {len(test_labels)}",
            f"Accuracy   : {accuracy * 100:.2f}%",
            "",
            "Per-class accuracy:",
        ]
        for digit in range(10):
            if class_total[digit]:
                pct = class_correct[digit] / class_total[digit] * 100
                lines.append(
                    f"  digit {digit}: {pct:.1f}%  ({class_correct[digit]}/{class_total[digit]})"
                )
        return "\n".join(lines)
    except Exception as exc:
        return f"Test failed: {exc}\n\n{traceback.format_exc()}"


# ---------------------------------------------------------------------------
# Predict drawn digit
# ---------------------------------------------------------------------------

def predict_drawn_digit(model_base_path, backend_choice, drawing_input, top_k, force_reload=False):
    try:
        network, backend_used = _load_or_reuse_model(
            model_base_path,
            backend_choice,
            force_reload=bool(force_reload),
        )
        cnn_tensor = _preprocess_drawn_image(drawing_input)
        probabilities = network.predict(cnn_tensor)

        if not isinstance(probabilities, (list, tuple, np.ndarray)):
            probabilities = [float(probabilities)]
        probabilities = [float(v) for v in probabilities]

        predicted_digit = int(np.argmax(probabilities))
        top_k = max(1, min(int(top_k), 10))
        ranking = sorted(enumerate(probabilities), key=lambda x: x[1], reverse=True)[:top_k]

        lines = [
            f"Backend        : {backend_used}",
            f"Predicted digit: {predicted_digit}",
            "",
            f"Top-{top_k} probabilities:",
        ]
        for digit, score in ranking:
            bar = "█" * int(score * 20)
            lines.append(f"  {digit}: {score:.4f}  {bar}")
        return "\n".join(lines)
    except Exception as exc:
        return f"Prediction failed: {exc}\n\n{traceback.format_exc()}"


# ---------------------------------------------------------------------------
# Checkpoint browser
# ---------------------------------------------------------------------------

def _list_checkpoints():
    ckpt_dir = REPO_ROOT / "checkpoints"
    if not ckpt_dir.exists():
        return []
    checkpoints = [
        str(p)
        for p in ckpt_dir.glob("*.json")
        if not p.name.endswith("_session.json")
    ]
    return sorted(checkpoints)


def refresh_checkpoints(current_value=None):
    choices = _list_checkpoints()
    selected = current_value if current_value in choices else (choices[0] if choices else None)
    return gr.update(choices=choices, value=selected)


def _apply_checkpoint_path(selected_checkpoint, current_model_path):
    return selected_checkpoint if selected_checkpoint else current_model_path


# ---------------------------------------------------------------------------
# Draw component (version-compatible)
# ---------------------------------------------------------------------------

def _make_draw_component():
    label = "Draw a digit (large stroke, centered)"

    if hasattr(gr, "Sketchpad"):
        sketchpad_variants = [
            {"label": label, "height": 320, "width": 320, "image_mode": "L"},
            {"label": label, "height": 320, "width": 320},
            {"label": label},
        ]
        for kwargs in sketchpad_variants:
            try:
                return gr.Sketchpad(**kwargs)
            except TypeError:
                continue

    image_variants = [
        {
            "label": label,
            "source": "canvas",
            "tool": "sketch",
            "type": "numpy",
            "image_mode": "L",
            "shape": (320, 320),
        },
        {
            "label": label,
            "sources": ["upload", "clipboard"],
            "tool": "sketch",
            "type": "numpy",
            "image_mode": "L",
            "height": 320,
            "width": 320,
        },
        {
            "label": "Upload a digit image",
            "sources": ["upload", "clipboard"],
            "type": "numpy",
            "image_mode": "L",
        },
    ]
    for kwargs in image_variants:
        try:
            return gr.Image(**kwargs)
        except TypeError:
            continue

    return gr.Image(label="Digit image", type="numpy")


# ---------------------------------------------------------------------------
# UI layout
# ---------------------------------------------------------------------------

def build_ui():
    with gr.Blocks(title="MNIST CNN Workbench", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "## 🧠 MNIST CNN Workbench\n"
            "Train, evaluate and interactively test your convolutional neural network.\n"
            "_Live training updates are streamed in real time via WebSocket._"
        )

        # ------------------------------------------------------------------ #
        # Tab 1 – Train                                                        #
        # ------------------------------------------------------------------ #
        with gr.Tab("🏋️ Train"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### Backend & Data")
                    backend = gr.Radio(
                        choices=["python", "numba"],
                        value="python",
                        label="Backend",
                        info="Use 'numba' only if CUDA + numba are installed.",
                    )
                    with gr.Row():
                        train_limit = gr.Number(
                            value=1000, precision=0, minimum=0,
                            label="Train samples (0 = all)",
                        )
                        test_limit = gr.Number(
                            value=200, precision=0, minimum=0,
                            label="Test samples (0 = all)",
                        )
                    seed = gr.Number(value=42, precision=0, label="Random seed")

                with gr.Column(scale=1):
                    gr.Markdown("### Hyperparameters")
                    epochs = gr.Slider(
                        minimum=1, maximum=100, value=2, step=1, label="Epochs",
                    )
                    learning_rate = gr.Number(
                        value=0.01, label="Initial learning rate",
                        info="Starting LR — optionally decayed each epoch.",
                    )
                    lr_decay = gr.Slider(
                        minimum=0.5, maximum=1.0, value=1.0, step=0.01,
                        label="LR decay factor (per epoch)",
                        info="1.0 = no decay.  0.95 → 5 % reduction per epoch.",
                    )

                with gr.Column(scale=1):
                    gr.Markdown("### Save & Checkpointing")
                    save_base_path = gr.Textbox(
                        value=str(DEFAULT_MODEL_BASE),
                        label="Save base path",
                        info="Final model saved as <path>.json; session as <path>_session.json",
                    )
                    checkpoint_every = gr.Number(
                        value=0, precision=0, minimum=0,
                        label="Checkpoint every N epochs (0 = off)",
                        info="Intermediate saves as <path>_epN.json + _session.json",
                    )
                    early_stop_patience = gr.Number(
                        value=0, precision=0, minimum=0,
                        label="Early-stop patience (0 = off)",
                        info="Stop when loss does not improve for N epochs.",
                    )

            with gr.Row():
                resume_from_disk = gr.Checkbox(
                    value=False,
                    label="Resume from disk checkpoint",
                    info="Load model + session from save path and continue training.",
                )

            with gr.Row():
                train_button = gr.Button("▶ Start (new)", variant="primary", scale=2)
                pause_button = gr.Button("⏸ Pause", variant="secondary", interactive=False, scale=1)
                stop_button = gr.Button("⏹ Stop & Save", variant="stop", interactive=False, scale=1)

            train_progress = gr.Slider(
                minimum=0, maximum=100, value=0, step=1,
                label="Progress (%)", interactive=False,
            )
            train_log = gr.Textbox(
                label="Live training log", lines=12, max_lines=25,
                autoscroll=True, interactive=False,
            )

            # Live loss chart (requires plotly)
            try:
                import plotly  # noqa: F401
                train_chart = gr.Plot(label="Training curves (loss + accuracy)")
            except ImportError:
                train_chart = gr.Textbox(
                    value="Install plotly for live charts:  pip install plotly",
                    label="Chart unavailable",
                    interactive=False,
                )

            train_outputs = [
                train_log, train_progress, train_chart,
                train_button, pause_button, stop_button, resume_from_disk,
            ]

            train_button.click(
                fn=train_from_ui,
                inputs=[
                    backend, epochs, learning_rate, lr_decay,
                    train_limit, test_limit, seed,
                    save_base_path, checkpoint_every, early_stop_patience,
                    resume_from_disk,
                ],
                outputs=train_outputs,
            )
            pause_button.click(fn=_pause_training_fn, outputs=[train_log])
            stop_button.click(fn=_stop_and_save_training_fn, outputs=[train_log])

        # ------------------------------------------------------------------ #
        # Tab 2 – Evaluate saved model                                         #
        # ------------------------------------------------------------------ #
        with gr.Tab("📊 Evaluate Model"):
            with gr.Row():
                with gr.Column(scale=2):
                    gr.Markdown("### Model Selection")
                    eval_model_path = gr.Textbox(
                        value=str(DEFAULT_MODEL_BASE),
                        label="Model base path (.json added automatically)",
                    )
                    with gr.Row():
                        eval_refresh_btn = gr.Button("🔄 Refresh checkpoints")
                        eval_force_reload = gr.Checkbox(
                            value=False,
                            label="Force reload from disk",
                            info="Ignore cache and always read the file again.",
                        )
                    eval_ckpt_picker = gr.Dropdown(
                        choices=_list_checkpoints(),
                        label="Saved checkpoints",
                        allow_custom_value=True,
                    )

                with gr.Column(scale=1):
                    gr.Markdown("### Evaluation Settings")
                    eval_backend = gr.Radio(
                        choices=["auto", "python", "numba"],
                        value="auto",
                        label="Backend override",
                    )
                    eval_test_limit = gr.Number(
                        value=500, precision=0, minimum=0,
                        label="Test samples (0 = all)",
                    )
                    eval_seed = gr.Number(value=123, precision=0, label="Seed")

            test_button = gr.Button("🧪 Run Evaluation", variant="primary")
            test_output = gr.Textbox(label="Evaluation results", lines=16, interactive=False)
            eval_ckpt_picker.change(
                fn=_apply_checkpoint_path,
                inputs=[eval_ckpt_picker, eval_model_path],
                outputs=[eval_model_path],
            )
            eval_refresh_btn.click(
                fn=refresh_checkpoints,
                inputs=[eval_ckpt_picker],
                outputs=[eval_ckpt_picker],
            )
            test_button.click(
                fn=test_saved_model,
                inputs=[eval_model_path, eval_backend, eval_test_limit, eval_seed, eval_force_reload],
                outputs=test_output,
            )

        # ------------------------------------------------------------------ #
        # Tab 3 – Draw a digit                                                 #
        # ------------------------------------------------------------------ #
        with gr.Tab("✏️ Draw Digit"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### Model Selection")
                    draw_model_path = gr.Textbox(
                        value=str(DEFAULT_MODEL_BASE),
                        label="Model base path",
                    )
                    with gr.Row():
                        draw_refresh_btn = gr.Button("🔄 Refresh checkpoints")
                        use_loaded = gr.Checkbox(
                            value=True,
                            label="Reuse cached model",
                            info="Disable to force a fresh disk load before prediction.",
                        )
                    draw_ckpt_picker = gr.Dropdown(
                        choices=_list_checkpoints(),
                        label="Saved checkpoints",
                        allow_custom_value=True,
                    )
                    draw_backend = gr.Radio(
                        choices=["auto", "python", "numba"],
                        value="auto",
                        label="Backend override",
                    )
                    top_k = gr.Slider(
                        minimum=1, maximum=10, value=3, step=1,
                        label="Top-K predictions to show",
                    )

                with gr.Column(scale=1):
                    gr.Markdown("### Canvas")
                    drawing = _make_draw_component()
                    gr.Markdown(
                        "_Tip: draw one centered digit with a thick stroke for best results._"
                    )
                    with gr.Row():
                        predict_button = gr.Button("🔮 Predict", variant="primary")
                        clear_button = gr.ClearButton(
                            components=[drawing], value="🗑 Clear canvas"
                        )

            predict_output = gr.Textbox(label="Prediction", lines=10, interactive=False)
            draw_ckpt_picker.change(
                fn=_apply_checkpoint_path,
                inputs=[draw_ckpt_picker, draw_model_path],
                outputs=[draw_model_path],
            )
            draw_refresh_btn.click(
                fn=refresh_checkpoints,
                inputs=[draw_ckpt_picker],
                outputs=[draw_ckpt_picker],
            )

            def _predict_with_reuse(model_path, backend_choice, drawing_input, top_k_val, reuse):
                force_reload = not bool(reuse)
                if force_reload:
                    _clear_model_cache()
                return predict_drawn_digit(
                    model_path,
                    backend_choice,
                    drawing_input,
                    top_k_val,
                    force_reload=force_reload,
                )

            predict_button.click(
                fn=_predict_with_reuse,
                inputs=[draw_model_path, draw_backend, drawing, top_k, use_loaded],
                outputs=predict_output,
            )

        # ------------------------------------------------------------------ #
        # Tab 4 – Help                                                         #
        # ------------------------------------------------------------------ #
        with gr.Tab("ℹ️ Help"):
            gr.Markdown(
                """
### How to use this workbench

**🏋️ Train tab**
- Choose *python* (pure Python, CPU only) or *numba* (CUDA-accelerated) backend.
- Set epochs, initial learning rate, and optional **LR decay** (exponential per-epoch).
- Limit training/test samples for quick experiments (`0` = full dataset).
- Set a *save base path* — trained model is written as `<path>.json`; training
  session state (epoch, step, loss history, hyperparams) is stored as `<path>_session.json`.
- Enable **periodic checkpoints** every N epochs (`<path>_epN.json` + `_session.json`).
- Enable **early stopping** to abort automatically when loss stops improving.
- Click **▶ Start (new)** — progress, per-step loss, and charts stream live via WebSocket.

**Pause / Resume / Stop & Save**

| Button | What it does |
|--------|-------------|
| **⏸ Pause** | Halts after the current step.  Model + session are saved to disk.  The button changes to **▶ Resume** so you can continue later — even after restarting the server. |
| **⏹ Stop & Save** | Permanently stops training and saves the current model + session. |
| **▶ Resume** | Continues from where you paused (in-memory or from disk if you tick *Resume from disk checkpoint*). |

- **Resume from disk checkpoint** — tick this box before clicking **▶ Resume** to
  reload the model **and** session (`_session.json`) from disk, so you can resume
  training across server restarts.  The dataset is rebuilt from the same seed/limit
  stored in the session file.

**📊 Evaluate tab**
- Load any saved `.json` checkpoint and run evaluation.
- Shows overall accuracy **and per-class breakdown**.
- Use *Refresh checkpoints* to repopulate the dropdown.
- Enable *Force reload from disk* when you want to bypass cached models.

**✏️ Draw Digit tab**
- Draw a digit on the canvas and click **🔮 Predict**.
- Adjust *Top-K* to see top-K class probabilities with ASCII progress bars.
- Keep *Reuse cached model* enabled for fast repeated predictions.

**Backends**

| Backend | Requirement | Speed |
|---------|-------------|-------|
| python  | none (pure Python) | slow |
| numba   | CUDA + numba installed | fast |

**Persistence**
All dataset configuration (seed, limits) and training state (completed epochs,
step position, loss/accuracy history, early-stop counters) are serialised into
a `_session.json` sidecar whenever the model is saved.  This makes runs fully
reproducible and resumable across process restarts.

**Live streaming**
Training runs in a background thread; updates are pushed into a `queue.Queue` and
consumed by a Gradio generator, which Gradio forwards over **WebSocket** — no
polling, no page reload needed.
                """
            )

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.queue().launch(share=False)
