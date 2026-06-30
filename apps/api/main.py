from __future__ import annotations

import json

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .schemas import (
    CheckpointsResponse,
    DataPreparationPresetRequest,
    EvaluateRequest,
    EvaluateResponse,
    NetworkInfoRequest,
    NetworkInfoResponse,
    PredictRequest,
    PredictResponse,
    PreparedDatasetCreateRequest,
    RenameRequest,
    ThresholdCurveRequest,
    ThresholdCurveResponse,
    TrainControlResponse,
    TrainStartRequest,
    TrainState,
    TrainingPresetRequest,
)
from .services.dataset_prep_service import (
    available_mutations,
    create_prepared_dataset,
    delete_preparation_preset,
    delete_prepared_dataset,
    get_preparation_progress,
    inspect_pneumonia_dataset,
    list_preparation_presets,
    list_prepared_datasets,
    model_blueprint,
    rename_preparation_preset,
    rename_prepared_dataset,
    save_preparation_preset,
)
from .services.mnist_service import (
    evaluate_saved_model,
    get_network_info,
    list_checkpoints,
    predict_drawn_digit,
    threshold_curve_for_model,
)
from .services.training_manager import TrainingManager
from .services.training_registry_service import (
    delete_training_preset,
    delete_training_result,
    list_training_presets,
    list_training_results,
    save_training_preset,
)

app = FastAPI(
    title="MNIST Dashboard API",
    version="1.0.0",
    description="Backend API for the React/shadcn MNIST dashboard.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

manager = TrainingManager()


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "mnist-dashboard-api",
    }


@app.get("/api/train/state", response_model=TrainState)
def get_train_state() -> dict:
    return manager.get_state()


@app.post("/api/train/start", response_model=TrainControlResponse)
def start_training(payload: TrainStartRequest) -> dict:
    try:
        state = manager.start(payload.model_dump())
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True, "detail": "Training started.", "state": state}


@app.post("/api/train/pause", response_model=TrainControlResponse)
def pause_training() -> dict:
    try:
        state = manager.pause()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True, "detail": "Pause requested.", "state": state}


@app.post("/api/train/stop", response_model=TrainControlResponse)
def stop_training() -> dict:
    try:
        state = manager.stop()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True, "detail": "Stop requested.", "state": state}


@app.get("/api/train/events")
def stream_training_events(last_event_id: int = Query(default=0, ge=0)):
    def event_stream():
        cursor = int(last_event_id)
        yield "retry: 2000\n\n"
        while True:
            events = manager.wait_for_events(cursor, timeout=15.0)
            if not events:
                yield "event: ping\ndata: {}\n\n"
                continue

            for event in events:
                cursor = int(event["id"])
                payload = json.dumps(event, separators=(",", ":"))
                yield f"id: {cursor}\n"
                yield f"event: {event['type']}\n"
                yield f"data: {payload}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")

@app.get("/api/data/pneumonia/inspect")
def inspect_data() -> dict:
    try:
        return inspect_pneumonia_dataset()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/data/mutations")
def get_mutations() -> dict:
    return {"items": available_mutations()}


@app.get("/api/data/prepared")
def get_prepared_datasets() -> dict:
    return {"items": list_prepared_datasets()}


@app.get("/api/data/prepared/progress")
def get_prepared_progress() -> dict:
    return get_preparation_progress()


@app.get("/api/data/preparation-presets")
def get_preparation_presets() -> dict:
    return {"items": list_preparation_presets()}


@app.post("/api/data/preparation-presets")
def post_preparation_preset(payload: DataPreparationPresetRequest) -> dict:
    return {"item": save_preparation_preset(payload.model_dump())}


@app.patch("/api/data/preparation-presets/{preset_id}")
def patch_preparation_preset(preset_id: str, payload: RenameRequest) -> dict:
    try:
        item = rename_preparation_preset(preset_id, payload.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if item is None:
        raise HTTPException(status_code=404, detail="Preset introuvable.")
    return {"item": item}


@app.delete("/api/data/preparation-presets/{preset_id}")
def delete_data_preset(preset_id: str) -> dict:
    if not delete_preparation_preset(preset_id):
        raise HTTPException(status_code=404, detail="Preset introuvable.")
    return {"ok": True}


@app.post("/api/data/prepared")
def post_prepared_dataset(payload: PreparedDatasetCreateRequest) -> dict:
    try:
        return {"item": create_prepared_dataset(payload.model_dump())}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/api/data/prepared/{dataset_id}")
def delete_prepared(dataset_id: str) -> dict:
    if not delete_prepared_dataset(dataset_id):
        raise HTTPException(status_code=404, detail="Préparation introuvable.")
    return {"ok": True}


@app.patch("/api/data/prepared/{dataset_id}")
def patch_prepared(dataset_id: str, payload: RenameRequest) -> dict:
    try:
        item = rename_prepared_dataset(dataset_id, payload.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if item is None:
        raise HTTPException(status_code=404, detail="Préparation introuvable.")
    return {"item": item}


@app.get("/api/models/blueprint")
def get_model_blueprint(
    algorithm: str = Query(default="custom_cnn"),
    image_size: int = Query(default=64, ge=24),
    label_mode: str = Query(default="binary"),
) -> dict:
    n_classes = 3 if label_mode == "trinary" else 2
    return model_blueprint(algorithm=algorithm, image_size=image_size, n_classes=n_classes)


@app.get("/api/training/presets")
def get_training_presets() -> dict:
    return {"items": list_training_presets()}


@app.post("/api/training/presets")
def post_training_preset(payload: TrainingPresetRequest) -> dict:
    return {"item": save_training_preset(payload.model_dump())}


@app.delete("/api/training/presets/{preset_id}")
def delete_preset(preset_id: str) -> dict:
    if not delete_training_preset(preset_id):
        raise HTTPException(status_code=404, detail="Preset introuvable.")
    return {"ok": True}


@app.get("/api/training/results")
def get_training_results() -> dict:
    return {"items": list_training_results()}


@app.delete("/api/training/results/{result_id}")
def delete_result(result_id: str, delete_model: bool = Query(default=False)) -> dict:
    if not delete_training_result(result_id, delete_model=delete_model):
        raise HTTPException(status_code=404, detail="Resultat introuvable.")
    return {"ok": True}


@app.get("/api/checkpoints", response_model=CheckpointsResponse)
def get_checkpoints() -> dict:
    return {"items": list_checkpoints()}


@app.post("/api/evaluate", response_model=EvaluateResponse)
def evaluate(payload: EvaluateRequest) -> dict:
    try:
        return evaluate_saved_model(
            model_base_path=payload.model_base_path,
            backend_choice=payload.backend_choice,
            dataset=payload.dataset,
            test_limit=payload.test_limit,
            pneumonia_image_size=payload.pneumonia_image_size,
            decision_threshold_enabled=payload.cnn_decision_threshold_enabled,
            decision_threshold=payload.cnn_decision_threshold,
            force_reload=payload.force_reload,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/evaluate/threshold-curve", response_model=ThresholdCurveResponse)
def threshold_curve(payload: ThresholdCurveRequest) -> dict:
    state = manager.get_state()
    if state.get("status") == "running":
        raise HTTPException(
            status_code=409,
            detail="Exploration du seuil indisponible pendant un entrainement actif.",
        )
    try:
        return threshold_curve_for_model(
            model_base_path=payload.model_base_path,
            backend_choice=payload.backend_choice,
            dataset=payload.dataset,
            test_limit=payload.test_limit,
            pneumonia_image_size=payload.pneumonia_image_size,
            steps=payload.steps,
            force_reload=payload.force_reload,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> dict:
    try:
        return predict_drawn_digit(
            model_base_path=payload.model_base_path,
            backend_choice=payload.backend_choice,
            dataset=payload.dataset,
            image_data=payload.image_data,
            top_k=payload.top_k,
            pneumonia_image_size=payload.pneumonia_image_size,
            decision_threshold_enabled=payload.cnn_decision_threshold_enabled,
            decision_threshold=payload.cnn_decision_threshold,
            force_reload=payload.force_reload,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/network", response_model=NetworkInfoResponse)
def get_network(payload: NetworkInfoRequest) -> dict:
    """Return architecture info and conv filter heatmaps for the CNN visualizer."""
    try:
        return get_network_info(
            model_base_path=payload.model_base_path,
            backend_choice=payload.backend_choice,
            force_reload=payload.force_reload,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
