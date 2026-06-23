from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .schemas import (
    CheckpointsResponse,
    EvaluateRequest,
    EvaluateResponse,
    NetworkInfoRequest,
    NetworkInfoResponse,
    PredictRequest,
    PredictResponse,
    TrainControlResponse,
    TrainStartRequest,
    TrainState,
)
from .services.mnist_service import evaluate_saved_model, get_network_info, list_checkpoints, predict_drawn_digit
from .services.training_manager import TrainingManager


REPO_ROOT = Path(__file__).resolve().parents[2]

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
