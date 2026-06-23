from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .schemas import (
    AugmentRequest,
    AugmentResponse,
    CheckpointsResponse,
    ClassCountResult,
    DatasetInfo,
    EvaluateRequest,
    EvaluateResponse,
    ImageListRequest,
    ImageListResponse,
    ImageMeta,
    NetworkInfoRequest,
    NetworkInfoResponse,
    PredictRequest,
    PredictResponse,
    ThumbnailRequest,
    ThumbnailResponse,
    TrainControlResponse,
    TrainStartRequest,
    TrainState,
    XRayPredictRequest,
    XRayPredictResponse,
    ResolutionStats,
    PreprocessRequest,
    PreprocessResponse,
)
from .services.mnist_service import evaluate_saved_model, get_network_info, list_checkpoints, predict_drawn_digit
from .services.training_manager import TrainingManager
from .services.chest_xray_service import (
    augment_dataset_split,
    count_split_images,
    get_image_thumbnail,
    list_split_images,
    predict_image,
    preprocess_dataset,
    resolution_stats,
    SPLITS as XRAY_SPLITS,
    CLASSES as XRAY_CLASSES,
)


REPO_ROOT = Path(__file__).resolve().parents[2]

app = FastAPI(
    title="CNN Dashboard API",
    version="2.0.0",
    description="Backend API for the React/shadcn CNN dashboard (MNIST + Chest X-Ray).",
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
            test_limit=payload.test_limit,
            force_reload=payload.force_reload,
            dataset=payload.dataset,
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
            image_data=payload.image_data,
            top_k=payload.top_k,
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


# ---------------------------------------------------------------------------
# Dataset registry
# ---------------------------------------------------------------------------

DATASET_REGISTRY: list[DatasetInfo] = [
    DatasetInfo(
        name="mnist",
        label="MNIST (Handwritten Digits)",
        splits=["train", "test"],
        classes=[str(d) for d in range(10)],
    ),
    DatasetInfo(
        name="chest_Xray",
        label="Chest X-Ray (Pneumonia)",
        splits=XRAY_SPLITS,
        classes=XRAY_CLASSES,
    ),
]


@app.get("/api/datasets", response_model=list[DatasetInfo])
def list_datasets() -> list[DatasetInfo]:
    """Return metadata for all available datasets."""
    return DATASET_REGISTRY


# ---------------------------------------------------------------------------
# Chest X-Ray image browser
# ---------------------------------------------------------------------------

@app.post("/api/chest-xray/images", response_model=ImageListResponse)
def list_chest_xray_images(payload: ImageListRequest) -> dict:
    try:
        items = list_split_images(
            split=payload.split,
            class_name=payload.class_name,
            limit=payload.limit,
            pneumonia_subtype=payload.pneumonia_subtype,
        )
        return {"items": items, "total": len(items)}
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/chest-xray/thumbnail", response_model=ThumbnailResponse)
def get_chest_xray_thumbnail(payload: ThumbnailRequest) -> dict:
    try:
        data_url = get_image_thumbnail(payload.path, max_size=payload.max_size)
        return {"path": payload.path, "data_url": data_url}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Chest X-Ray prediction
# ---------------------------------------------------------------------------

@app.post("/api/chest-xray/predict", response_model=XRayPredictResponse)
def predict_chest_xray(payload: XRayPredictRequest) -> dict:
    try:
        result = predict_image(
            relative_path=payload.path,
            model_path=payload.model_base_path,
            backend_choice=payload.backend_choice,
            target_w=payload.target_w,
            target_h=payload.target_h,
            force_reload=payload.force_reload,
        )
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Chest X-Ray augmentation
# ---------------------------------------------------------------------------

@app.get("/api/chest-xray/counts", response_model=list[ClassCountResult])
def chest_xray_counts(split: str = Query(default="train")) -> list[dict]:
    try:
        return count_split_images(split)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/chest-xray/resolution", response_model=ResolutionStats)
def chest_xray_resolution() -> dict:
    """Return resolution statistics (median/min/max W×H) across all splits.

    All three splits (train / val / test) are combined and only original
    images (no ``_aug_`` copies) are included.
    """
    try:
        return resolution_stats()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/chest-xray/preprocess", response_model=PreprocessResponse)
def preprocess_chest_xray(payload: PreprocessRequest) -> dict:
    """Letterbox-resize and grayscale every raw image into pre_processed/.

    Subsequent training runs will use the pre_processed directory
    automatically.  Re-running with a different resolution fully replaces
    the previous output.
    """
    try:
        return preprocess_dataset(payload.target_w, payload.target_h)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

@app.post("/api/chest-xray/augment", response_model=AugmentResponse)
def augment_chest_xray(payload: AugmentRequest) -> dict:
    try:
        result = augment_dataset_split(
            split=payload.split,
            class_name=payload.class_name,
            mutations_per_image=payload.mutations_per_image,
            flip_horizontal=payload.flip_horizontal,
            flip_vertical=payload.flip_vertical,
            flip_diagonal=payload.flip_diagonal,
        )
        return result
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
