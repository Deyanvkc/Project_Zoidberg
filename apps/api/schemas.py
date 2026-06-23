from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


BackendChoice = Literal["auto", "python", "numba"]
TrainBackendChoice = Literal["python", "numba"]
TrainingStatus = Literal["idle", "running", "paused", "stopped", "completed", "error"]
DatasetName = Literal["mnist", "chest_Xray"]


class TrainStartRequest(BaseModel):
    backend: TrainBackendChoice = "python"
    dataset: DatasetName = "mnist"
    epochs: int = Field(default=2, ge=1, le=500)
    learning_rate: float = Field(default=0.01, gt=0)
    lr_decay: float = Field(default=1.0, gt=0)
    train_limit: int = Field(default=1000, ge=0)
    test_limit: int = Field(default=200, ge=0)
    save_base_path: str = "checkpoints/mnist_cnn"
    checkpoint_every: int = Field(default=0, ge=0)
    early_stop_patience: int = Field(default=0, ge=0)
    lr_reduce_patience: int = Field(default=0, ge=0)
    lr_reduce_factor: float = Field(default=0.5, gt=0, lt=1)
    batch_size: int = Field(default=1, ge=1)
    shuffle: bool = True
    resume_from_disk: bool = False


class TrainState(BaseModel):
    status: TrainingStatus
    message: str
    dataset: DatasetName = "mnist"
    started_at: datetime | None = None
    updated_at: datetime
    last_event_id: int = 0
    completed_epochs: int
    last_step: int
    total_epochs: int
    progress_pct: int
    current_epoch: int
    current_step: int
    current_loss: float | None = None
    epoch_losses: list[float]
    epoch_accuracies: list[float]
    logs: list[str]


class TrainControlResponse(BaseModel):
    ok: bool
    detail: str
    state: TrainState


class EvaluateRequest(BaseModel):
    model_base_path: str = "checkpoints/mnist_cnn"
    backend_choice: BackendChoice = "auto"
    dataset: DatasetName = "mnist"
    test_limit: int = Field(default=500, ge=0)
    force_reload: bool = False


class PerClassResult(BaseModel):
    digit: int | None = None
    class_name: str | None = None
    correct: int
    total: int
    accuracy: float
    # Optional breakdown for PNEUMONIA into bacterial/viral sub-types
    subtypes: list["PerClassResult"] | None = None


class EvaluateResponse(BaseModel):
    model_path: str
    backend: Literal["python", "numba"]
    samples: int
    accuracy: float
    per_class: list[PerClassResult]


class PredictRequest(BaseModel):
    model_base_path: str = "checkpoints/mnist_cnn"
    backend_choice: BackendChoice = "auto"
    image_data: str
    top_k: int = Field(default=3, ge=1, le=10)
    force_reload: bool = False


class PredictionItem(BaseModel):
    digit: int
    score: float


class PredictResponse(BaseModel):
    backend: Literal["python", "numba"]
    predicted_digit: int
    top_k: list[PredictionItem]
    probabilities: list[float]
    preprocessed_image_data: str


class CheckpointsResponse(BaseModel):
    items: list[str]


class NetworkInfoRequest(BaseModel):
    model_base_path: str = "checkpoints/mnist_cnn"
    backend_choice: BackendChoice = "auto"
    force_reload: bool = False


class NetworkLayerInfo(BaseModel):
    type: str
    nb_filters: int | None = None
    filter_size: int | None = None
    input_depth: int | None = None
    input_size: int | None = None
    output_size: int | None = None
    pool_size: int | None = None
    stride: int | None = None
    pooling_mode: str | None = None
    # filters shape: [nb_filters * input_depth] x [filter_size x filter_size]
    # each element is a 2D array normalized to [0, 1]
    filters: list[list[list[float]]] | None = None


class NetworkInfoResponse(BaseModel):
    backend: str
    layers: list[NetworkLayerInfo]


class EventEnvelope(BaseModel):
    id: int
    type: str
    timestamp: datetime
    message: str
    data: dict
    state: TrainState


# ---------------------------------------------------------------------------
# Dataset selector
# ---------------------------------------------------------------------------


class DatasetInfo(BaseModel):
    name: DatasetName
    label: str
    splits: list[str]
    classes: list[str]


# ---------------------------------------------------------------------------
# Chest X-Ray image browser
# ---------------------------------------------------------------------------

class ImageMeta(BaseModel):
    path: str        # repo-relative
    filename: str
    split: str
    class_name: str
    pneumonia_subtype: str | None = None


class ImageListRequest(BaseModel):
    split: str = "test"
    class_name: str | None = None
    pneumonia_subtype: str | None = None   # e.g. "PNEUMONIA (Bacterial)" | "PNEUMONIA (Viral)"
    limit: int = Field(default=100, ge=1, le=500)


class ImageListResponse(BaseModel):
    items: list[ImageMeta]
    total: int


class ThumbnailRequest(BaseModel):
    path: str            # repo-relative image path
    max_size: int = Field(default=256, ge=32, le=512)


class ThumbnailResponse(BaseModel):
    path: str
    data_url: str        # base64 JPEG data URL


# ---------------------------------------------------------------------------
# Chest X-Ray prediction
# ---------------------------------------------------------------------------

class XRayPredictRequest(BaseModel):
    path: str                                    # repo-relative image path
    model_base_path: str = "checkpoints/mnist_cnn"
    backend_choice: BackendChoice = "auto"
    target_w: int = Field(default=128, ge=16, le=512)
    target_h: int = Field(default=128, ge=16, le=512)
    force_reload: bool = False


class XRayClassScore(BaseModel):
    class_name: str
    index: int
    score: float


class XRayPredictResponse(BaseModel):
    backend: str
    predicted_class: str
    predicted_index: int
    top_k: list[XRayClassScore]
    probabilities: list[float]
    preprocessed_image_data: str


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------

class AugmentRequest(BaseModel):
    split: str = "train"
    class_name: str                  # "NORMAL" | "PNEUMONIA"
    mutations_per_image: int = Field(default=2, ge=1, le=20)
    flip_horizontal: bool = True
    flip_vertical: bool = False
    flip_diagonal: bool = False


class ClassCountResult(BaseModel):
    class_name: str
    originals: int
    augmented: int
    total: int
    # Optional pneumonia sub-type breakdown
    subtypes: list["ClassCountResult"] | None = None


class AugmentResponse(BaseModel):
    split: str
    class_name: str
    source_images: int
    created: int
    skipped: int
    errors: list[str]
    message: str


# ---------------------------------------------------------------------------
# Resolution statistics
# ---------------------------------------------------------------------------

class ResolutionClassStats(BaseModel):
    class_name: str
    count: int
    median_w: int
    median_h: int
    median_pixels: int
    min_w: int
    max_w: int
    min_h: int
    max_h: int


class ResolutionStats(BaseModel):
    count: int
    median_w: int
    median_h: int
    median_pixels: int
    min_w: int
    max_w: int
    min_h: int
    max_h: int
    per_class: list[ResolutionClassStats]


class PreprocessRequest(BaseModel):
    target_w: int = Field(default=64, ge=16)
    target_h: int = Field(default=64, ge=16)


class PreprocessResponse(BaseModel):
    target_w: int
    target_h: int
    splits: dict[str, int]   # split name → number of images written
    total_written: int
    errors: list[str]
    message: str
