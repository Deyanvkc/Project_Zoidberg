from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


BackendChoice = Literal["auto", "python", "numpy", "numba"]
TrainBackendChoice = Literal["python", "numpy", "numba", "gpu"]
TrainingStatus = Literal["idle", "running", "paused", "stopped", "completed", "error"]
DatasetChoice = Literal["mnist", "pneumonia"]
PneumoniaLabelMode = Literal["binary", "normal_virus", "normal_bacteria", "subtype", "trinary"]
CnnArchitecture = Literal["compact", "deep"]


class TrainStartRequest(BaseModel):
    backend: TrainBackendChoice = "python"
    dataset: DatasetChoice = "mnist"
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
    # Specifique pneumonia : augmente / equilibre les classes pendant le training
    pneumonia_augment: bool = False
    pneumonia_balance: Literal["oversample", "undersample", "class_weight", "none"] = "none"
    pneumonia_image_size: int = Field(default=64, ge=24)
    # Tâche de classification cible
    pneumonia_label_mode: PneumoniaLabelMode = "binary"
    cnn_decision_threshold_enabled: bool = False
    cnn_decision_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    cnn_architecture: CnnArchitecture = "compact"
    prepared_dataset_id: str | None = None


class TrainingPresetRequest(BaseModel):
    id: str | None = None
    name: str = "Preset entrainement"
    settings: dict[str, Any] = Field(default_factory=dict)


class RenameRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class DataPreparationPresetRequest(BaseModel):
    id: str | None = None
    name: str = "Preset preparation"
    resize: dict[str, Any] = Field(default_factory=dict)
    mutations: list[dict[str, Any]] = Field(default_factory=list)
    class_targets: dict[str, int | None] = Field(default_factory=dict)
    balance: Literal["oversample", "undersample", "class_weight", "none"] = "none"
    label_mode: PneumoniaLabelMode = "binary"
    seed: int = 42


class PreparedDatasetCreateRequest(BaseModel):
    name: str = "Préparation pneumonia"
    resize: dict[str, Any] = Field(default_factory=dict)
    mutations: list[dict[str, Any]] = Field(default_factory=list)
    class_targets: dict[str, int | None] = Field(default_factory=dict)
    balance: Literal["oversample", "undersample", "class_weight", "none"] = "none"
    label_mode: PneumoniaLabelMode = "binary"
    seed: int = 42


class TrainState(BaseModel):
    status: TrainingStatus
    message: str
    started_at: datetime | None = None
    updated_at: datetime
    completed_epochs: int
    last_step: int
    total_epochs: int
    progress_pct: int
    current_epoch: int
    current_step: int
    current_loss: float | None = None
    epoch_losses: list[float]
    epoch_accuracies: list[float]
    step_losses: list[list[float]] = []
    step_accuracies: list[list[float]] = []
    current_step_losses: list[float] = []
    current_step_accuracies: list[float] = []
    current_speed: float | None = None
    step_speeds: list[list[float]] = []
    current_step_speeds: list[float] = []
    logs: list[str]
    sample_images: list[dict] = []
    steps: list[dict] = []


class TrainControlResponse(BaseModel):
    ok: bool
    detail: str
    state: TrainState


class EvaluateRequest(BaseModel):
    model_base_path: str = "checkpoints/mnist_cnn"
    backend_choice: BackendChoice = "auto"
    dataset: DatasetChoice = "pneumonia"
    test_limit: int = Field(default=500, ge=0)
    pneumonia_image_size: int = Field(default=64, ge=24)
    cnn_decision_threshold_enabled: bool | None = None
    cnn_decision_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    force_reload: bool = False


class ThresholdCurveRequest(BaseModel):
    model_base_path: str = "checkpoints/mnist_cnn"
    backend_choice: BackendChoice = "auto"
    dataset: DatasetChoice = "pneumonia"
    test_limit: int = Field(default=40, ge=0)
    pneumonia_image_size: int = Field(default=64, ge=24)
    steps: int = Field(default=101, ge=2, le=501)
    force_reload: bool = False


class PerClassResult(BaseModel):
    digit: int
    class_id: int
    class_name: str
    correct: int
    total: int
    accuracy: float


class ClassMetrics(BaseModel):
    """precision / recall / F1 / support pour une classe."""
    precision: float
    recall: float
    f1: float
    support: int = 0


class AvgMetrics(BaseModel):
    precision: float
    recall: float
    f1: float


class EvaluateResponse(BaseModel):
    model_path: str
    backend: Literal["python", "numpy", "numba"]
    dataset: DatasetChoice
    samples: int
    accuracy: float
    per_class: list[PerClassResult]
    # Metriques etendues — peuvent etre absentes pour les anciens checkpoints
    confusion_matrix: list[list[int]] | None = None
    macro_avg: AvgMetrics | None = None
    weighted_avg: AvgMetrics | None = None
    roc_auc: float | None = None
    average_precision: float | None = None
    per_class_metrics: dict[int, ClassMetrics] | None = None
    decision_threshold_enabled: bool = False
    decision_threshold: float | None = None


class ThresholdCurvePoint(BaseModel):
    threshold: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int
    predicted_positive: int


class ThresholdCurveResponse(BaseModel):
    model_path: str
    backend: Literal["python", "numpy", "numba"]
    dataset: DatasetChoice
    label_mode: PneumoniaLabelMode
    positive_class_name: str
    samples: int
    current_threshold: float
    points: list[ThresholdCurvePoint]


class PredictRequest(BaseModel):
    model_base_path: str = "checkpoints/mnist_cnn"
    backend_choice: BackendChoice = "auto"
    dataset: DatasetChoice = "pneumonia"
    image_data: str
    top_k: int = Field(default=3, ge=1, le=10)
    pneumonia_image_size: int = Field(default=64, ge=24)
    cnn_decision_threshold_enabled: bool | None = None
    cnn_decision_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    force_reload: bool = False


class PredictionItem(BaseModel):
    digit: int
    class_id: int
    class_name: str
    score: float


class PredictResponse(BaseModel):
    backend: Literal["python", "numpy", "numba"]
    dataset: DatasetChoice
    predicted_digit: int
    predicted_class_id: int
    predicted_class_name: str
    top_k: list[PredictionItem]
    probabilities: list[float]
    preprocessed_image_data: str
    decision_threshold_enabled: bool = False
    decision_threshold: float | None = None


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


