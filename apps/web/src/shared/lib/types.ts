export type TrainingStatus = "idle" | "running" | "paused" | "stopped" | "completed" | "error";

export interface TrainState {
    status: TrainingStatus;
    message: string;
    started_at: string | null;
    updated_at: string;
    completed_epochs: number;
    last_step: number;
    total_epochs: number;
    progress_pct: number;
    current_epoch: number;
    current_step: number;
    current_loss: number | null;
    epoch_losses: number[];
    epoch_accuracies: number[];
    step_losses: number[][];
    step_accuracies: number[][];
    current_step_losses: number[];
    current_step_accuracies: number[];
    current_speed: number | null;
    step_speeds: number[][];
    current_step_speeds: number[];
    logs: string[];
    sample_images?: { image: string; label: string }[];
    steps?: ProgressStep[];
}

export interface DatasetInspection {
    root: string;
    total_images: number;
    sampled_images: number;
    by_split: Record<string, number>;
    by_class: Record<string, number>;
    by_split_class: Record<string, Record<string, number>>;
    by_subtype: Record<string, number>;
    by_split_subtype: Record<string, Record<string, number>>;
    width: Record<string, number | null>;
    height: Record<string, number | null>;
    file_size_bytes: Record<string, number | null>;
    modes: Record<string, number>;
    common_resolutions: Array<{ resolution: string; count: number }>;
    unreadable: Array<{ path: string; error: string }>;
    generated_at: string;
}

export interface MutationOption {
    id: string;
    label: string;
    enabled: boolean;
    params: Record<string, number>;
}

export interface PreparedDataset {
    id: string;
    name: string;
    created_at: string;
    source_root: string;
    artifact_path?: string;
    dataset_path?: string;
    status?: string;
    process_stats?: {
        processed_images?: number;
        augmented_images?: number;
        total_output_images?: number;
        counts?: Record<string, Record<string, number>>;
        subtype_counts?: Record<string, Record<string, number>>;
    };
    stats: Record<string, unknown>;
    resize: Record<string, unknown>;
    mutations: MutationOption[];
    class_targets?: Record<string, number>;
    balance: "none" | "oversample" | "undersample" | "class_weight";
    label_mode: PneumoniaLabelMode;
    seed: number;
}

export interface DataPreparationPreset {
    id: string;
    name: string;
    created_at: string;
    updated_at: string;
    resize: Record<string, unknown>;
    mutations: MutationOption[];
    class_targets?: Record<string, number>;
    balance: "none" | "oversample" | "undersample" | "class_weight";
    label_mode: PneumoniaLabelMode;
    seed: number;
}

export type PneumoniaLabelMode = "binary" | "normal_virus" | "normal_bacteria" | "subtype" | "trinary";

export interface PreparationProgress {
    status: "idle" | "running" | "completed" | "error";
    processed: number;
    target: number;
    percent: number;
    message: string;
    current_path?: string | null;
    updated_at?: string | null;
}

export interface ModelBlueprint {
    algorithm: string;
    input_size: number;
    n_classes: number;
    layers: Array<Record<string, string | number>>;
    node_count: number;
}

export interface TrainControlResponse {
    ok: boolean;
    detail: string;
    state: TrainState;
}

export interface TrainEvent {
    id: number;
    type: string;
    timestamp: string;
    message: string;
    data: Record<string, unknown>;
    state: TrainState;
}

export interface CheckpointsResponse {
    items: string[];
}

export interface EvaluateResponse {
    model_path: string;
    backend: "python" | "numpy" | "numba";
    dataset: "mnist" | "pneumonia";
    samples: number;
    accuracy: number;
    decision_threshold_enabled?: boolean;
    decision_threshold?: number | null;
    per_class: Array<{
        digit: number;
        class_id: number;
        class_name: string;
        correct: number;
        total: number;
        accuracy: number;
    }>;
}

export interface PredictResponse {
    backend: "python" | "numpy" | "numba";
    dataset: "mnist" | "pneumonia";
    predicted_digit: number;
    predicted_class_id: number;
    predicted_class_name: string;
    top_k: Array<{
        digit: number;
        class_id: number;
        class_name: string;
        score: number;
    }>;
    probabilities: number[];
    preprocessed_image_data: string;
    decision_threshold_enabled?: boolean;
    decision_threshold?: number | null;
}

export interface NetworkLayerInfo {
    type: string;
    nb_filters?: number;
    filter_size?: number;
    input_depth?: number;
    input_size?: number;
    output_size?: number;
    pool_size?: number;
    stride?: number;
    pooling_mode?: string;
    /** Normalized [0,1] filter kernels. Length = nb_filters * input_depth. Each is filter_size × filter_size. */
    filters?: number[][][];
}

export interface NetworkInfo {
    backend: string;
    layers: NetworkLayerInfo[];
}

export interface ProgressStep {
    id: string;
    label: string;
    status: "pending" | "running" | "completed" | "error" | "stopped";
    detail?: string | null;
    progress_pct?: number | null;
}
