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
