export type TrainingStatus = "idle" | "running" | "paused" | "stopped" | "completed" | "error";

export interface TrainState {
    status: TrainingStatus;
    message: str;
    dataset?: DatasetName;
    started_at: string | null;
    updated_at: string;
    last_event_id?: number;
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
    backend: "python" | "numba";
    samples: number;
    accuracy: number;
    per_class: Array<{
        digit?: number;
        class_name?: string;
        correct: number;
        total: number;
        accuracy: number;
        subtypes?: Array<{
            class_name: string;
            correct: number;
            total: number;
            accuracy: number;
        }>;
    }>;
}

export interface PredictResponse {
    backend: "python" | "numba";
    predicted_digit: number;
    top_k: Array<{
        digit: number;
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

// ---------------------------------------------------------------------------
// Dataset selector
// ---------------------------------------------------------------------------

export type DatasetName = "mnist" | "chest_Xray";

export interface DatasetInfo {
    name: DatasetName;
    label: string;
    splits: string[];
    classes: string[];
}

// ---------------------------------------------------------------------------
// Chest X-Ray image browser
// ---------------------------------------------------------------------------

export interface ImageMeta {
    path: string;
    filename: string;
    split: string;
    class_name: string;
    /** Fine-grained label for PNEUMONIA images: "PNEUMONIA (Bacterial)" | "PNEUMONIA (Viral)" | "PNEUMONIA" */
    pneumonia_subtype?: string;
}

export interface ImageListRequest {
    split: string;
    class_name?: string | null;
    pneumonia_subtype?: string | null;
    limit?: number;
}

export interface ImageListResponse {
    items: ImageMeta[];
    total: number;
}

export interface ThumbnailResponse {
    path: string;
    data_url: string;
}

// ---------------------------------------------------------------------------
// Chest X-Ray prediction
// ---------------------------------------------------------------------------

export interface XRayClassScore {
    class_name: string;
    index: number;
    score: number;
}

export interface XRayPredictRequest {
    path: string;
    model_base_path?: string;
    backend_choice?: "auto" | "python" | "numba";
    target_w?: number;
    target_h?: number;
    force_reload?: boolean;
}

export interface XRayPredictResponse {
    backend: string;
    predicted_class: string;
    predicted_index: number;
    top_k: XRayClassScore[];
    probabilities: number[];
    preprocessed_image_data: string;
}

// ---------------------------------------------------------------------------
// Augmentation
// ---------------------------------------------------------------------------

export interface AugmentRequest {
    split: string;
    class_name: string;
    mutations_per_image: number;
    flip_horizontal: boolean;
    flip_vertical: boolean;
    flip_diagonal: boolean;
}

export interface AugmentResponse {
    split: string;
    class_name: string;
    source_images: number;
    created: number;
    skipped: number;
    errors: string[];
    message: string;
}

export interface ClassCountResult {
    class_name: string;
    originals: number;
    augmented: number;
    total: number;
    /** Sub-type breakdown for PNEUMONIA (Bacterial / Viral) */
    subtypes?: ClassCountResult[];
}

// ---------------------------------------------------------------------------
// Resolution statistics
// ---------------------------------------------------------------------------

export interface ResolutionClassStats {
    class_name: string;
    count: number;
    median_w: number;
    median_h: number;
    median_pixels: number;
    min_w: number;
    max_w: number;
    min_h: number;
    max_h: number;
}

export interface ResolutionStats {
    count: number;
    median_w: number;
    median_h: number;
    median_pixels: number;
    min_w: number;
    max_w: number;
    min_h: number;
    max_h: number;
    per_class: ResolutionClassStats[];
}

// ---------------------------------------------------------------------------
// Preprocessing
// ---------------------------------------------------------------------------

export interface PreprocessRequest {
    target_w?: number;
    target_h?: number;
}

export interface PreprocessResponse {
    target_w: number;
    target_h: number;
    splits: Record<string, number>;
    total_written: number;
    errors: string[];
    message: string;
}
