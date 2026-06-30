import { apiFetch } from "@/shared/lib/http";
import type { PneumoniaLabelMode, TrainControlResponse, TrainState } from "@/shared/lib/types";

export type DatasetChoice = "mnist" | "pneumonia";
export type BalanceStrategy = "none" | "oversample" | "undersample" | "class_weight";
export type CnnArchitecture = "compact" | "deep";

export interface StartTrainingPayload {
    backend: "python" | "numpy" | "numba" | "gpu";
    algorithm?: string;
    cnn_architecture: CnnArchitecture;
    mlp_hidden_size?: number;
    /** Choix du dataset cible — pneumonia utilise data/chest_xray/, mnist utilise data/mnist/. */
    dataset: DatasetChoice;
    epochs: number;
    learning_rate: number;
    lr_decay: number;
    train_limit: number;
    test_limit: number;
    save_base_path: string;
    checkpoint_every: number;
    early_stop_patience: number;
    lr_reduce_patience: number;
    lr_reduce_factor: number;
    batch_size: number;
    shuffle: boolean;
    resume_from_disk: boolean;

    // Parametres specifiques au dataset pneumonia (ignores quand dataset=mnist)
    pneumonia_augment: boolean;
    pneumonia_balance: BalanceStrategy;
    pneumonia_image_size: number;
    /** binary = NORMAL vs PNEUMONIA ; subtype = VIRUS vs BACTERIA ; trinary = NORMAL vs VIRALE vs BACTÉRIENNE */
    pneumonia_label_mode: PneumoniaLabelMode;
    cnn_decision_threshold_enabled: boolean;
    cnn_decision_threshold: number;
    prepared_dataset_id: string | null;
}

export interface TrainingPreset {
    id: string;
    name: string;
    created_at: string;
    updated_at: string;
    settings: Partial<StartTrainingPayload>;
}

export interface TrainingResult {
    id: string;
    created_at: string;
    name: string;
    algorithm: string;
    backend?: string;
    dataset?: string;
    prepared_dataset_id?: string | null;
    image_size?: number;
    label_mode?: PneumoniaLabelMode;
    decision_threshold_enabled?: boolean;
    decision_threshold?: number | null;
    epochs?: number;
    batch_size?: number;
    learning_rate?: number;
    save_path?: string;
    status?: string;
    best_accuracy?: number | null;
    final_accuracy?: number | null;
    final_loss?: number | null;
    duration_sec?: number | null;
    stats_path?: string | null;
    curve_path?: string | null;
    artifacts?: {
        stats?: string;
        curves?: string;
    };
    settings?: Record<string, unknown>;
}

export interface ThresholdCurveRequest {
    model_base_path: string;
    backend_choice?: "auto" | "python" | "numpy" | "numba";
    dataset?: DatasetChoice;
    test_limit?: number;
    pneumonia_image_size?: number;
    steps?: number;
    force_reload?: boolean;
}

export interface ThresholdCurvePoint {
    threshold: number;
    accuracy: number;
    precision: number;
    recall: number;
    f1: number;
    true_positive: number;
    false_positive: number;
    true_negative: number;
    false_negative: number;
    predicted_positive: number;
}

export interface ThresholdCurveResponse {
    model_path: string;
    backend: "python" | "numpy" | "numba";
    dataset: DatasetChoice;
    label_mode: PneumoniaLabelMode;
    positive_class_name: string;
    samples: number;
    current_threshold: number;
    points: ThresholdCurvePoint[];
}

export function getTrainingState() {
    return apiFetch<TrainState>("/api/train/state");
}

export function startTraining(payload: StartTrainingPayload) {
    return apiFetch<TrainControlResponse>("/api/train/start", {
        method: "POST",
        body: JSON.stringify(payload),
    });
}

export function pauseTraining() {
    return apiFetch<TrainControlResponse>("/api/train/pause", { method: "POST" });
}

export function stopTraining() {
    return apiFetch<TrainControlResponse>("/api/train/stop", { method: "POST" });
}

export function getTrainingPresets() {
    return apiFetch<{ items: TrainingPreset[] }>("/api/training/presets");
}

export function saveTrainingPreset(name: string, settings: Partial<StartTrainingPayload>, id?: string | null) {
    return apiFetch<{ item: TrainingPreset }>("/api/training/presets", {
        method: "POST",
        body: JSON.stringify({ id, name, settings }),
    });
}

export function deleteTrainingPreset(id: string) {
    return apiFetch<{ ok: boolean }>(`/api/training/presets/${id}`, { method: "DELETE" });
}

export function getTrainingResults() {
    return apiFetch<{ items: TrainingResult[] }>("/api/training/results");
}

export function deleteTrainingResult(id: string, deleteModel = false) {
    return apiFetch<{ ok: boolean }>(`/api/training/results/${id}?delete_model=${deleteModel ?"true" : "false"}`, { method: "DELETE" });
}

export function getThresholdCurve(payload: ThresholdCurveRequest, init?: RequestInit) {
    return apiFetch<ThresholdCurveResponse>("/api/evaluate/threshold-curve", {
        ...init,
        method: "POST",
        body: JSON.stringify(payload),
    });
}
