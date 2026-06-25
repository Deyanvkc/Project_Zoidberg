import { apiFetch } from "@/shared/lib/http";
import type { TrainControlResponse, TrainState } from "@/shared/lib/types";

export type DatasetChoice = "mnist" | "pneumonia";
export type BalanceStrategy = "none" | "oversample" | "undersample" | "class_weight";

export interface StartTrainingPayload {
    backend: "python" | "numpy" | "numba" | "gpu";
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
    /** 2 = NORMAL vs PNEUMONIA ; 3 = NORMAL vs VIRALE vs BACTÉRIENNE (backend gpu) */
    pneumonia_n_classes: 2 | 3;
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
