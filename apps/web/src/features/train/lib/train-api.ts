import { apiFetch } from "@/shared/lib/http";
import type { TrainControlResponse, TrainState, DatasetName } from "@/shared/lib/types";

export interface StartTrainingPayload {
    backend: "python" | "numba";
    dataset?: DatasetName;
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
