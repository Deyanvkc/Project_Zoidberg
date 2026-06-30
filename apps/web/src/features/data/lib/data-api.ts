import { apiFetch } from "@/shared/lib/http";
import type { DataPreparationPreset, DatasetInspection, ModelBlueprint, MutationOption, PneumoniaLabelMode, PreparationProgress, PreparedDataset } from "@/shared/lib/types";

export interface PreparedDatasetPayload {
    name: string;
    resize: Record<string, unknown>;
    mutations: MutationOption[];
    class_targets: Record<string, number | null>;
    balance: PreparedDataset["balance"];
    label_mode: PneumoniaLabelMode;
    seed: number;
}

export function inspectPneumoniaDataset() {
    return apiFetch<DatasetInspection>("/api/data/pneumonia/inspect");
}

export function getMutationOptions() {
    return apiFetch<{ items: MutationOption[] }>("/api/data/mutations");
}

export function getPreparedDatasets() {
    return apiFetch<{ items: PreparedDataset[] }>("/api/data/prepared");
}

export function getPreparationProgress() {
    return apiFetch<PreparationProgress>("/api/data/prepared/progress");
}

export function getPreparationPresets() {
    return apiFetch<{ items: DataPreparationPreset[] }>("/api/data/preparation-presets");
}

export function savePreparationPreset(payload: PreparedDatasetPayload, id?: string | null) {
    return apiFetch<{ item: DataPreparationPreset }>("/api/data/preparation-presets", {
        method: "POST",
        body: JSON.stringify({ id, ...payload }),
    });
}

export function renamePreparationPreset(id: string, name: string) {
    return apiFetch<{ item: DataPreparationPreset }>(`/api/data/preparation-presets/${id}`, {
        method: "PATCH",
        body: JSON.stringify({ name }),
    });
}

export function deletePreparationPreset(id: string) {
    return apiFetch<{ ok: boolean }>(`/api/data/preparation-presets/${id}`, { method: "DELETE" });
}

export function createPreparedDataset(payload: PreparedDatasetPayload) {
    return apiFetch<{ item: PreparedDataset }>("/api/data/prepared", {
        method: "POST",
        body: JSON.stringify(payload),
    });
}

export function renamePreparedDataset(id: string, name: string) {
    return apiFetch<{ item: PreparedDataset }>(`/api/data/prepared/${id}`, {
        method: "PATCH",
        body: JSON.stringify({ name }),
    });
}

export function deletePreparedDataset(id: string) {
    return apiFetch<{ ok: boolean }>(`/api/data/prepared/${id}`, { method: "DELETE" });
}

export function getModelBlueprint(algorithm: string, imageSize: number, labelMode: string) {
    return apiFetch<ModelBlueprint>(
        `/api/models/blueprint?algorithm=${encodeURIComponent(algorithm)}&image_size=${imageSize}&label_mode=${labelMode}`,
    );
}
