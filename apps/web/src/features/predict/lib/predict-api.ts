import { apiFetch } from "@/shared/lib/http";
import type { NetworkInfo, PredictResponse } from "@/shared/lib/types";

export interface PredictPayload {
    model_base_path: string;
    backend_choice: "auto" | "python" | "numba";
    image_data: string;
    top_k: number;
    force_reload: boolean;
}

export function predictDigit(payload: PredictPayload) {
    return apiFetch<PredictResponse>("/api/predict", {
        method: "POST",
        body: JSON.stringify(payload),
    });
}

export interface NetworkInfoPayload {
    model_base_path: string;
    backend_choice: "auto" | "python" | "numba";
    force_reload: boolean;
}

export function fetchNetworkInfo(payload: NetworkInfoPayload) {
    return apiFetch<NetworkInfo>("/api/network", {
        method: "POST",
        body: JSON.stringify(payload),
    });
}
