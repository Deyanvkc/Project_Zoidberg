import { apiFetch } from "@/shared/lib/http";
import type { EvaluateResponse, DatasetName } from "@/shared/lib/types";

export interface EvaluatePayload {
    model_base_path: string;
    backend_choice: "auto" | "python" | "numba";
    dataset?: DatasetName;
    test_limit: number;
    force_reload: boolean;
}

export function evaluateModel(payload: EvaluatePayload) {
    return apiFetch<EvaluateResponse>("/api/evaluate", {
        method: "POST",
        body: JSON.stringify(payload),
    });
}
