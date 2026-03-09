import { apiFetch } from "@/shared/lib/http";
import type { PredictResponse } from "@/shared/lib/types";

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
