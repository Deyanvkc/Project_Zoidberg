import { apiFetch } from "@/shared/lib/http";
import type { CheckpointsResponse } from "@/shared/lib/types";

export function fetchCheckpoints() {
  return apiFetch<CheckpointsResponse>("/api/checkpoints");
}
