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
    digit: number;
    correct: number;
    total: number;
    accuracy: number;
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
