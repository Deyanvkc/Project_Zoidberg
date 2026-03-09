import { useCallback, useEffect, useMemo, useState } from "react";
import { Activity, Pause, Play, Save, SquareTerminal } from "lucide-react";
import type { ReactNode } from "react";

import { Button } from "@/shared/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/shared/ui/card";
import { Input } from "@/shared/ui/input";
import { Label } from "@/shared/ui/label";
import { Progress } from "@/shared/ui/progress";
import { Select } from "@/shared/ui/select";
import { Textarea } from "@/shared/ui/textarea";
import { Badge } from "@/shared/ui/badge";
import type { TrainEvent, TrainState } from "@/shared/lib/types";

import {
    getTrainingState,
    pauseTraining,
    startTraining,
    stopTraining,
    type StartTrainingPayload,
} from "@/features/train/lib/train-api";
import { useTrainingEvents } from "@/features/train/hooks/use-training-events";
import { TrainingCurvesChart } from "@/features/train/components/training-curves-chart";

const emptyState: TrainState = {
    status: "idle",
    message: "Ready",
    started_at: null,
    updated_at: new Date().toISOString(),
    completed_epochs: 0,
    last_step: 0,
    total_epochs: 0,
    progress_pct: 0,
    current_epoch: 0,
    current_step: 0,
    current_loss: null,
    epoch_losses: [],
    epoch_accuracies: [],
    logs: [],
};

interface TrainSectionProps {
    modelPath: string;
    onModelPathChange: (path: string) => void;
}

const FORM_STORAGE_KEY = "mnist-dashboard:train-form";

const defaultForm: Omit<StartTrainingPayload, "save_base_path"> = {
    backend: "python",
    epochs: 2,
    learning_rate: 0.01,
    lr_decay: 1,
    train_limit: 1000,
    test_limit: 200,
    seed: 42,
    checkpoint_every: 0,
    early_stop_patience: 0,
    resume_from_disk: false,
};

function loadForm(): Omit<StartTrainingPayload, "save_base_path"> {
    try {
        const raw = localStorage.getItem(FORM_STORAGE_KEY);
        if (raw) return { ...defaultForm, ...JSON.parse(raw) };
    } catch { /* ignore parse errors */ }
    return defaultForm;
}

export function TrainSection({ modelPath, onModelPathChange }: TrainSectionProps) {
    const [state, setState] = useState<TrainState>(emptyState);
    const [error, setError] = useState<string | null>(null);
    const [form, setFormRaw] = useState(loadForm);

    const setForm: typeof setFormRaw = useCallback((updater) => {
        setFormRaw((prev) => {
            const next = typeof updater === "function" ? updater(prev) : updater;
            try {
                localStorage.setItem(FORM_STORAGE_KEY, JSON.stringify(next));
            } catch { /* ignore quota errors */ }
            return next;
        });
    }, []);

    const running = state.status === "running";

    const loadState = useCallback(async () => {
        try {
            const snapshot = await getTrainingState();
            setState(snapshot);
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Failed to fetch training state.");
        }
    }, []);

    useEffect(() => {
        void loadState();
    }, [loadState]);

    useTrainingEvents(
        useCallback((event: TrainEvent) => {
            setState(event.state);
        }, []),
    );

    const statusBadgeVariant = useMemo(() => {
        switch (state.status) {
            case "running":
                return "default" as const;
            case "paused":
                return "warning" as const;
            case "error":
                return "error" as const;
            case "completed":
                return "success" as const;
            default:
                return "secondary" as const;
        }
    }, [state.status]);

    const handleStart = async () => {
        setError(null);
        try {
            const response = await startTraining({
                ...form,
                save_base_path: modelPath,
            });
            setState(response.state);
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Failed to start training.");
        }
    };

    const handlePause = async () => {
        setError(null);
        try {
            const response = await pauseTraining();
            setState(response.state);
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Failed to pause training.");
        }
    };

    const handleStop = async () => {
        setError(null);
        try {
            const response = await stopTraining();
            setState(response.state);
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Failed to stop training.");
        }
    };

    return (
        <Card>
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <Activity className="h-4 w-4" />
                    Training
                </CardTitle>
                <CardDescription>
                    Configure dataset and hyperparameters, then stream live progress with pause/resume controls.
                </CardDescription>
            </CardHeader>
            <CardContent className="space-y-6">
                <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                    <Field label="Backend">
                        <Select
                            value={form.backend}
                            options={[
                                { value: "python", label: "Python (CPU)" },
                                { value: "numba", label: "Numba (CUDA)" },
                            ]}
                            onChange={(event) => setForm((prev) => ({ ...prev, backend: event.target.value as "python" | "numba" }))}
                        />
                    </Field>
                    <Field label="Epochs">
                        <Input
                            type="number"
                            min={1}
                            value={form.epochs}
                            onChange={(event) => setForm((prev) => ({ ...prev, epochs: Number(event.target.value) || 1 }))}
                        />
                    </Field>
                    <Field label="Learning rate">
                        <Input
                            type="number"
                            step="0.0001"
                            value={form.learning_rate}
                            onChange={(event) => setForm((prev) => ({ ...prev, learning_rate: Number(event.target.value) || 0.01 }))}
                        />
                    </Field>
                    <Field label="LR decay">
                        <Input
                            type="number"
                            step="0.01"
                            value={form.lr_decay}
                            onChange={(event) => setForm((prev) => ({ ...prev, lr_decay: Number(event.target.value) || 1 }))}
                        />
                    </Field>
                    <Field label="Train samples (0=all)">
                        <Input
                            type="number"
                            min={0}
                            value={form.train_limit}
                            onChange={(event) => setForm((prev) => ({ ...prev, train_limit: Number(event.target.value) || 0 }))}
                        />
                    </Field>
                    <Field label="Test samples (0=all)">
                        <Input
                            type="number"
                            min={0}
                            value={form.test_limit}
                            onChange={(event) => setForm((prev) => ({ ...prev, test_limit: Number(event.target.value) || 0 }))}
                        />
                    </Field>
                    <Field label="Seed">
                        <Input
                            type="number"
                            value={form.seed}
                            onChange={(event) => setForm((prev) => ({ ...prev, seed: Number(event.target.value) || 42 }))}
                        />
                    </Field>
                    <Field label="Checkpoint every N epochs">
                        <Input
                            type="number"
                            min={0}
                            value={form.checkpoint_every}
                            onChange={(event) => setForm((prev) => ({ ...prev, checkpoint_every: Number(event.target.value) || 0 }))}
                        />
                    </Field>
                    <Field label="Early stop patience">
                        <Input
                            type="number"
                            min={0}
                            value={form.early_stop_patience}
                            onChange={(event) => setForm((prev) => ({ ...prev, early_stop_patience: Number(event.target.value) || 0 }))}
                        />
                    </Field>
                </div>

                <div className="grid gap-2">
                    <Label htmlFor="save-path">Save model path</Label>
                    <Input
                        id="save-path"
                        value={modelPath}
                        onChange={(event) => onModelPathChange(event.target.value)}
                        placeholder="checkpoints/mnist_cnn"
                    />
                </div>

                <div className="flex flex-wrap items-center gap-2">
                    <Button onClick={handleStart} size="lg">
                        <Play className="h-4 w-4" />
                        {state.status === "paused" ? "Resume Training" : "Start Training"}
                    </Button>
                    <Button onClick={handlePause} variant="secondary" disabled={!running}>
                        <Pause className="h-4 w-4" />
                        Pause
                    </Button>
                    <Button onClick={handleStop} variant="destructive" disabled={!running}>
                        <SquareTerminal className="h-4 w-4" />
                        Stop and Save
                    </Button>
                    <label className="ml-auto inline-flex items-center gap-2 text-sm text-muted-foreground">
                        <input
                            type="checkbox"
                            checked={form.resume_from_disk}
                            onChange={(event) => setForm((prev) => ({ ...prev, resume_from_disk: event.target.checked }))}
                        />
                        Resume from disk checkpoint
                    </label>
                </div>

                <div className="space-y-3 rounded-md border border-border p-4">
                    <div className="flex flex-wrap items-center gap-2">
                        <Badge variant={statusBadgeVariant}>{state.status}</Badge>
                        <span className="text-sm text-muted-foreground">{state.message}</span>
                    </div>
                    <Progress value={state.progress_pct} />
                    <div className="grid gap-2 text-sm text-muted-foreground sm:grid-cols-3">
                        <p>Epoch: {state.current_epoch}/{state.total_epochs || "-"}</p>
                        <p>Step: {state.current_step || 0}</p>
                        <p>Loss: {state.current_loss?.toFixed(4) ?? "-"}</p>
                    </div>
                </div>

                <TrainingCurvesChart epochLosses={state.epoch_losses} epochAccuracies={state.epoch_accuracies} />

                <div className="grid gap-4 lg:grid-cols-2">
                    <MetricList title="Epoch Losses" items={state.epoch_losses.map((value) => value.toFixed(4))} />
                    <MetricList
                        title="Epoch Accuracies"
                        items={state.epoch_accuracies.map((value) => `${(value * 100).toFixed(2)}%`)}
                    />
                </div>

                <div className="grid gap-2">
                    <Label>Live Logs</Label>
                    <Textarea readOnly value={state.logs.join("\n")} className="min-h-64 font-mono text-xs" />
                </div>

                {error ? (
                    <div className="rounded-md border border-rose-300 bg-rose-100 px-3 py-2 text-sm text-rose-800">
                        {error}
                    </div>
                ) : null}

                <div className="flex items-center gap-2 text-xs text-muted-foreground">
                    <Save className="h-3.5 w-3.5" />
                    Checkpoints are saved as <code>{modelPath}.json</code> and <code>{modelPath}_session.json</code>
                </div>
            </CardContent>
        </Card>
    );
}

function Field({ label, children }: { label: string; children: ReactNode }) {
    return (
        <div className="grid gap-1.5">
            <Label>{label}</Label>
            {children}
        </div>
    );
}

function MetricList({ title, items }: { title: string; items: string[] }) {
    return (
        <div className="rounded-md border border-border p-3">
            <h4 className="mb-2 text-sm font-medium">{title}</h4>
            <div className="max-h-32 space-y-1 overflow-auto pr-1 font-mono text-xs text-muted-foreground">
                {items.length === 0 ? <p>No data yet.</p> : items.map((item, index) => <p key={`${title}-${index}`}>#{index + 1} {item}</p>)}
            </div>
        </div>
    );
}
