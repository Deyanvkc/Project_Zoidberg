import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Activity, HelpCircle, Pause, Play, Save, SquareTerminal } from "lucide-react";
import type { ReactNode } from "react";

import { Button } from "@/shared/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/shared/ui/card";
import { Input } from "@/shared/ui/input";
import { Label } from "@/shared/ui/label";
import { Progress } from "@/shared/ui/progress";
import { Select } from "@/shared/ui/select";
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
    step_losses: [],
    step_accuracies: [],
    current_step_losses: [],
    current_step_accuracies: [],
    current_speed: null,
    step_speeds: [],
    current_step_speeds: [],
    logs: [],
};

interface TrainSectionProps {
    modelPath: string;
    onModelPathChange: (path: string) => void;
}

const FORM_STORAGE_KEY = "pneumonia-lab:train-form";

const defaultForm: Omit<StartTrainingPayload, "save_base_path"> = {
    backend: "gpu",
    dataset: "pneumonia",
    epochs: 2,
    learning_rate: 0.001,
    lr_decay: 1,
    train_limit: 200,
    test_limit: 100,
    checkpoint_every: 0,
    early_stop_patience: 0,
    lr_reduce_patience: 0,
    lr_reduce_factor: 0.5,
    batch_size: 4,
    shuffle: true,
    resume_from_disk: false,
    pneumonia_augment: false,
    pneumonia_balance: "none",
    pneumonia_image_size: 64,
    pneumonia_n_classes: 2,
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

    // Tracks the updated_at timestamp of the last REST snapshot applied so we
    // can discard SSE events that carry an older state (stale replay).
    const lastRestTimestampRef = useRef<string>("");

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
            lastRestTimestampRef.current = snapshot.updated_at;
            setState(snapshot);
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Failed to fetch training state.");
        }
    }, []);

    // Fetch once on mount.
    useEffect(() => {
        void loadState();
    }, [loadState]);

    useTrainingEvents({
        onEvent: useCallback((event: TrainEvent) => {
            // Discard events whose embedded state is older than the last REST
            // snapshot we applied — this prevents stale replays from
            // overwriting a fresher snapshot fetched on reconnect.
            if (
                lastRestTimestampRef.current &&
                event.state.updated_at < lastRestTimestampRef.current
            ) {
                return;
            }
            setState(event.state);
        }, []),
        // Re-fetch a clean REST snapshot every time the SSE connection
        // (re)opens so we never miss state from a gap in the event stream.
        onReconnect: useCallback(() => {
            void loadState();
        }, [loadState]),
    });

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
                    <Field label="Dataset" hint="Pneumonia = chest X-ray images from Kaggle (binary NORMAL vs PNEUMONIA). MNIST = handwritten digits (validation rapide du CNN). Dataset doit être présent dans data/.">
                        <Select
                            value={form.dataset}
                            options={[
                                { value: "pneumonia", label: "Chest X-Ray (Pneumonia)" },
                                { value: "mnist", label: "MNIST (digits)" },
                            ]}
                            onChange={(event) => setForm((prev) => ({ ...prev, dataset: event.target.value as "mnist" | "pneumonia" }))}
                        />
                    </Field>
                    <Field label="Backend" hint="GPU is the batched float32 backend on your NVIDIA card (CuPy) — by far the fastest (~7000 img/s); streams progress per-epoch. NumPy is the same maths vectorised on the CPU (~100x+ over pure Python, no GPU). Python is pure-Python loops — portable but slow. Numba compiles to CUDA kernels (needs the numba package). GPU falls back to CPU if CuPy isn't installed.">
                        <Select
                            value={form.backend}
                            options={[
                                { value: "gpu", label: "GPU (CUDA, fastest)" },
                                { value: "numpy", label: "NumPy (CPU, fast)" },
                                { value: "python", label: "Python (CPU, slow)" },
                                { value: "numba", label: "Numba (CUDA)" },
                            ]}
                            onChange={(event) => setForm((prev) => ({ ...prev, backend: event.target.value as "python" | "numpy" | "numba" | "gpu" }))}
                        />
                    </Field>
                    <Field label="Epochs" hint="Number of full passes over the training pool. More epochs give the network more time to converge, but too many can cause over-fitting. Watch the test accuracy curve — stop when it plateaus or starts to drop.">
                        <Input
                            type="number"
                            min={1}
                            value={form.epochs}
                            onChange={(event) => setForm((prev) => ({ ...prev, epochs: Number(event.target.value) || 1 }))}
                        />
                    </Field>
                    <Field label="Learning rate" hint="Step size applied to each weight update. Too high → loss diverges or oscillates. Too low → training is slow or gets stuck. Typical starting values: 0.01 for SGD, 0.001 with mini-batches.">
                        <Input
                            type="number"
                            step="0.0001"
                            value={form.learning_rate}
                            onChange={(event) => setForm((prev) => ({ ...prev, learning_rate: Number(event.target.value) || 0.01 }))}
                        />
                    </Field>
                    <Field label="LR decay" hint="Exponential decay multiplier applied per epoch: lr = lr₀ × decay^epoch. 1.0 = no decay. Values like 0.95–0.99 gradually shrink the learning rate so the network settles into a minimum instead of overshooting it.">
                        <Input
                            type="number"
                            step="0.01"
                            value={form.lr_decay}
                            onChange={(event) => setForm((prev) => ({ ...prev, lr_decay: Number(event.target.value) || 1 }))}
                        />
                    </Field>
                    <Field label="Train samples (0=all)" hint="How many samples to draw from the 60 000-sample MNIST training set each epoch. 0 uses all 60 000. A smaller number speeds up iteration but reduces what the network sees per epoch — useful for quick experiments.">
                        <Input
                            type="number"
                            min={0}
                            value={form.train_limit}
                            onChange={(event) => setForm((prev) => ({ ...prev, train_limit: Number(event.target.value) || 0 }))}
                        />
                    </Field>
                    <Field label="Test samples (0=all)" hint="Number of samples from the 10 000-sample MNIST test set used to compute accuracy after each epoch. 0 uses all 10 000. A smaller value makes epoch-end evaluation faster; 500–1000 is a good trade-off.">
                        <Input
                            type="number"
                            min={0}
                            value={form.test_limit}
                            onChange={(event) => setForm((prev) => ({ ...prev, test_limit: Number(event.target.value) || 0 }))}
                        />
                    </Field>
                    <Field label="Checkpoint every N epochs" hint="Save a snapshot of the model weights every N completed epochs (e.g. 5 saves at epochs 5, 10, 15…). 0 disables periodic checkpoints. A final save always happens on stop or completion.">
                        <Input
                            type="number"
                            min={0}
                            value={form.checkpoint_every}
                            onChange={(event) => setForm((prev) => ({ ...prev, checkpoint_every: Number(event.target.value) || 0 }))}
                        />
                    </Field>
                    <Field label="Early stop patience" hint="Stop training automatically if the mean epoch loss does not improve for this many consecutive epochs. 0 = disabled. Prevents wasted compute and over-fitting — values of 5–10 are common.">
                        <Input
                            type="number"
                            min={0}
                            value={form.early_stop_patience}
                            onChange={(event) => setForm((prev) => ({ ...prev, early_stop_patience: Number(event.target.value) || 0 }))}
                        />
                    </Field>
                    <Field label="LR reduce patience (0=off)" hint="ReduceLROnPlateau: if the loss doesn't improve for this many epochs, multiply the learning rate by the reduce factor. Helps escape flat regions. 0 = disabled. Typical value: 3–5 epochs.">
                        <Input
                            type="number"
                            min={0}
                            value={form.lr_reduce_patience}
                            onChange={(event) => setForm((prev) => ({ ...prev, lr_reduce_patience: Number(event.target.value) || 0 }))}
                        />
                    </Field>
                    <Field label="LR reduce factor" hint="Multiplier applied to the learning rate when a plateau is detected (see LR reduce patience). E.g. 0.5 halves the learning rate. Must be between 0 and 1 — smaller values make a more aggressive reduction.">
                        <Input
                            type="number"
                            step="0.05"
                            min={0.01}
                            max={0.99}
                            value={form.lr_reduce_factor}
                            onChange={(event) => setForm((prev) => ({ ...prev, lr_reduce_factor: Number(event.target.value) || 0.5 }))}
                        />
                    </Field>
                    <Field label="Batch size (1=SGD)" hint="Number of samples whose gradients are accumulated before a weight update. 1 = pure SGD (noisy but fast to update). Larger batches give smoother gradient estimates and can speed up training, but need a higher learning rate to compensate.">
                        <Input
                            type="number"
                            min={1}
                            value={form.batch_size}
                            onChange={(event) => setForm((prev) => ({ ...prev, batch_size: Math.max(1, Number(event.target.value) || 1) }))}
                        />
                    </Field>
                </div>

                {form.dataset === "pneumonia" && (
                    <div className="rounded-lg border border-primary/30 bg-primary/5 p-4">
                        <h3 className="mb-3 text-sm font-semibold uppercase tracking-wide text-primary">
                            Paramètres pneumonia
                        </h3>
                        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                            <Field label="Image size (px)" hint="Taille cible des images (carrée). 64 est le compromis vitesse/détail historique. Augmenter à 96 ou 128 capture plus de détails au prix d'un coût ×2 à ×4 par image.">
                                <Input
                                    type="number"
                                    min={16}
                                    max={256}
                                    step={16}
                                    value={form.pneumonia_image_size}
                                    onChange={(event) => setForm((prev) => ({ ...prev, pneumonia_image_size: Number(event.target.value) || 64 }))}
                                />
                            </Field>
                            <Field label="Balance strategy" hint="Le dataset a ~74% PNEUMONIA. oversample = duplique les NORMAL pour équilibrer. undersample = enlève des PNEUMONIA. class_weight = poids inversement proportionnels dans la loss (à venir). none = pas d'ajustement.">
                                <Select
                                    value={form.pneumonia_balance}
                                    options={[
                                        { value: "none", label: "Aucun (déséquilibré)" },
                                        { value: "oversample", label: "Oversample minorité" },
                                        { value: "undersample", label: "Undersample majorité" },
                                        { value: "class_weight", label: "Class weight" },
                                    ]}
                                    onChange={(event) => setForm((prev) => ({ ...prev, pneumonia_balance: event.target.value as typeof prev.pneumonia_balance }))}
                                />
                            </Field>
                            <Field label="Augmentation" hint="Active le pipeline d'augmentation (rotation, brightness, contrast, blur). Pas de miroir horizontal (asymétrie cardiaque).">
                                <label className="flex items-center gap-2 px-3 py-2 text-sm">
                                    <input
                                        type="checkbox"
                                        checked={form.pneumonia_augment}
                                        onChange={(event) => setForm((prev) => ({ ...prev, pneumonia_augment: event.target.checked }))}
                                    />
                                    Activée
                                </label>
                            </Field>
                            <Field label="Classes" hint="2 classes = NORMAL vs PNEUMONIA (binaire). 3 classes = NORMAL vs PNEUMONIA virale vs PNEUMONIA bactérienne — tâche plus fine (le sous-typage viral/bactérien est plus difficile). Backend GPU uniquement pour l'instant.">
                                <Select
                                    value={String(form.pneumonia_n_classes)}
                                    options={[
                                        { value: "2", label: "NORMAL vs PNEUMONIA" },
                                        { value: "3", label: "NORMAL vs VIRALE vs BACTÉRIENNE" },
                                    ]}
                                    onChange={(event) => setForm((prev) => ({ ...prev, pneumonia_n_classes: Number(event.target.value) === 3 ? 3 : 2 }))}
                                />
                            </Field>
                        </div>
                    </div>
                )}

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
                    <label className="inline-flex items-center gap-2 text-sm text-muted-foreground">
                        <input
                            type="checkbox"
                            checked={form.shuffle}
                            onChange={(event) => setForm((prev) => ({ ...prev, shuffle: event.target.checked }))}
                        />
                        Shuffle each epoch
                    </label>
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
                    <div className="grid gap-2 text-sm text-muted-foreground sm:grid-cols-4">
                        <p>Epoch: {state.current_epoch}/{state.total_epochs || "-"}</p>
                        <p>Step: {state.current_step || 0}</p>
                        <p>Loss: {state.current_loss?.toFixed(4) ?? "-"}</p>
                        <p>Speed: {state.current_speed != null ? `${state.current_speed.toFixed(1)} s/s` : "-"}</p>
                    </div>
                </div>

                {state.sample_images && state.sample_images.length > 0 ? (
                    <TrainingSamples samples={state.sample_images} />
                ) : null}

                <TrainingCurvesChart
                    epochLosses={state.epoch_losses}
                    epochAccuracies={state.epoch_accuracies}
                    stepLosses={state.step_losses}
                    stepAccuracies={state.step_accuracies}
                    currentStepLosses={state.current_step_losses}
                    currentStepAccuracies={state.current_step_accuracies}
                    stepSpeeds={state.step_speeds}
                    currentStepSpeeds={state.current_step_speeds}
                    currentSpeed={state.current_speed}
                />

                <div className="grid gap-4 lg:grid-cols-2">
                    <MetricList title="Epoch Losses" items={state.epoch_losses.map((value) => value.toFixed(4))} />
                    <MetricList
                        title="Epoch Accuracies"
                        items={state.epoch_accuracies.map((value) => `${(value * 100).toFixed(2)}%`)}
                    />
                </div>

                <LiveLogs logs={state.logs} />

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

function Hint({ text }: { text: string }) {
    const [open, setOpen] = useState(false);
    const ref = useRef<HTMLDivElement>(null);

    useEffect(() => {
        if (!open) return;
        const handler = (e: MouseEvent) => {
            if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
        };
        document.addEventListener("mousedown", handler);
        return () => document.removeEventListener("mousedown", handler);
    }, [open]);

    return (
        <div ref={ref} className="relative inline-flex">
            <button
                type="button"
                onClick={() => setOpen((v) => !v)}
                className="inline-flex h-4 w-4 items-center justify-center rounded-full text-muted-foreground transition-colors hover:text-foreground focus:outline-none"
                aria-label="Show help"
            >
                <HelpCircle className="h-3.5 w-3.5" />
            </button>
            {open && (
                <div className="absolute bottom-full left-1/2 z-50 mb-2 w-64 -translate-x-1/2 rounded-md border border-border bg-card px-3 py-2 text-xs text-card-foreground shadow-md">
                    {text}
                    <div className="absolute left-1/2 top-full h-0 w-0 -translate-x-1/2 border-x-4 border-t-4 border-x-transparent border-t-border" />
                </div>
            )}
        </div>
    );
}

function Field({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
    return (
        <div className="grid gap-1.5">
            <div className="flex items-center gap-1">
                <Label>{label}</Label>
                {hint && <Hint text={hint} />}
            </div>
            {children}
        </div>
    );
}

function MetricList({ title, items }: { title: string; items: string[] }) {
    const containerRef = useRef<HTMLDivElement>(null);
    const stickToBottom = useRef(true);

    const handleScroll = () => {
        const el = containerRef.current;
        if (!el) return;
        stickToBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 32;
    };

    useEffect(() => {
        const el = containerRef.current;
        if (!el || !stickToBottom.current) return;
        el.scrollTop = el.scrollHeight;
    }, [items]);

    return (
        <div className="rounded-md border border-border p-3">
            <h4 className="mb-2 text-sm font-medium">{title}</h4>
            <div
                ref={containerRef}
                onScroll={handleScroll}
                className="max-h-32 space-y-1 overflow-auto pr-1 font-mono text-xs text-muted-foreground"
            >
                {items.length === 0 ? <p>No data yet.</p> : items.map((item, index) => <p key={`${title}-${index}`}>#{index + 1} {item}</p>)}
            </div>
        </div>
    );
}

function TrainingSamples({ samples }: { samples: { image: string; label: string }[] }) {
    return (
        <div className="grid gap-2">
            <Label>Images d'entraînement (échantillon)</Label>
            <div className="flex flex-wrap gap-3 rounded-md border border-input bg-background p-3">
                {samples.map((s, i) => (
                    <figure key={i} className="flex flex-col items-center gap-1">
                        <img
                            src={s.image}
                            alt={s.label}
                            width={72}
                            height={72}
                            className="rounded border border-border"
                            style={{ imageRendering: "pixelated" }}
                        />
                        <figcaption
                            className={`text-[10px] font-medium ${
                                s.label === "NORMAL"
                                    ? "text-emerald-600"
                                    : s.label === "VIRUS"
                                        ? "text-amber-600"
                                        : "text-rose-600"
                            }`}
                        >
                            {s.label}
                        </figcaption>
                    </figure>
                ))}
            </div>
        </div>
    );
}

function LiveLogs({ logs }: { logs: string[] }) {
    const containerRef = useRef<HTMLDivElement>(null);
    // Track whether the user is scrolled to the bottom
    const stickToBottom = useRef(true);

    const handleScroll = () => {
        const el = containerRef.current;
        if (!el) return;
        const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 32;
        stickToBottom.current = atBottom;
    };

    useEffect(() => {
        const el = containerRef.current;
        if (!el || !stickToBottom.current) return;
        el.scrollTop = el.scrollHeight;
    }, [logs]);

    return (
        <div className="grid gap-2">
            <Label>Live Logs</Label>
            <div
                ref={containerRef}
                onScroll={handleScroll}
                className="min-h-64 max-h-64 overflow-y-auto rounded-md border border-input bg-background px-3 py-2 font-mono text-xs text-muted-foreground whitespace-pre-wrap"
            >
                {logs.length === 0
                    ? <span className="text-muted-foreground/50">No logs yet.</span>
                    : logs.map((line, i) => <div key={i}>{line}</div>)
                }
            </div>
        </div>
    );
}
