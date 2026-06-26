import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Activity, CheckCircle2, Circle, HelpCircle, Loader2, Pause, Play, Save, SquareTerminal, XCircle } from "lucide-react";
import type { ReactNode } from "react";

import { Button } from "@/shared/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/shared/ui/card";
import { Input } from "@/shared/ui/input";
import { Label } from "@/shared/ui/label";
import { Progress } from "@/shared/ui/progress";
import { Select } from "@/shared/ui/select";
import { Badge } from "@/shared/ui/badge";
import type { ProgressStep, TrainEvent, TrainState } from "@/shared/lib/types";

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
    message: "Prêt",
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
    steps: [],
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
    const errorLogs = useMemo(
        () => state.logs.filter((line) => line.startsWith("[error]") || line.startsWith("[trace]")),
        [state.logs],
    );

    const loadState = useCallback(async () => {
        try {
            const snapshot = await getTrainingState();
            setState(snapshot);
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Impossible de charger l'état de l'entraînement.");
        }
    }, []);

    // Fetch once on mount.
    useEffect(() => {
        void loadState();
    }, [loadState]);

    useTrainingEvents({
        onEvent: useCallback((event: TrainEvent) => {
            // SSE is the source of truth while a run is active. A REST snapshot
            // can race the stream on reconnect, so do not reject live frames
            // solely on timestamp ordering.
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
            setError(cause instanceof Error ? cause.message : "Impossible de lancer l'entraînement.");
        }
    };

    const handlePause = async () => {
        setError(null);
        try {
            const response = await pauseTraining();
            setState(response.state);
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Impossible de mettre l'entraînement en pause.");
        }
    };

    const handleStop = async () => {
        setError(null);
        try {
            const response = await stopTraining();
            setState(response.state);
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Impossible d'arrêter l'entraînement.");
        }
    };

    return (
        <Card>
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <Activity className="h-4 w-4" />
                    Entraînement
                </CardTitle>
                <CardDescription>
                    Configure le jeu de données et les hyperparamètres, puis suis la progression en direct.
                </CardDescription>
            </CardHeader>
            <CardContent className="space-y-6">
                <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                    <Field label="Jeu de données" hint="Pneumonie = radiographies thoraciques Kaggle. MNIST = chiffres manuscrits pour validation rapide du CNN. Le jeu de données doit être présent dans data/.">
                        <Select
                            value={form.dataset}
                            options={[
                                { value: "pneumonia", label: "Radiographies thoraciques" },
                                { value: "mnist", label: "MNIST (digits)" },
                            ]}
                            onChange={(event) => setForm((prev) => ({ ...prev, dataset: event.target.value as "mnist" | "pneumonia" }))}
                        />
                    </Field>
                    <Field label="Moteur de calcul" hint="GPU est le moteur batché le plus rapide. NumPy vectorise le calcul sur CPU. Python est portable mais lent. Numba compile des noyaux CUDA si l'environnement le permet.">
                        <Select
                            value={form.backend}
                            options={[
                                { value: "gpu", label: "GPU (CUDA, plus rapide)" },
                                { value: "numpy", label: "NumPy (CPU, rapide)" },
                                { value: "python", label: "Python (CPU, lent)" },
                                { value: "numba", label: "Numba (CUDA)" },
                            ]}
                            onChange={(event) => setForm((prev) => ({ ...prev, backend: event.target.value as "python" | "numpy" | "numba" | "gpu" }))}
                        />
                    </Field>
                    <Field label="Époques" hint="Nombre de passages complets sur le jeu d'entraînement. Trop peu : sous-apprentissage. Trop : risque de surapprentissage.">
                        <Input
                            type="number"
                            min={1}
                            value={form.epochs}
                            onChange={(event) => setForm((prev) => ({ ...prev, epochs: Number(event.target.value) || 1 }))}
                        />
                    </Field>
                    <Field label="Taux d'apprentissage" hint="Taille du pas de mise à jour. Trop haut : divergence. Trop bas : entraînement lent.">
                        <Input
                            type="number"
                            step="0.0001"
                            value={form.learning_rate}
                            onChange={(event) => setForm((prev) => ({ ...prev, learning_rate: Number(event.target.value) || 0.01 }))}
                        />
                    </Field>
                    <Field label="Décroissance du taux d'apprentissage" hint="Multiplicateur appliqué à chaque époque : lr = lr₀ × décroissance^époque. 1.0 désactive la décroissance. Des valeurs comme 0.95 ou 0.99 réduisent progressivement le pas d'apprentissage.">
                        <Input
                            type="number"
                            step="0.01"
                            value={form.lr_decay}
                            onChange={(event) => setForm((prev) => ({ ...prev, lr_decay: Number(event.target.value) || 1 }))}
                        />
                    </Field>
                    <Field label="Échantillons d'entraînement (0=tout)" hint="Limite le nombre d'images d'entraînement. Utile pour une démonstration rapide.">
                        <Input
                            type="number"
                            min={0}
                            value={form.train_limit}
                            onChange={(event) => setForm((prev) => ({ ...prev, train_limit: Number(event.target.value) || 0 }))}
                        />
                    </Field>
                    <Field label="Échantillons test (0=tout)" hint="Nombre d'images utilisées pour mesurer l'accuracy après chaque époque.">
                        <Input
                            type="number"
                            min={0}
                            value={form.test_limit}
                            onChange={(event) => setForm((prev) => ({ ...prev, test_limit: Number(event.target.value) || 0 }))}
                        />
                    </Field>
                    <Field label="Checkpoint toutes les N époques" hint="Sauvegarde périodique des poids. 0 désactive les checkpoints intermédiaires.">
                        <Input
                            type="number"
                            min={0}
                            value={form.checkpoint_every}
                            onChange={(event) => setForm((prev) => ({ ...prev, checkpoint_every: Number(event.target.value) || 0 }))}
                        />
                    </Field>
                    <Field label="Patience d'arrêt anticipé" hint="Arrête automatiquement si la perte ne s'améliore plus. 0 = désactivé.">
                        <Input
                            type="number"
                            min={0}
                            value={form.early_stop_patience}
                            onChange={(event) => setForm((prev) => ({ ...prev, early_stop_patience: Number(event.target.value) || 0 }))}
                        />
                    </Field>
                    <Field label="Patience de réduction LR" hint="Réduit le taux d'apprentissage si la perte ne s'améliore plus pendant ce nombre d'époques. 0 désactive ce mécanisme. Valeur typique : 3 à 5 époques.">
                        <Input
                            type="number"
                            min={0}
                            value={form.lr_reduce_patience}
                            onChange={(event) => setForm((prev) => ({ ...prev, lr_reduce_patience: Number(event.target.value) || 0 }))}
                        />
                    </Field>
                    <Field label="Facteur de réduction LR" hint="Multiplicateur appliqué au taux d'apprentissage quand un plateau est détecté. Par exemple, 0.5 divise le taux d'apprentissage par deux. La valeur doit rester entre 0 et 1.">
                        <Input
                            type="number"
                            step="0.05"
                            min={0.01}
                            max={0.99}
                            value={form.lr_reduce_factor}
                            onChange={(event) => setForm((prev) => ({ ...prev, lr_reduce_factor: Number(event.target.value) || 0.5 }))}
                        />
                    </Field>
                    <Field label="Taille de batch (1 = SGD)" hint="Nombre d'images par mise à jour. Un batch plus grand stabilise le gradient.">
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
                            <Field label="Taille d'image (px)" hint="Taille cible des images carrées. 64 est le compromis vitesse/détail historique. Augmenter à 96 ou 128 capture plus de détails au prix d'un coût plus élevé.">
                                <Input
                                    type="number"
                                    min={24}
                                    step={16}
                                    value={form.pneumonia_image_size}
                                    onChange={(event) => setForm((prev) => ({ ...prev, pneumonia_image_size: Number(event.target.value) || 64 }))}
                                />
                            </Field>
                            <Field label="Stratégie d'équilibrage" hint="Le jeu d'entraînement contient environ 74 % de PNEUMONIA. oversample duplique la classe minoritaire, undersample réduit la majoritaire, class_weight pondère la perte.">
                                <Select
                                    value={form.pneumonia_balance}
                                    options={[
                                        { value: "none", label: "Aucun (déséquilibré)" },
                                        { value: "oversample", label: "Oversample minorité" },
                                        { value: "undersample", label: "Undersample majorité" },
                                        { value: "class_weight", label: "Poids de classe" },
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
                    <Label htmlFor="save-path">Chemin de sauvegarde du modèle</Label>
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
                        {state.status === "paused" ? "Reprendre l'entraînement" : "Lancer l'entraînement"}
                    </Button>
                    <Button onClick={handlePause} variant="secondary" disabled={!running}>
                        <Pause className="h-4 w-4" />
                        Pause
                    </Button>
                    <Button onClick={handleStop} variant="destructive" disabled={!running}>
                        <SquareTerminal className="h-4 w-4" />
                        Arrêter et sauvegarder
                    </Button>
                    <label className="inline-flex items-center gap-2 text-sm text-muted-foreground">
                        <input
                            type="checkbox"
                            checked={form.shuffle}
                            onChange={(event) => setForm((prev) => ({ ...prev, shuffle: event.target.checked }))}
                        />
                        Mélanger à chaque époque
                    </label>
                    <label className="ml-auto inline-flex items-center gap-2 text-sm text-muted-foreground">
                        <input
                            type="checkbox"
                            checked={form.resume_from_disk}
                            onChange={(event) => setForm((prev) => ({ ...prev, resume_from_disk: event.target.checked }))}
                        />
                        Reprendre depuis le checkpoint disque
                    </label>
                </div>

                <div className="space-y-3 rounded-md border border-border p-4">
                    <div className="flex flex-wrap items-center gap-2">
                        <Badge variant={statusBadgeVariant}>{trainingStatusLabel(state.status)}</Badge>
                        <span className="text-sm text-muted-foreground">{state.message}</span>
                    </div>
                    <Progress value={state.progress_pct} />
                    <div className="grid gap-2 text-sm text-muted-foreground sm:grid-cols-4">
                        <p>Époque : {state.current_epoch}/{state.total_epochs || "-"}</p>
                        <p>Étape : {state.current_step || 0}</p>
                        <p>Perte : {state.current_loss?.toFixed(4) ?? "-"}</p>
                        <p>Vitesse : {state.current_speed != null ? `${state.current_speed.toFixed(1)} img/s` : "-"}</p>
                    </div>
                </div>

                <StepTimeline steps={state.steps ?? []} />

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
                    <MetricList title="Perte par époque" items={state.epoch_losses.map((value) => value.toFixed(4))} />
                    <MetricList
                        title="Exactitude par époque"
                        items={state.epoch_accuracies.map((value) => `${(value * 100).toFixed(2)}%`)}
                    />
                </div>

                {errorLogs.length > 0 ? <ErrorTracePanel logs={errorLogs} /> : null}

                <LiveLogs logs={state.logs} />

                {error ? (
                    <div className="rounded-md border border-rose-300 bg-rose-100 px-3 py-2 text-sm text-rose-800">
                        {error}
                    </div>
                ) : null}

                <div className="flex items-center gap-2 text-xs text-muted-foreground">
                    <Save className="h-3.5 w-3.5" />
                    Les checkpoints sont sauvegardés dans <code>{modelPath}.json</code> et <code>{modelPath}_session.json</code>
                </div>
            </CardContent>
        </Card>
    );
}

function StepTimeline({ steps }: { steps: ProgressStep[] }) {
    if (steps.length === 0) return null;
    return (
        <div className="rounded-md border border-border p-4">
            <h4 className="mb-3 text-sm font-medium">Progression détaillée</h4>
            <div className="grid gap-2">
                {steps.map((step) => (
                    <div key={step.id} className="flex gap-3 rounded-md border border-border/70 bg-background px-3 py-2">
                        <StepIcon status={step.status} />
                        <div className="min-w-0 flex-1">
                            <div className="flex items-center justify-between gap-3">
                                <p className="truncate text-sm font-medium">{step.label}</p>
                                {step.progress_pct != null ? (
                                    <span className="shrink-0 font-mono text-xs text-muted-foreground">
                                        {Math.round(step.progress_pct)}%
                                    </span>
                                ) : null}
                            </div>
                            <p className={`${step.status === "error" ? "whitespace-pre-wrap break-words" : "truncate"} text-xs text-muted-foreground`}>
                                {step.detail ?? statusLabel(step.status)}
                            </p>
                            {step.progress_pct != null ? (
                                <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-muted">
                                    <div
                                        className="h-full rounded-full bg-primary transition-all"
                                        style={{ width: `${Math.max(0, Math.min(100, step.progress_pct))}%` }}
                                    />
                                </div>
                            ) : null}
                        </div>
                    </div>
                ))}
            </div>
        </div>
    );
}

function StepIcon({ status }: { status: ProgressStep["status"] }) {
    if (status === "completed") return <CheckCircle2 className="mt-0.5 h-4 w-4 text-emerald-600" />;
    if (status === "running") return <Loader2 className="mt-0.5 h-4 w-4 animate-spin text-primary" />;
    if (status === "error") return <XCircle className="mt-0.5 h-4 w-4 text-rose-600" />;
    if (status === "stopped") return <SquareTerminal className="mt-0.5 h-4 w-4 text-amber-600" />;
    return <Circle className="mt-0.5 h-4 w-4 text-muted-foreground" />;
}

function statusLabel(status: ProgressStep["status"]) {
    if (status === "completed") return "Terminé";
    if (status === "running") return "En cours";
    if (status === "error") return "Erreur";
    if (status === "stopped") return "Arrêté";
    return "En attente";
}

function trainingStatusLabel(status: TrainState["status"]) {
    if (status === "completed") return "Terminé";
    if (status === "running") return "En cours";
    if (status === "paused") return "En pause";
    if (status === "stopped") return "Arrêté";
    if (status === "error") return "Erreur";
    return "Inactif";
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
                aria-label="Afficher l'aide"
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
                {items.length === 0 ? <p>Aucune donnée pour le moment.</p> : items.map((item, index) => <p key={`${title}-${index}`}>#{index + 1} {item}</p>)}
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

function ErrorTracePanel({ logs }: { logs: string[] }) {
    const containerRef = useRef<HTMLDivElement>(null);

    useEffect(() => {
        const el = containerRef.current;
        if (!el) return;
        el.scrollTop = el.scrollHeight;
    }, [logs]);

    return (
        <div className="grid gap-2">
            <Label>Traces d'erreur</Label>
            <div
                ref={containerRef}
                className="max-h-56 overflow-y-auto rounded-md border border-rose-300 bg-rose-50 px-3 py-2 font-mono text-xs text-rose-900 whitespace-pre-wrap"
            >
                {logs.map((line, i) => <div key={i}>{line}</div>)}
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
            <Label>Logs en direct</Label>
            <div
                ref={containerRef}
                onScroll={handleScroll}
                className="min-h-64 max-h-64 overflow-y-auto rounded-md border border-input bg-background px-3 py-2 font-mono text-xs text-muted-foreground whitespace-pre-wrap"
            >
                {logs.length === 0
                    ? <span className="text-muted-foreground/50">Aucun log pour le moment.</span>
                    : logs.map((line, i) => <div key={i}>{line}</div>)
                }
            </div>
        </div>
    );
}
