import { useCallback, useEffect, useMemo, useState } from "react";
import { CheckCircle2, Circle, FileText, FlaskConical, Loader2, Play, RefreshCw, Square, Wand2, XCircle } from "lucide-react";

import { Badge } from "@/shared/ui/badge";
import { Button } from "@/shared/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/shared/ui/card";
import { Input } from "@/shared/ui/input";
import { Label } from "@/shared/ui/label";
import { Progress } from "@/shared/ui/progress";
import { Select } from "@/shared/ui/select";
import type { JobKind, JobPreset, JobState, ProgressStep, ProjectStatus } from "@/shared/lib/types";
import {
    getJobState,
    getProjectStatus,
    startProjectJob,
    stopProjectJob,
} from "@/features/project/lib/project-api";
import { useProjectJobEvents } from "@/features/project/hooks/use-project-job-events";

const emptyJob: JobState = {
    status: "idle",
    kind: null,
    preset: null,
    progress_pct: 0,
    started_at: null,
    updated_at: new Date().toISOString(),
    logs: [],
    artifacts: [],
    steps: [],
    metrics_summary: {},
    error: null,
};

const ACTIONS: Array<{ kind: JobKind; label: string; description: string }> = [
    { kind: "refresh_project_status", label: "Vérifier les critères", description: "Met à jour la checklist du sujet et du grading." },
    { kind: "train_baseline", label: "Lancer la régression logistique", description: "Baseline linéaire rapide pour comparer les modèles." },
    { kind: "train_mlp", label: "Lancer le MLP", description: "Réseau dense à une couche cachée, configurable." },
    { kind: "train_cnn", label: "Lancer le CNN", description: "Modèle image principal, avec moteur NumPy par défaut." },
    { kind: "train_som", label: "Lancer la SOM", description: "Carte auto-organisatrice pour visualiser les clusters." },
    { kind: "run_cross_validation", label: "Validation croisée", description: "Génère report/cv_results.json avec moyenne et écart-type." },
    { kind: "run_simple_split_comparison", label: "Comparer entraînement/test", description: "Compare LR, MLP et CNN sur le même protocole simple." },
    { kind: "run_final_evaluation", label: "Évaluation finale", description: "Évalue le checkpoint sélectionné sur le test officiel." },
    { kind: "generate_report", label: "Générer le rapport", description: "Reconstruit le rapport HTML depuis les artefacts partagés." },
];

export function ProjectPipelinePage() {
    const [job, setJob] = useState<JobState>(emptyJob);
    const [status, setStatus] = useState<ProjectStatus | null>(null);
    const [preset, setPreset] = useState<JobPreset>("demo");
    const [modelPath, setModelPath] = useState("checkpoints/cnn/cnn_split");
    const [error, setError] = useState<string | null>(null);

    const refresh = useCallback(async () => {
        try {
            const [jobState, projectStatus] = await Promise.all([getJobState(), getProjectStatus()]);
            setJob(jobState);
            setStatus(projectStatus);
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Impossible de charger l'état du pipeline.");
        }
    }, []);

    useEffect(() => {
        void refresh();
    }, [refresh]);

    useProjectJobEvents({
        onEvent: useCallback((event) => {
            setJob(event.state);
            if (event.state.status === "completed") void refresh();
        }, [refresh]),
        onReconnect: refresh,
    });

    const running = job.status === "running";
    const statusVariant = useMemo(() => {
        if (job.status === "completed") return "success" as const;
        if (job.status === "error") return "error" as const;
        if (job.status === "running") return "default" as const;
        return "secondary" as const;
    }, [job.status]);

    const run = async (kind: JobKind) => {
        setError(null);
        const settings: Record<string, unknown> = {};
        if (kind === "run_final_evaluation") settings.model_path = modelPath;
        if (kind === "train_cnn" || kind === "run_simple_split_comparison") {
            settings.backend = "numpy";
            settings.augment = true;
            settings.balance = "oversample";
        }
        try {
            const response = await startProjectJob({ kind, preset, settings });
            setJob(response.state);
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Impossible de lancer le job.");
        }
    };

    const stop = async () => {
        setError(null);
        try {
            const response = await stopProjectJob();
            setJob(response.state);
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Impossible d'arrêter le job.");
        }
    };

    return (
        <section className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_380px]">
            <div className="space-y-6">
                <Card>
                    <CardHeader>
                        <CardTitle className="flex items-center gap-2">
                            <FlaskConical className="h-4 w-4" />
                            Pipeline projet
                        </CardTitle>
                        <CardDescription>
                            Lance les étapes demandées par le sujet et produit les artefacts partagés par le dashboard, les notebooks et le rapport.
                        </CardDescription>
                    </CardHeader>
                    <CardContent className="space-y-5">
                        <div className="grid gap-4 md:grid-cols-3">
                            <div className="grid gap-2">
                                <Label>Preset d'exécution</Label>
                                <Select
                                    value={preset}
                                    options={[
                                        { value: "demo", label: "Démo rapide" },
                                        { value: "rapide", label: "Run intermédiaire" },
                                        { value: "complet", label: "Run complet" },
                                    ]}
                                    onChange={(event) => setPreset(event.target.value as JobPreset)}
                                />
                            </div>
                            <div className="grid gap-2 md:col-span-2">
                                <Label>Checkpoint pour l'évaluation finale</Label>
                                <Input value={modelPath} onChange={(event) => setModelPath(event.target.value)} />
                            </div>
                        </div>

                        <div className="grid gap-3 md:grid-cols-2">
                            {ACTIONS.map((action) => (
                                <button
                                    key={action.kind}
                                    type="button"
                                    onClick={() => void run(action.kind)}
                                    disabled={running}
                                    className="rounded-lg border border-border bg-background p-4 text-left transition-colors hover:border-primary/40 hover:bg-primary/5 disabled:cursor-not-allowed disabled:opacity-60"
                                >
                                    <span className="flex items-center gap-2 font-medium">
                                        <Play className="h-4 w-4 text-primary" />
                                        {action.label}
                                    </span>
                                    <span className="mt-1 block text-sm text-muted-foreground">{action.description}</span>
                                </button>
                            ))}
                        </div>
                    </CardContent>
                </Card>

                <MutationPolicy policy={status?.augmentation_policy} />
            </div>

            <aside className="space-y-6">
                <Card>
                    <CardHeader>
                        <CardTitle className="flex items-center gap-2">
                            <RefreshCw className="h-4 w-4" />
                            État du job
                        </CardTitle>
                    </CardHeader>
                    <CardContent className="space-y-4">
                        <div className="flex items-center gap-2">
                            <Badge variant={statusVariant}>{jobStatusLabel(job.status)}</Badge>
                            <span className="text-sm text-muted-foreground">{job.kind ?? "Aucun job lancé"}</span>
                        </div>
                        <Progress value={job.progress_pct} />
                        <StepTimeline steps={job.steps} />
                        <div className="flex flex-wrap gap-2">
                            <Button onClick={() => void refresh()} variant="secondary">
                                <RefreshCw className="h-4 w-4" />
                                Rafraîchir
                            </Button>
                            <Button onClick={() => void stop()} variant="destructive" disabled={!running}>
                                <Square className="h-4 w-4" />
                                Arrêter
                            </Button>
                        </div>
                        {error || job.error ? (
                            <div className="rounded-md border border-rose-300 bg-rose-100 px-3 py-2 text-sm text-rose-800">
                                {error ?? job.error}
                            </div>
                        ) : null}
                        <div className="max-h-64 overflow-auto rounded-md border border-border bg-background p-3 font-mono text-xs text-muted-foreground">
                            {job.logs.length === 0 ? "Aucun log pour le moment." : job.logs.map((line, index) => <div key={index}>{line}</div>)}
                        </div>
                    </CardContent>
                </Card>

                <Checklist status={status} />
                <Artifacts artifacts={job.artifacts} />
            </aside>
        </section>
    );
}

function StepTimeline({ steps }: { steps: ProgressStep[] }) {
    if (steps.length === 0) return <p className="text-sm text-muted-foreground">Aucune étape détaillée pour le moment.</p>;
    return (
        <div className="space-y-2">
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
                        <p className="truncate text-xs text-muted-foreground">{step.detail ?? statusLabel(step.status)}</p>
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
    );
}

function StepIcon({ status }: { status: ProgressStep["status"] }) {
    if (status === "completed") return <CheckCircle2 className="mt-0.5 h-4 w-4 text-emerald-600" />;
    if (status === "running") return <Loader2 className="mt-0.5 h-4 w-4 animate-spin text-primary" />;
    if (status === "error") return <XCircle className="mt-0.5 h-4 w-4 text-rose-600" />;
    if (status === "stopped") return <Square className="mt-0.5 h-4 w-4 text-amber-600" />;
    return <Circle className="mt-0.5 h-4 w-4 text-muted-foreground" />;
}

function statusLabel(status: ProgressStep["status"]) {
    if (status === "completed") return "Terminé";
    if (status === "running") return "En cours";
    if (status === "error") return "Erreur";
    if (status === "stopped") return "Arrêté";
    return "En attente";
}

function jobStatusLabel(status: JobState["status"]) {
    if (status === "completed") return "Terminé";
    if (status === "running") return "En cours";
    if (status === "error") return "Erreur";
    if (status === "stopped") return "Arrêté";
    return "Inactif";
}

function Checklist({ status }: { status: ProjectStatus | null }) {
    const items = status?.items ?? [];
    return (
        <Card>
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <CheckCircle2 className="h-4 w-4" />
                    Critères du projet
                </CardTitle>
                <CardDescription>
                    {status ? `${status.summary.ok}/${status.summary.total} éléments présents` : "Checklist non générée."}
                </CardDescription>
            </CardHeader>
            <CardContent className="space-y-2">
                {items.length === 0 ? <p className="text-sm text-muted-foreground">Aucun état disponible. Lance “Vérifier les critères”.</p> : null}
                {items.map((item) => (
                    <div key={item.label} className="flex items-center justify-between gap-3 rounded-md border border-border px-3 py-2 text-sm">
                        <span>{item.label}</span>
                        <Badge variant={item.status === "ok" ? "success" : "warning"}>{item.status === "ok" ? "présent" : "manquant"}</Badge>
                    </div>
                ))}
            </CardContent>
        </Card>
    );
}

function Artifacts({ artifacts }: { artifacts: JobState["artifacts"] }) {
    return (
        <Card>
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <FileText className="h-4 w-4" />
                    Artefacts produits
                </CardTitle>
            </CardHeader>
            <CardContent className="space-y-2">
                {artifacts.length === 0 ? <p className="text-sm text-muted-foreground">Aucun artefact pour le moment.</p> : null}
                {artifacts.map((artifact) => (
                    <div key={artifact.path} className="rounded-md border border-border px-3 py-2 text-sm">
                        <div className="flex items-center justify-between gap-3">
                            <span className="font-medium">{artifact.label}</span>
                            <Badge variant={artifact.exists ? "success" : "warning"}>{artifact.exists ? "créé" : "absent"}</Badge>
                        </div>
                        <p className="mt-1 truncate font-mono text-xs text-muted-foreground">{artifact.path}</p>
                    </div>
                ))}
            </CardContent>
        </Card>
    );
}

function MutationPolicy({ policy }: { policy?: ProjectStatus["augmentation_policy"] }) {
    return (
        <Card>
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <Wand2 className="h-4 w-4" />
                    Mutations du dataset
                </CardTitle>
                <CardDescription>
                    Les mutations sont des augmentations réalistes appliquées uniquement aux images d'entraînement.
                </CardDescription>
            </CardHeader>
            <CardContent className="grid gap-4 md:grid-cols-2">
                <div>
                    <h3 className="mb-2 text-sm font-semibold">Autorisées</h3>
                    <ul className="space-y-1 text-sm text-muted-foreground">
                        {(policy?.autorisees ?? [
                            "rotation légère",
                            "translation légère",
                            "zoom léger",
                            "luminosité et contraste",
                            "flou léger",
                            "bruit gaussien ou poisson",
                        ]).map((item) => <li key={item}>- {item}</li>)}
                    </ul>
                </div>
                <div>
                    <h3 className="mb-2 text-sm font-semibold">Interdites</h3>
                    <ul className="space-y-1 text-sm text-muted-foreground">
                        {(policy?.interdites ?? [
                            "miroir horizontal : asymétrie anatomique",
                            "miroir vertical : image médicalement incohérente",
                        ]).map((item) => <li key={item}>- {item}</li>)}
                    </ul>
                </div>
                <p className="md:col-span-2 text-sm text-muted-foreground">
                    {policy?.sens_dataset ?? "L'augmentation ne crée pas de nouveaux patients : elle régularise l'apprentissage et réduit le surapprentissage au cadrage, à la luminosité et aux petits décalages. Validation et test ne sont jamais augmentés."}
                </p>
            </CardContent>
        </Card>
    );
}
