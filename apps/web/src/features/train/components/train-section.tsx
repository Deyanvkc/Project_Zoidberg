import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Activity, CheckCircle2, ChevronDown, Circle, HelpCircle, Loader2, Pause, Pencil, Play, RefreshCw, Save, SquareTerminal, Trash2, XCircle } from "lucide-react";
import type { ReactNode } from "react";

import { Button } from "@/shared/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/shared/ui/card";
import { Input } from "@/shared/ui/input";
import { Label } from "@/shared/ui/label";
import { Progress } from "@/shared/ui/progress";
import { Select } from "@/shared/ui/select";
import { Badge } from "@/shared/ui/badge";
import { StatusPill } from "@/shared/ui/status-pill";
import type { ProgressStep, TrainEvent, TrainState } from "@/shared/lib/types";

import {
    deleteTrainingPreset,
    deleteTrainingResult,
    getTrainingPresets,
    getTrainingResults,
    getTrainingState,
    pauseTraining,
    saveTrainingPreset,
    startTraining,
    stopTraining,
    type StartTrainingPayload,
    type TrainingPreset,
    type TrainingResult,
} from "@/features/train/lib/train-api";
import { useTrainingEvents } from "@/features/train/hooks/use-training-events";
import { TrainingCurvesChart } from "@/features/train/components/training-curves-chart";
import { getPreparedDatasets } from "@/features/data/lib/data-api";
import { fetchCheckpoints } from "@/features/checkpoints/lib/checkpoints-api";
import type { PreparedDataset } from "@/shared/lib/types";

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
const SELECTED_PREP_KEY = "pneumonia-lab:selected-prepared-dataset";

const defaultForm: Omit<StartTrainingPayload, "save_base_path"> = {
    backend: "numpy",
    dataset: "pneumonia",
    algorithm: "custom_cnn",
    mlp_hidden_size: 32,
    som_width: 10,
    som_height: 10,
    som_pca_components: 50,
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
    pneumonia_label_mode: "binary",
    prepared_dataset_id: null,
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
    const [preparedDatasets, setPreparedDatasets] = useState<PreparedDataset[]>([]);
    const [checkpointItems, setCheckpointItems] = useState<string[]>([]);
    const [presets, setPresets] = useState<TrainingPreset[]>([]);
    const [presetName, setPresetName] = useState("Preset pneumonia");
    const [results, setResults] = useState<TrainingResult[]>([]);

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
    const selectedPrepared = useMemo(
        () => preparedDatasets.find((item) => item.id === form.prepared_dataset_id) ?? null,
        [preparedDatasets, form.prepared_dataset_id],
    );
    const modelPathParts = useMemo(() => splitModelPath(modelPath), [modelPath]);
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

    // Only datasets whose images were generated ("Générer les images" on the
    // Données page) appear here — config-only presets do not. Refreshable so a
    // dataset generated after this view mounted can be picked up without reload.
    const refreshPrepared = useCallback(async () => {
        try {
            const response = await getPreparedDatasets();
            setPreparedDatasets(response.items);
            const selected = localStorage.getItem(SELECTED_PREP_KEY);
            if (selected && response.items.some((item) => item.id === selected)) {
                setForm((prev) => ({ ...prev, prepared_dataset_id: selected }));
            }
        } catch {
            setPreparedDatasets([]);
        }
    }, [setForm]);

    useEffect(() => {
        void refreshPrepared();
    }, [refreshPrepared]);

    useEffect(() => {
        fetchCheckpoints()
            .then((response) => setCheckpointItems(response.items))
            .catch(() => setCheckpointItems([]));
        getTrainingPresets()
            .then((response) => setPresets(response.items))
            .catch(() => setPresets([]));
        getTrainingResults()
            .then((response) => setResults(response.items))
            .catch(() => setResults([]));
    }, []);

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
            let finalModelPath = modelPath;
            if (selectedPrepared && !form.resume_from_disk) {
                const safeName = selectedPrepared.name.replace(/[^a-z0-9_]/gi, '_');
                if (!modelPath.includes(safeName)) {
                    finalModelPath = `${modelPath}_${safeName}`;
                    onModelPathChange(finalModelPath);
                }
            }

            const response = await startTraining({
                ...form,
                save_base_path: finalModelPath,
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

    const handleSavePreset = async () => {
        setError(null);
        try {
            let finalModelPath = modelPath;
            if (selectedPrepared && !form.resume_from_disk) {
                const safeName = selectedPrepared.name.replace(/[^a-z0-9_]/gi, '_');
                if (!modelPath.includes(safeName)) {
                    finalModelPath = `${modelPath}_${safeName}`;
                }
            }
            const response = await saveTrainingPreset(presetName, { ...form, save_base_path: finalModelPath });
            setPresets((items) => [response.item, ...items.filter((item) => item.id !== response.item.id)]);
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Impossible de sauvegarder le preset.");
        }
    };

    const handleLoadPreset = (preset: TrainingPreset) => {
        const { save_base_path, ...settings } = preset.settings as StartTrainingPayload;
        setForm((prev) => ({ ...prev, ...settings }));
        if (save_base_path) onModelPathChange(save_base_path);
        setPresetName(preset.name);
    };

    const handleDeletePreset = async (id: string) => {
        await deleteTrainingPreset(id);
        setPresets((items) => items.filter((item) => item.id !== id));
    };

    const handleRenamePreset = async (preset: TrainingPreset) => {
        const nextName = window.prompt("Nouveau nom du preset", preset.name)?.trim();
        if (!nextName || nextName === preset.name) return;
        setError(null);
        try {
            const response = await saveTrainingPreset(nextName, preset.settings, preset.id);
            setPresets((items) => items.map((item) => item.id === preset.id ? response.item : item));
            if (presetName === preset.name) setPresetName(nextName);
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Impossible de renommer le preset.");
        }
    };

    const refreshResults = async () => {
        const response = await getTrainingResults();
        setResults(response.items);
    };

    const handleDeleteResult = async (id: string) => {
        await deleteTrainingResult(id);
        setResults((items) => items.filter((item) => item.id !== id));
    };

    const monitorStatus =
        state.status === "running" ? "running" :
        state.status === "paused" ? "paused" :
        state.status === "error" ? "error" :
        state.status === "completed" ? "ready" : "idle";

    return (
        <div className="grid gap-6 xl:grid-cols-[minmax(0,440px)_minmax(0,1fr)]">
            {/* ── LEFT: Configuration ───────────────────────────────── */}
            <div className="space-y-4">
                <Card>
                    <CardHeader>
                        <CardTitle className="flex items-center gap-2">
                            <Activity className="h-4 w-4" />
                            Configuration
                        </CardTitle>
                        <CardDescription>
                            Choisis le modèle, le jeu de données et les hyperparamètres, puis lance l'entraînement.
                        </CardDescription>
                    </CardHeader>
                    <CardContent className="space-y-4">
                        {/* Algorithm — promoted to the top so the dashboard reads as multi-model, not CNN-only. */}
                        <div className="rounded-lg border border-primary/30 bg-primary/5 p-4">
                            <Field label="Modèle (Algorithme)" hint="CNN = réseau convolutif (défaut). MLP et Baseline (régression logistique) = modèles de comparaison. Cascade = 2 CNN en série (NORMAL/PNEUMONIA puis VIRUS/BACTERIA). SOM = carte auto-organisatrice non supervisée.">
                                <Select
                                    value={form.algorithm}
                                    disabled={form.resume_from_disk}
                                    options={[
                                        { value: "custom_cnn", label: "CNN — Réseau convolutif (défaut)" },
                                        { value: "mlp", label: "MLP — Perceptron multicouche" },
                                        { value: "baseline", label: "Baseline — Régression logistique" },
                                        { value: "hierarchical", label: "Cascade hiérarchique (2 étages)" },
                                        { value: "som", label: "SOM — Carte auto-organisatrice (non supervisé)" },
                                    ]}
                                    onChange={(event) => setForm((prev) => ({ ...prev, algorithm: event.target.value }))}
                                />
                            </Field>
                            {form.resume_from_disk && (
                                <div className="mt-2 flex flex-wrap items-center justify-between gap-2 rounded-md border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-900">
                                    <span className="min-w-0">
                                        🔒 Modèle verrouillé : « Reprendre depuis le checkpoint disque » est coché (section Avancé), ce qui impose l'architecture du checkpoint.
                                    </span>
                                    <Button
                                        type="button"
                                        variant="outline"
                                        size="sm"
                                        onClick={() => setForm((prev) => ({ ...prev, resume_from_disk: false }))}
                                    >
                                        Changer de modèle
                                    </Button>
                                </div>
                            )}
                            {form.algorithm === "mlp" && (
                                <div className="mt-3">
                                    <Field label="Taille de la couche cachée" hint="Le nombre de neurones dans la couche cachée de votre MLP. Un réseau plus large peut apprendre des relations plus complexes.">
                                        <Input
                                            type="number"
                                            min={1}
                                            max={1024}
                                            disabled={form.resume_from_disk}
                                            value={form.mlp_hidden_size}
                                            onChange={(event) => setForm((prev) => ({ ...prev, mlp_hidden_size: Number(event.target.value) || 32 }))}
                                        />
                                    </Field>
                                </div>
                            )}
                            {form.algorithm === "som" && (
                                <div className="mt-3 grid gap-4 md:grid-cols-3">
                                    <Field label="Grille — largeur" hint="Nombre de neurones en largeur de la carte.">
                                        <Input type="number" min={2} max={64} value={form.som_width}
                                            onChange={(event) => setForm((prev) => ({ ...prev, som_width: Number(event.target.value) || 10 }))} />
                                    </Field>
                                    <Field label="Grille — hauteur" hint="Nombre de neurones en hauteur de la carte.">
                                        <Input type="number" min={2} max={64} value={form.som_height}
                                            onChange={(event) => setForm((prev) => ({ ...prev, som_height: Number(event.target.value) || 10 }))} />
                                    </Field>
                                    <Field label="Composantes PCA" hint="Réduction de dimension avant la SOM. Plus petit = plus rapide.">
                                        <Input type="number" min={2} max={256} value={form.som_pca_components}
                                            onChange={(event) => setForm((prev) => ({ ...prev, som_pca_components: Number(event.target.value) || 50 }))} />
                                    </Field>
                                </div>
                            )}
                            {form.algorithm === "som" ? (
                                <p className="mt-3 text-xs text-muted-foreground">
                                    SOM <strong>non supervisée</strong> : la courbe « perte » affiche l'<strong>erreur de quantification</strong>
                                    (elle décroît à la convergence) ; l'exactitude vient d'un vote majoritaire post-entraînement.
                                    U-matrix et hit-map apparaissent dans les échantillons.
                                </p>
                            ) : form.algorithm === "hierarchical" ? (
                                <p className="mt-3 text-xs text-muted-foreground">
                                    Cascade : entraîne d'abord un CNN <strong>NORMAL vs PNEUMONIA</strong>, puis un CNN
                                    <strong> VIRUS vs BACTERIA</strong> sur les pneumonies. Les courbes d'époques s'enchaînent
                                    (étage 1 puis étage 2). Sauvegardée en dossier (cascade_meta.json).
                                </p>
                            ) : (
                                <p className="mt-3 text-xs text-muted-foreground">
                                    5 modèles entraînables ici : <strong>CNN</strong>, <strong>MLP</strong>, <strong>Baseline</strong>,
                                    <strong> Cascade hiérarchique</strong> et <strong>SOM</strong>.
                                </p>
                            )}
                        </div>

                        <FieldGroup title="Données">
                            <div className="grid gap-4 md:grid-cols-2">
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
                                <Field label="Moteur de calcul" hint="Le GPU (CuPy/CUDA) n'accélère QUE les modèles convolutifs (CNN, Cascade) — c'est là que le calcul est lourd. MLP, Baseline et SOM sont des modèles NumPy/Python from-scratch, exécutés sur CPU (pas de portage GPU).">
                                    <Select
                                        value={form.backend}
                                        disabled={["mlp", "baseline", "som"].includes(form.algorithm ?? "")}
                                        options={[
                                            { value: "numpy", label: "NumPy (CPU, sûr)" },
                                            { value: "gpu", label: "Fast GPU (CuPy/CUDA requis)" },
                                            { value: "python", label: "Python (CPU, lent)" },
                                            { value: "numba", label: "Legacy Numba/CUDA" },
                                        ]}
                                        onChange={(event) => setForm((prev) => ({ ...prev, backend: event.target.value as "python" | "numpy" | "numba" | "gpu" }))}
                                    />
                                    {["mlp", "baseline", "som"].includes(form.algorithm ?? "") ? (
                                        <p className="mt-1 text-[11px] text-muted-foreground">
                                            CPU uniquement (NumPy/Python from-scratch) — le moteur GPU ne s'applique pas à ce modèle.
                                        </p>
                                    ) : (
                                        <p className="mt-1 text-[11px] text-muted-foreground">
                                            « Fast GPU » exécute le CNN sur la carte (CuPy). « NumPy » = même réseau sur CPU.
                                        </p>
                                    )}
                                </Field>
                            </div>

                            {form.dataset === "pneumonia" && (
                                <div className="mt-4 rounded-lg border border-primary/30 bg-primary/5 p-4">
                                    <h3 className="mb-3 text-sm font-semibold uppercase tracking-wide text-primary">
                                        Paramètres pneumonia
                                    </h3>
                                    {selectedPrepared ? (
                                        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-md border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-900">
                                            <span className="min-w-0">
                                                🔒 Ces paramètres sont fixés par la préparation «&nbsp;{selectedPrepared.name}&nbsp;». Détache-la pour les modifier librement.
                                            </span>
                                            <Button
                                                type="button"
                                                variant="outline"
                                                size="sm"
                                                onClick={() => {
                                                    localStorage.removeItem(SELECTED_PREP_KEY);
                                                    setForm((prev) => ({ ...prev, prepared_dataset_id: null }));
                                                }}
                                            >
                                                Détacher
                                            </Button>
                                        </div>
                                    ) : null}
                                    <div className="grid gap-4 md:grid-cols-2">
                                        <Field label="Taille d'image (px)" hint="Taille cible des images carrées. 64 est le compromis vitesse/détail historique. Augmenter à 96 ou 128 capture plus de détails au prix d'un coût plus élevé.">
                                            <Input
                                                type="number"
                                                min={24}
                                                step={16}
                                                value={Number(selectedPrepared?.resize?.target_size ?? form.pneumonia_image_size)}
                                                disabled={selectedPrepared != null}
                                                onChange={(event) => setForm((prev) => ({ ...prev, pneumonia_image_size: Number(event.target.value) || 64 }))}
                                            />
                                        </Field>
                                        <Field label="Stratégie d'équilibrage" hint="Le jeu d'entraînement contient environ 74 % de PNEUMONIA. oversample duplique la classe minoritaire, undersample réduit la majoritaire, class_weight pondère la perte.">
                                            <Select
                                                value={selectedPrepared?.balance ?? form.pneumonia_balance}
                                                disabled={selectedPrepared != null}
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
                                                    checked={selectedPrepared ? selectedPrepared.mutations.some((mutation) => mutation.enabled) : form.pneumonia_augment}
                                                    disabled={selectedPrepared != null}
                                                    onChange={(event) => setForm((prev) => ({ ...prev, pneumonia_augment: event.target.checked }))}
                                                />
                                                Activée
                                            </label>
                                        </Field>
                                        <Field label="Classes / Classification" hint="Le mode 'Bactérie vs Virus' limite l'entraînement à la distinction des sous-types de pneumonie.">
                                            <Select
                                                value={selectedPrepared?.label_mode ?? form.pneumonia_label_mode}
                                                disabled={selectedPrepared != null}
                                                options={[
                                                    { value: "binary", label: "NORMAL vs PNEUMONIA" },
                                                    { value: "subtype", label: "BACTERIA vs VIRUS" },
                                                    { value: "trinary", label: "NORMAL vs VIRUS vs BACTÉRIE" },
                                                ]}
                                                onChange={(event) => setForm((prev) => ({ ...prev, pneumonia_label_mode: event.target.value as any }))}
                                            />
                                        </Field>
                                        <div className="md:col-span-2">
                                            <Field label="Préparation sauvegardée" hint="Seules les préparations dont les images ont été générées (bouton « Générer les images » de la page Données) apparaissent ici. Les presets de réglages seuls n'y figurent pas. Quand une préparation est choisie, elle fixe taille, classes, équilibrage et mutations.">
                                                <div className="flex items-center gap-2">
                                                    <Select
                                                        className="flex-1"
                                                        value={form.prepared_dataset_id ?? ""}
                                                        options={[
                                                            { value: "", label: "Aucune préparation" },
                                                            ...preparedDatasets.map((item) => ({ value: item.id, label: item.name })),
                                                        ]}
                                                        onChange={(event) => {
                                                            const value = event.target.value || null;
                                                            if (value) localStorage.setItem(SELECTED_PREP_KEY, value);
                                                            else localStorage.removeItem(SELECTED_PREP_KEY);
                                                            setForm((prev) => ({ ...prev, prepared_dataset_id: value }));
                                                        }}
                                                    />
                                                    <Button
                                                        type="button"
                                                        variant="outline"
                                                        size="sm"
                                                        onClick={() => void refreshPrepared()}
                                                        aria-label="Rafraîchir la liste des préparations"
                                                        title="Rafraîchir la liste"
                                                    >
                                                        <RefreshCw className="h-4 w-4" />
                                                    </Button>
                                                </div>
                                            </Field>
                                        </div>
                                    </div>
                                </div>
                            )}

                            {selectedPrepared ? <div className="mt-4"><PreparedDatasetSummary item={selectedPrepared} /></div> : null}
                        </FieldGroup>

                        <FieldGroup title="Hyperparamètres">
                            <div className="grid gap-4 md:grid-cols-2">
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
                                <Field label="Taille de batch (1 = SGD)" hint="Nombre d'images par mise à jour. Un batch plus grand stabilise le gradient.">
                                    <Input
                                        type="number"
                                        min={1}
                                        value={form.batch_size}
                                        onChange={(event) => setForm((prev) => ({ ...prev, batch_size: Math.max(1, Number(event.target.value) || 1) }))}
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
                            </div>
                        </FieldGroup>

                        <FieldGroup title="Avancé" defaultOpen={false}>
                            <div className="grid gap-4 md:grid-cols-2">
                                <Field label="Sauvegarde checkpoint tous les X époques" hint="Permet d'enregistrer le modèle à intervalles réguliers (ex: 5 = sauvegarde à la 5e, 10e, 15e époque). Laisse à 0 pour désactiver. Utile pour reprendre l'entraînement si ça plante.">
                                    <Input
                                        type="number"
                                        min={0}
                                        value={form.checkpoint_every}
                                        onChange={(event) => setForm((prev) => ({ ...prev, checkpoint_every: Number(event.target.value) || 0 }))}
                                    />
                                </Field>
                                {form.algorithm === "custom_cnn" && (
                                    <>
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
                                    </>
                                )}
                            </div>
                            <div className="mt-4 flex flex-col gap-2">
                                <label className="inline-flex items-center gap-2 text-sm text-muted-foreground">
                                    <input
                                        type="checkbox"
                                        checked={form.shuffle}
                                        onChange={(event) => setForm((prev) => ({ ...prev, shuffle: event.target.checked }))}
                                    />
                                    Mélanger à chaque époque
                                </label>
                                <label className="inline-flex items-center gap-2 text-sm text-muted-foreground">
                                    <input
                                        type="checkbox"
                                        checked={form.resume_from_disk}
                                        onChange={(event) => setForm((prev) => ({ ...prev, resume_from_disk: event.target.checked }))}
                                    />
                                    Reprendre depuis le checkpoint disque
                                </label>
                            </div>
                        </FieldGroup>

                        <FieldGroup title="Sauvegarde" defaultOpen={false}>
                            <ModelPathControls
                                modelPath={modelPath}
                                modelPathParts={modelPathParts}
                                checkpoints={checkpointItems}
                                onModelPathChange={onModelPathChange}
                            />
                        </FieldGroup>

                        <TrainingPresetPanel
                            presets={presets}
                            presetName={presetName}
                            onPresetNameChange={setPresetName}
                            onSave={() => void handleSavePreset()}
                            onLoad={handleLoadPreset}
                            onRename={(preset) => void handleRenamePreset(preset)}
                            onDelete={(id) => void handleDeletePreset(id)}
                        />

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
                        </div>

                        {error ? (
                            <div className="rounded-md border border-rose-300 bg-rose-100 px-3 py-2 text-sm text-rose-800">
                                {error}
                            </div>
                        ) : null}

                        <div className="flex items-center gap-2 text-xs text-muted-foreground">
                            <Save className="h-3.5 w-3.5 shrink-0" />
                            <span className="min-w-0 break-all">
                                Checkpoints sauvegardés dans <code>{modelPath}.json</code> et <code>{modelPath}_session.json</code>
                            </span>
                        </div>
                    </CardContent>
                </Card>
            </div>

            {/* ── RIGHT: Live monitor ───────────────────────────────── */}
            <div className="space-y-4">
                <Card>
                    <CardHeader>
                        <div className="flex flex-wrap items-center justify-between gap-2">
                            <CardTitle className="flex items-center gap-2">
                                <SquareTerminal className="h-4 w-4" />
                                Suivi en direct
                            </CardTitle>
                            <StatusPill status={monitorStatus} />
                        </div>
                        <CardDescription>{state.message}</CardDescription>
                    </CardHeader>
                    <CardContent className="space-y-6">
                        <div className="space-y-3 rounded-md border border-border p-4">
                            <div className="flex flex-wrap items-center gap-2">
                                <Badge variant={statusBadgeVariant}>{trainingStatusLabel(state.status)}</Badge>
                                <span className="text-sm text-muted-foreground">{state.message}</span>
                            </div>
                            <Progress value={state.progress_pct} />
                            <div className="grid gap-2 text-sm text-muted-foreground sm:grid-cols-2 lg:grid-cols-4">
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
                    </CardContent>
                </Card>

                <TrainingResultsPanel
                    results={results}
                    onRefresh={() => void refreshResults()}
                    onDelete={(id) => void handleDeleteResult(id)}
                />
            </div>
        </div>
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

// Native <details> collapsible — zero extra state, fully accessible.
function FieldGroup({ title, children, defaultOpen = true }: { title: string; children: ReactNode; defaultOpen?: boolean }) {
    return (
        <details open={defaultOpen} className="group rounded-lg border border-border">
            <summary className="flex cursor-pointer select-none items-center justify-between gap-2 rounded-lg px-4 py-3 text-sm font-semibold hover:bg-muted/50">
                {title}
                <ChevronDown className="h-4 w-4 text-muted-foreground transition-transform group-open:rotate-180" />
            </summary>
            <div className="border-t border-border p-4">{children}</div>
        </details>
    );
}

function PreparedDatasetSummary({ item }: { item: PreparedDataset }) {
    const mutations = item.mutations.filter((mutation) => mutation.enabled).map((mutation) => mutation.label);
    return (
        <div className="rounded-md border border-primary/30 bg-primary/5 p-3 text-sm">
            <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="font-medium">Préparation active : {item.name}</p>
                <Badge variant="secondary">{item.status ?? "ready"}</Badge>
            </div>
            <p className="mt-1 text-muted-foreground">
                Taille {String(item.resize.target_size ?? "-")}px · Mode {item.label_mode} · équilibre {item.balance} · mutations {mutations.length ? mutations.join(", ") : "aucune"}
            </p>
            {item.process_stats ? (
                <p className="mt-1 text-muted-foreground">
                    Images traitees : {item.process_stats.processed_images ?? 0} originales + {item.process_stats.augmented_images ?? 0} augmentees
                </p>
            ) : null}
            {item.dataset_path ? <p className="mt-1 font-mono text-xs text-muted-foreground">{item.dataset_path}</p> : null}
        </div>
    );
}

function TrainingPresetPanel({
    presets,
    presetName,
    onPresetNameChange,
    onSave,
    onLoad,
    onRename,
    onDelete,
}: {
    presets: TrainingPreset[];
    presetName: string;
    onPresetNameChange: (name: string) => void;
    onSave: () => void;
    onLoad: (preset: TrainingPreset) => void;
    onRename: (preset: TrainingPreset) => void;
    onDelete: (id: string) => void;
}) {
    return (
        <div className="grid gap-3 rounded-md border border-border p-4">
            <div className="flex flex-wrap items-end gap-2">
                <Field label="Preset de réglages" hint="Sauvegarde les paramètres du formulaire séparément du modèle entraîné. Utile pour relancer plusieurs architectures avec la même configuration.">
                    <Input value={presetName} onChange={(event) => onPresetNameChange(event.target.value)} />
                </Field>
                <Button type="button" variant="secondary" onClick={onSave}>
                    <Save className="h-4 w-4" />
                    Sauvegarder le preset
                </Button>
            </div>
            {presets.length > 0 ? (
                <div className="grid gap-2 md:grid-cols-2">
                    {presets.map((preset) => (
                        <div key={preset.id} className="flex items-center justify-between gap-2 rounded-md border border-border px-3 py-2">
                            <button type="button" className="min-w-0 text-left" onClick={() => onLoad(preset)}>
                                <p className="truncate text-sm font-medium">{preset.name}</p>
                                <p className="truncate font-mono text-xs text-muted-foreground">{preset.settings.algorithm ?? "custom_cnn"} · {preset.settings.backend ?? "-"}</p>
                            </button>
                            <div className="flex shrink-0 gap-2">
                                <Button type="button" variant="outline" size="sm" onClick={() => onRename(preset)} aria-label="Renommer">
                                    <Pencil className="h-4 w-4" />
                                </Button>
                                <Button type="button" variant="outline" size="sm" onClick={() => onDelete(preset.id)} aria-label="Supprimer">
                                    <Trash2 className="h-4 w-4" />
                                </Button>
                            </div>
                        </div>
                    ))}
                </div>
            ) : null}
        </div>
    );
}

function TrainingResultsPanel({
    results,
    onRefresh,
    onDelete,
}: {
    results: TrainingResult[];
    onRefresh: () => void;
    onDelete: (id: string) => void;
}) {
    return (
        <div className="grid gap-3 rounded-md border border-border bg-card p-4 shadow-card">
            <div className="flex items-center justify-between gap-2">
                <h4 className="text-sm font-medium">Resultats comparables</h4>
                <Button type="button" variant="secondary" size="sm" onClick={onRefresh}>
                    Actualiser
                </Button>
            </div>
            {results.length === 0 ? (
                <p className="text-sm text-muted-foreground">Aucun resultat enregistre pour le moment.</p>
            ) : (
                <div className="overflow-x-auto">
                    <table className="w-full min-w-[900px] text-left text-sm">
                        <thead className="text-xs uppercase text-muted-foreground">
                            <tr>
                                <th className="px-2 py-2">Architecture</th>
                                <th className="px-2 py-2">Backend</th>
                                <th className="px-2 py-2">Image</th>
                                <th className="px-2 py-2">Epochs</th>
                                <th className="px-2 py-2">Best acc</th>
                                <th className="px-2 py-2">Loss</th>
                                <th className="px-2 py-2">Modele</th>
                                <th className="px-2 py-2">Artefacts</th>
                                <th className="px-2 py-2" />
                            </tr>
                        </thead>
                        <tbody>
                            {results.map((result) => (
                                <tr key={result.id} className="border-t border-border">
                                    <td className="px-2 py-2 font-medium">{result.algorithm}</td>
                                    <td className="px-2 py-2">{result.backend ?? "-"}</td>
                                    <td className="px-2 py-2">{result.image_size ? `${result.image_size}px` : "-"}</td>
                                    <td className="px-2 py-2">{result.epochs ?? "-"}</td>
                                    <td className="px-2 py-2">{result.best_accuracy != null ? `${(result.best_accuracy * 100).toFixed(2)}%` : "-"}</td>
                                    <td className="px-2 py-2">{result.final_loss != null ? result.final_loss.toFixed(4) : "-"}</td>
                                    <td className="max-w-[220px] truncate px-2 py-2 font-mono text-xs text-muted-foreground">{result.save_path ?? "-"}</td>
                                    <td className="max-w-[260px] px-2 py-2 font-mono text-xs text-muted-foreground">
                                        <p className="truncate">stats: {result.stats_path ?? result.artifacts?.stats ?? "-"}</p>
                                        <p className="truncate">courbe: {result.curve_path ?? result.artifacts?.curves ?? "-"}</p>
                                    </td>
                                    <td className="px-2 py-2 text-right">
                                        <Button type="button" variant="outline" size="sm" onClick={() => onDelete(result.id)}>
                                            <Trash2 className="h-4 w-4" />
                                        </Button>
                                    </td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>
            )}
        </div>
    );
}

function ModelPathControls({
    modelPath,
    modelPathParts,
    checkpoints,
    onModelPathChange,
}: {
    modelPath: string;
    modelPathParts: { dir: string; name: string };
    checkpoints: string[];
    onModelPathChange: (path: string) => void;
}) {
    const updatePath = (dir: string, name: string) => {
        const cleanDir = dir.replace(/[\\/]+$/, "");
        const cleanName = name.replace(/\.json$/, "");
        onModelPathChange(cleanDir ? `${cleanDir}/${cleanName}` : cleanName);
    };

    return (
        <div className="grid gap-3">
            <div className="grid gap-3 md:grid-cols-2">
                <Field label="Checkpoint existant" hint="Charge ou reprend un modèle déjà sauvegardé. La sélection remplit automatiquement le chemin actif.">
                    <Select
                        value={`${modelPath}.json`}
                        options={[
                            { value: `${modelPath}.json`, label: "Modèle actif" },
                            ...checkpoints.map((path) => ({ value: path, label: path })),
                        ]}
                        onChange={(event) => onModelPathChange(event.target.value.replace(/\.json$/, ""))}
                    />
                </Field>
                <Field label="Dossier de sauvegarde" hint="Dossier où écrire le checkpoint final et la session associée.">
                    <Input
                        value={modelPathParts.dir}
                        onChange={(event) => updatePath(event.target.value, modelPathParts.name)}
                        placeholder="checkpoints/cnn"
                    />
                </Field>
                <Field label="Nom du modèle" hint="Nom de fichier sans extension .json.">
                    <Input
                        value={modelPathParts.name}
                        onChange={(event) => updatePath(modelPathParts.dir, event.target.value)}
                        placeholder="cnn_pneumonia_v1"
                    />
                </Field>
            </div>
            <p className="truncate font-mono text-xs text-muted-foreground">Chemin actif : {modelPath}.json</p>
        </div>
    );
}

function splitModelPath(path: string) {
    const normalized = path.replace(/\\/g, "/").replace(/\.json$/, "");
    const parts = normalized.split("/");
    const name = parts.pop() || "";
    return { dir: parts.join("/"), name };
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
