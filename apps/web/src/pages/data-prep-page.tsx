import { useCallback, useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";
import { Database, HelpCircle, Layers3, Pencil, RefreshCw, Save, Trash2 } from "lucide-react";

import { Button } from "@/shared/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/shared/ui/card";
import { Input } from "@/shared/ui/input";
import { Label } from "@/shared/ui/label";
import { Progress } from "@/shared/ui/progress";
import { Select } from "@/shared/ui/select";
import type { DataPreparationPreset, DatasetInspection, ModelBlueprint, MutationOption, PreparationProgress, PreparedDataset } from "@/shared/lib/types";
import {
    createPreparedDataset,
    deletePreparationPreset,
    deletePreparedDataset,
    getModelBlueprint,
    getMutationOptions,
    getPreparationProgress,
    getPreparationPresets,
    getPreparedDatasets,
    inspectPneumoniaDataset,
    renamePreparationPreset,
    renamePreparedDataset,
    savePreparationPreset,
} from "@/features/data/lib/data-api";

const SELECTED_PREP_KEY = "pneumonia-lab:selected-prepared-dataset";

export function DataPrepPage() {
    const [inspection, setInspection] = useState<DatasetInspection | null>(null);
    const [mutations, setMutations] = useState<MutationOption[]>([]);
    const [prepPresets, setPrepPresets] = useState<DataPreparationPreset[]>([]);
    const [prepared, setPrepared] = useState<PreparedDataset[]>([]);
    const [selectedId, setSelectedId] = useState(() => localStorage.getItem(SELECTED_PREP_KEY) ?? "");
    const [name, setName] = useState("Préparation streaming");
    const [targetSize, setTargetSize] = useState(64);
    const [squareCrop, setSquareCrop] = useState(false);
    const [resizeMode, setResizeMode] = useState("contain_pad");
    const [upscale, setUpscale] = useState("bilinear");
    const [downscale, setDownscale] = useState("bilinear");
    const [balance, setBalance] = useState<PreparedDataset["balance"]>("none");
    const [labelMode, setLabelMode] = useState<"binary" | "subtype" | "trinary">("binary");
    const [classTargets, setClassTargets] = useState<Record<string, string>>({});
    const [blueprints, setBlueprints] = useState<ModelBlueprint[]>([]);
    const [error, setError] = useState<string | null>(null);
    const [prepMessage, setPrepMessage] = useState<string | null>(null);
    const [prepProgress, setPrepProgress] = useState<PreparationProgress | null>(null);
    const [processing, setProcessing] = useState(false);
    // Id of the preset currently loaded into the form. Set when a preset is
    // loaded; null when composing a fresh one (or after the Nom is edited).
    // Passed on save so editing updates in place instead of minting a new id.
    const [editingPresetId, setEditingPresetId] = useState<string | null>(null);

    const selected = useMemo(() => prepared.find((item) => item.id === selectedId) ?? null, [prepared, selectedId]);
    const currentPayload = useCallback(() => ({
        name,
        resize: {
            target_size: targetSize,
            square_crop: squareCrop,
            mode: resizeMode,
            upscale_interpolation: upscale,
            downscale_interpolation: downscale,
        },
        mutations,
        class_targets: Object.fromEntries(
            Object.entries(classTargets)
                .filter(([, value]) => value !== "")
                .map(([key, value]) => [key, Number(value)]),
        ),
        balance,
        label_mode: labelMode,
        seed: 42,
    }), [balance, classTargets, downscale, mutations, labelMode, name, resizeMode, squareCrop, targetSize, upscale]);

    const targetClassNames = ["NORMAL", "VIRUS", "BACTERIA"];

    const refresh = useCallback(async () => {
        setError(null);
        try {
            const [statsResult, mutationResult, presetResult, preparedResult] = await Promise.allSettled([
                inspectPneumoniaDataset(),
                getMutationOptions(),
                getPreparationPresets(),
                getPreparedDatasets(),
            ]);

            if (statsResult.status === "fulfilled") {
                setInspection(statsResult.value);
            } else {
                setInspection(null);
                // Extract error message if it's from our API fetch wrapper
                const msg = statsResult.reason instanceof Error ? statsResult.reason.message : String(statsResult.reason);
                setError(msg);
            }

            if (mutationResult.status === "fulfilled") {
                setMutations((current) => current.length ? current : mutationResult.value.items);
            }

            if (presetResult.status === "fulfilled") {
                setPrepPresets(presetResult.value.items);
            }

            if (preparedResult.status === "fulfilled") {
                setPrepared(preparedResult.value.items);
            }
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Impossible de charger les données.");
        }
    }, []);

    useEffect(() => {
        void refresh();
    }, [refresh]);

    useEffect(() => {
        Promise.all(["baseline", "mlp", "cnn", "som"].map((algo) => getModelBlueprint(algo, targetSize, labelMode)))
            .then(setBlueprints)
            .catch(() => setBlueprints([]));
    }, [targetSize, labelMode]);

    useEffect(() => {
        if (!processing) return;
        const timer = window.setInterval(() => {
            getPreparationProgress()
                .then(setPrepProgress)
                .catch(() => undefined);
        }, 500);
        return () => window.clearInterval(timer);
    }, [processing]);

    const selectPrepared = (id: string) => {
        setSelectedId(id);
        localStorage.setItem(SELECTED_PREP_KEY, id);
    };

    const savePrepared = async () => {
        setError(null);
        setProcessing(true);
        setPrepProgress({ status: "running", processed: 0, target: 0, percent: 0, message: "Preparation en cours..." });
        try {
            const response = await createPreparedDataset(currentPayload());
            const next = [response.item, ...prepared.filter((item) => item.id !== response.item.id)];
            setPrepared(next);
            selectPrepared(response.item.id);
            setPrepMessage(`Preparation sauvegardee : ${response.item.dataset_path ?? response.item.artifact_path ?? response.item.id}`);
            setPrepProgress(await getPreparationProgress());
            setProcessing(false);
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Impossible de sauvegarder la préparation.");
            setPrepProgress((prev) => prev ? { ...prev, status: "error", message: "Preparation echouee." } : null);
            setProcessing(false);
        }
    };

    const savePreset = async () => {
        setError(null);
        try {
            const response = await savePreparationPreset(currentPayload(), editingPresetId);
            setPrepPresets((items) => [response.item, ...items.filter((item) => item.id !== response.item.id)]);
            setEditingPresetId(response.item.id);
            setPrepMessage(editingPresetId ? `Preset mis à jour : ${response.item.name}` : "Preset de reglages sauvegarde.");
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Impossible de sauvegarder le preset.");
        }
    };

    // Reset the form to compose a brand-new preset (next save creates a new id).
    const newPreset = () => {
        setEditingPresetId(null);
        setName("Préparation streaming");
        setPrepMessage("Nouveau preset : la prochaine sauvegarde créera une entrée.");
    };

    const loadPreset = (preset: DataPreparationPreset) => {
        setEditingPresetId(preset.id);
        setName(preset.name);
        setTargetSize(Number(preset.resize.target_size ?? 64));
        setSquareCrop(Boolean(preset.resize.square_crop));
        setResizeMode(String(preset.resize.mode ?? "contain_pad"));
        setUpscale(String(preset.resize.upscale_interpolation ?? "bilinear"));
        setDownscale(String(preset.resize.downscale_interpolation ?? "bilinear"));
        setBalance(preset.balance);
        setLabelMode(preset.label_mode);
        setMutations((current) => current.map((mutation) => {
            const found = preset.mutations.find((m) => m.id === mutation.id);
            return found ? found : { ...mutation, enabled: false };
        }));
        setClassTargets(
            Object.fromEntries(
                Object.entries(preset.class_targets ?? {}).map(([key, value]) => [key, String(value)]),
            ),
        );
        setPrepMessage(`Preset charge : ${preset.name}`);
    };

    const renamePreset = async (preset: DataPreparationPreset) => {
        const nextName = window.prompt("Nouveau nom du preset", preset.name)?.trim();
        if (!nextName || nextName === preset.name) return;
        setError(null);
        try {
            const response = await renamePreparationPreset(preset.id, nextName);
            setPrepPresets((items) => items.map((item) => item.id === preset.id ? response.item : item));
            if (name === preset.name) setName(nextName);
            setPrepMessage("Preset renomme.");
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Impossible de renommer le preset.");
        }
    };

    const removePreset = async (id: string) => {
        setError(null);
        try {
            await deletePreparationPreset(id);
            setPrepPresets((items) => items.filter((item) => item.id !== id));
            if (editingPresetId === id) setEditingPresetId(null);
            setPrepMessage("Preset supprime.");
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Impossible de supprimer le preset.");
        }
    };

    const removePrepared = async (id: string) => {
        setError(null);
        try {
            await deletePreparedDataset(id);
            setPrepared((items) => items.filter((item) => item.id !== id));
            if (selectedId === id) selectPrepared("");
            setPrepMessage("Preparation supprimee.");
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Impossible de supprimer la préparation.");
        }
    };

    const renamePrepared = async (item: PreparedDataset) => {
        const nextName = window.prompt("Nouveau nom de la preparation", item.name)?.trim();
        if (!nextName || nextName === item.name) return;
        setError(null);
        try {
            const response = await renamePreparedDataset(item.id, nextName);
            setPrepared((items) => items.map((current) => current.id === item.id ? response.item : current));
            setPrepMessage("Preparation renommee.");
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Impossible de renommer la preparation.");
        }
    };

    const toggleMutation = (id: string) => {
        setMutations((items) => items.map((item) => item.id === id ? { ...item, enabled: !item.enabled } : item));
    };

    const updateMutationParam = (id: string, paramKey: string, value: number) => {
        setMutations((items) => items.map((item) =>
            item.id === id
                ? { ...item, params: { ...item.params, [paramKey]: value } }
                : item
        ));
    };

    const setClassTarget = (className: string, value: string) => {
        setClassTargets((current) => ({
            ...current,
            [className]: value === "" ? "" : String(Math.max(0, Number(value) || 0)),
        }));
    };

    return (
        <div className="grid gap-6">
            <Card>
                <CardHeader>
                    <CardTitle className="flex items-center gap-2"><Database className="h-4 w-4" /> Données et transformations</CardTitle>
                    <CardDescription>Inspecte le dataset brut, compose une préparation reproductible, puis sélectionne-la pour les entraînements.</CardDescription>
                </CardHeader>
                <CardContent className="grid gap-4">
                    <div className="flex flex-wrap items-center gap-2">
                        <Button onClick={() => void refresh()} variant="secondary"><RefreshCw className="h-4 w-4" /> Rafraîchir</Button>
                        {selected ? <span className="text-sm text-muted-foreground">Préparation active : <strong>{selected.name}</strong></span> : null}
                    </div>
                    {error ? <div className="rounded-md border border-rose-300 bg-rose-100 px-3 py-2 text-sm text-rose-800">{error}</div> : null}
                    {inspection ? <StatsGrid inspection={inspection} /> : <p className="text-sm text-muted-foreground">Chargement des statistiques...</p>}
                </CardContent>
            </Card>

            <section className="grid gap-6 xl:grid-cols-[1.2fr_0.8fr]">
                <Card>
                    <CardHeader>
                        <CardTitle>Pipeline de préparation</CardTitle>
                        <CardDescription>Le redimensionnement est séparé des mutations ; les mutations s'appliquent seulement à l'entraînement.</CardDescription>
                    </CardHeader>
                    <CardContent className="grid gap-5">
                        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
                            <Field label="Nom" hint="Nom donne a cette preparation pour la retrouver dans la liste et dans la page Entrainement. Modifier le nom d'un preset chargé en crée un nouveau."><Input value={name} onChange={(event) => { setName(event.target.value); setEditingPresetId(null); }} /></Field>
                            <Field label="Taille cible" hint="Dimension finale commune des images apres redimensionnement. Exemple : 64 signifie 64 x 64 pixels pour toutes les radios. Plus grand garde plus de details, mais coute plus de memoire et de temps."><Input type="number" min={24} value={targetSize} onChange={(event) => setTargetSize(Number(event.target.value) || 64)} /></Field>
                            <Field label="Ratio 1:1" hint="Si active, chaque image est d'abord transformee en carre en coupant au centre la hauteur ou la largeur la plus grande. Cette etape arrive avant le resize et avant les mutations.">
                                <label className="flex h-10 items-center gap-2 rounded-md border border-input bg-background px-3 text-sm">
                                    <input type="checkbox" checked={squareCrop} onChange={(event) => setSquareCrop(event.target.checked)} />
                                    Crop carre avant resize
                                </label>
                            </Field>
                            <Field label="Mode resize" hint="Choisit comment adapter une radio qui n'a pas le meme ratio que la taille cible : conserver le ratio avec padding, couper au centre, ou etirer l'image.">
                                <Select value={resizeMode} onChange={(event) => setResizeMode(event.target.value)} options={[
                                    { value: "contain_pad", label: "Contain + padding" },
                                    { value: "crop_center", label: "Crop centré" },
                                    { value: "stretch", label: "Étirement" },
                                ]} />
                            </Field>
                            <Field label="Classes" hint="Nombre de sorties du modele. 2 classes separe NORMAL et PNEUMONIA. 3 classes separe NORMAL, VIRUS et BACTERIA quand les noms de fichiers permettent ce sous-typage.">
                                <Select value={labelMode} onChange={(event) => setLabelMode(event.target.value as any)} options={[
                                    { value: "binary", label: "NORMAL vs PNEUMONIA" },
                                    { value: "subtype", label: "VIRUS vs BACTERIA" },
                                    { value: "trinary", label: "NORMAL vs VIRUS vs BACTÉRIE" },
                                ]} />
                            </Field>
                            <Field label="Upscaling" hint="Methode utilisee quand une image source est plus petite que la taille cible et doit etre agrandie. Bilinear est un compromis stable ; Lanczos peut etre plus net.">
                                <Select value={upscale} onChange={(event) => setUpscale(event.target.value)} options={interpolationOptions()} />
                            </Field>
                            <Field label="Downscaling" hint="Methode utilisee quand une image source est plus grande que la taille cible et doit etre reduite. Lanczos preserve souvent mieux les details fins ; bilinear est plus rapide.">
                                <Select value={downscale} onChange={(event) => setDownscale(event.target.value)} options={interpolationOptions()} />
                            </Field>
                            <Field label="Équilibrage" hint="Strategie pour limiter le desequilibre entre classes. Oversample duplique la classe minoritaire, undersample reduit la majoritaire, class_weight garde les images mais pondere l'erreur.">
                                <Select value={balance} onChange={(event) => setBalance(event.target.value as PreparedDataset["balance"])} options={[
                                    { value: "none", label: "Aucun" },
                                    { value: "oversample", label: "Oversample" },
                                    { value: "undersample", label: "Undersample" },
                                    { value: "class_weight", label: "Poids de classe" },
                                ]} />
                            </Field>
                        </div>

                        <div className="grid gap-2">
                            <InlineLabel label="Mutations disponibles" hint="Transformations aleatoires appliquees uniquement aux images d'entrainement pour rendre le modele plus robuste. Elles ne doivent pas etre appliquees au test ni a la validation." />
                            <div className="grid gap-2 md:grid-cols-2">
                                {mutations.map((mutation) => (
                                    <div
                                        key={mutation.id}
                                        className={`rounded-md border px-3 py-2 text-left transition-colors ${mutation.enabled ? "border-primary bg-primary/10" : "border-border bg-background"}`}
                                    >
                                        <div className="flex items-center gap-2 cursor-pointer" onClick={() => toggleMutation(mutation.id)}>
                                            <input type="checkbox" checked={mutation.enabled} readOnly className="h-4 w-4 cursor-pointer" />
                                            <span className="flex items-center gap-1 text-sm font-medium">
                                                {mutation.label}
                                                <Hint text={mutationHint(mutation.id)} />
                                            </span>
                                        </div>
                                        {mutation.enabled && (
                                            <div className="mt-3 grid grid-cols-2 gap-2">
                                                {Object.entries(mutation.params).map(([key, value]) => (
                                                    <div key={key} className="flex flex-col gap-1">
                                                        <label className="text-xs text-muted-foreground capitalize">{key}</label>
                                                        <Input
                                                            type="number"
                                                            step={["p", "min", "max"].includes(key) ? 0.05 : 1}
                                                            value={value as number}
                                                            onChange={(e) => updateMutationParam(mutation.id, key, parseFloat(e.target.value) || 0)}
                                                            className="h-8 text-sm"
                                                        />
                                                    </div>
                                                ))}
                                            </div>
                                        )}
                                    </div>
                                ))}
                            </div>
                        </div>

                        <div className="grid gap-2">
                            <InlineLabel label="Cibles train par classe" hint="Optionnel. Vide = conserver la classe telle quelle. Les cibles VIRUS et BACTERIA pilotent separement les radios pneumonia, meme si la preparation finale reste en 2 classes NORMAL/PNEUMONIA." />
                            <div className="grid gap-3 md:grid-cols-3">
                                {targetClassNames.map((className) => (
                                    <Field
                                        key={className}
                                        label={className}
                                        hint={`Nombre final voulu dans train pour ${className}. Actuel : ${inspection?.by_split_subtype?.train?.[className] ?? inspection?.by_split_class?.train?.[className] ?? 0}.`}
                                    >
                                        <Input
                                            type="number"
                                            min={0}
                                            placeholder="vide = inchangé"
                                            value={classTargets[className] ?? ""}
                                            onChange={(event) => setClassTarget(className, event.target.value)}
                                        />
                                    </Field>
                                ))}
                            </div>
                        </div>

                        <div className="flex flex-wrap items-center gap-3">
                            <Button onClick={() => void savePreset()} variant="secondary">
                                <Save className="h-4 w-4" />
                                {editingPresetId ? "Mettre à jour le preset" : "Sauvegarder le preset"}
                            </Button>
                            {editingPresetId ? (
                                <Button onClick={newPreset} variant="outline">Nouveau preset</Button>
                            ) : null}
                            <Button onClick={() => void savePrepared()} disabled={processing}><Save className="h-4 w-4" /> Generer les images et selectionner</Button>
                            {prepMessage ? <span className="text-sm text-muted-foreground">{prepMessage}</span> : null}
                        </div>
                        <p className="text-xs text-muted-foreground">
                            « Sauvegarder le preset » n'enregistre que les réglages (réutilisables, sans images).
                            Seul « Générer les images » crée une préparation sélectionnable dans la page Entraînement.
                        </p>
                        {prepProgress ? (
                            <div className="grid gap-2 rounded-md border border-border p-3">
                                <div className="flex flex-wrap items-center justify-between gap-2 text-sm">
                                    <span className="text-muted-foreground">{prepProgress.message}</span>
                                    <span className="font-mono">
                                        {prepProgress.processed}/{prepProgress.target || "?"} images
                                    </span>
                                </div>
                                <Progress value={prepProgress.percent} />
                                {prepProgress.current_path ? (
                                    <p className="truncate font-mono text-xs text-muted-foreground">{prepProgress.current_path}</p>
                                ) : null}
                            </div>
                        ) : null}
                    </CardContent>
                </Card>

                <Card>
                    <CardHeader>
                        <CardTitle>Presets de reglages</CardTitle>
                        <CardDescription>Configurations sauvegardees sans images generees.</CardDescription>
                    </CardHeader>
                    <CardContent className="grid gap-2">
                        {prepPresets.length === 0 ? <p className="text-sm text-muted-foreground">Aucun preset sauvegarde.</p> : prepPresets.map((preset) => (
                            <div key={preset.id} className={`rounded-md border p-3 ${preset.id === editingPresetId ? "border-primary bg-primary/10" : "border-border"}`}>
                                <div className="flex items-start justify-between gap-2">
                                    <button type="button" className="min-w-0 text-left" onClick={() => loadPreset(preset)}>
                                        <p className="truncate text-sm font-medium">{preset.name}</p>
                                        <p className="font-mono text-xs text-muted-foreground">
                                            {preset.id} · {String(preset.resize.target_size ?? "-")}px · {preset.resize.square_crop ? "crop 1:1 · " : ""}{preset.balance}
                                        </p>
                                        <p className="text-xs text-muted-foreground">
                                            {preset.mutations.filter((mutation) => mutation.enabled).length} mutations actives
                                        </p>
                                        {preset.class_targets && Object.keys(preset.class_targets).length ? (
                                            <p className="text-xs text-muted-foreground">
                                                cibles {Object.entries(preset.class_targets).map(([key, value]) => `${key}:${value}`).join(", ")}
                                            </p>
                                        ) : null}
                                    </button>
                                    <div className="flex shrink-0 gap-2">
                                        <Button variant="outline" size="sm" onClick={() => void renamePreset(preset)} aria-label="Renommer le preset">
                                            <Pencil className="h-4 w-4" />
                                        </Button>
                                        <Button variant="outline" size="sm" onClick={() => void removePreset(preset.id)} aria-label="Supprimer le preset">
                                            <Trash2 className="h-4 w-4" />
                                        </Button>
                                    </div>
                                </div>
                            </div>
                        ))}
                    </CardContent>
                </Card>

                <Card>
                    <CardHeader>
                        <CardTitle>Images preparees</CardTitle>
                        <CardDescription>Datasets deja generes sur disque et selectionnables pour l'entrainement.</CardDescription>
                    </CardHeader>
                    <CardContent className="grid gap-2">
                        {prepared.length === 0 ? <p className="text-sm text-muted-foreground">Aucune image preparee.</p> : prepared.map((item) => (
                            <div key={item.id} className={`rounded-md border p-3 ${item.id === selectedId ? "border-primary bg-primary/10" : "border-border"}`}>
                                <div className="flex items-start justify-between gap-2">
                                    <button type="button" className="text-left" onClick={() => selectPrepared(item.id)}>
                                        <p className="text-sm font-medium">{item.name}</p>
                                        {item.dataset_path ? <p className="font-mono text-[11px] text-muted-foreground">{item.dataset_path}</p> : null}
                                        {item.process_stats ? <p className="text-xs text-muted-foreground">{item.process_stats.total_output_images ?? 0} images traitees</p> : null}
                                        {item.process_stats?.subtype_counts?.train ? (
                                            <p className="text-xs text-muted-foreground">
                                                train {["NORMAL", "VIRUS", "BACTERIA"].map((key) => `${key}:${item.process_stats?.subtype_counts?.train?.[key] ?? 0}`).join(", ")}
                                            </p>
                                        ) : null}
                                        {item.class_targets && Object.keys(item.class_targets).length ? (
                                            <p className="text-xs text-muted-foreground">
                                                cibles {Object.entries(item.class_targets).map(([key, value]) => `${key}:${value}`).join(", ")}
                                            </p>
                                        ) : null}
                                        <p className="font-mono text-xs text-muted-foreground">
                                            {item.id} · {String(item.resize.target_size ?? "-")}px · {item.resize.square_crop ? "crop 1:1 · " : ""}{item.balance}
                                        </p>
                                    </button>
                                    <div className="flex shrink-0 gap-2">
                                        <Button variant="outline" size="sm" onClick={() => void renamePrepared(item)} aria-label="Renommer">
                                            <Pencil className="h-4 w-4" />
                                        </Button>
                                        <Button variant="outline" size="sm" onClick={() => void removePrepared(item.id)} aria-label="Supprimer">
                                            <Trash2 className="h-4 w-4" />
                                        </Button>
                                    </div>
                                </div>
                            </div>
                        ))}
                    </CardContent>
                </Card>
            </section>

            <Card>
                <CardHeader>
                    <CardTitle className="flex items-center gap-2"><Layers3 className="h-4 w-4" /> Représentation des algorithmes</CardTitle>
                    <CardDescription>Vue simple des types de couches, tailles d'entrée et sorties avant entraînement.</CardDescription>
                </CardHeader>
                <CardContent className="grid gap-3 lg:grid-cols-4">
                    {blueprints.map((bp) => <BlueprintCard key={bp.algorithm} blueprint={bp} />)}
                </CardContent>
            </Card>
        </div>
    );
}

function StatsGrid({ inspection }: { inspection: DatasetInspection }) {
    return (
        <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
            <Stat label="Images" value={inspection.total_images} />
            <Stat label="Racine" value={inspection.root} />
            <Stat label="Résolution moyenne" value={`${inspection.width.mean ?? "-"} x ${inspection.height.mean ?? "-"}`} />
            <Stat label="Illisibles" value={inspection.unreadable.length} />
            <Stat label="Splits" value={Object.entries(inspection.by_split).map(([k, v]) => `${k}:${v}`).join(" · ")} />
            <Stat label="Classes" value={Object.entries(inspection.by_class).map(([k, v]) => `${k}:${v}`).join(" · ")} />
            <Stat label="Sous-types pneumonia" value={["VIRUS", "BACTERIA", "UNKNOWN"].map((key) => `${key}:${inspection.by_subtype?.[key] ?? 0}`).join(" · ")} />
            <Stat label="Train sous-types" value={["NORMAL", "VIRUS", "BACTERIA"].map((key) => `${key}:${inspection.by_split_subtype?.train?.[key] ?? 0}`).join(" · ")} />
            <Stat label="Val sous-types" value={["NORMAL", "VIRUS", "BACTERIA"].map((key) => `${key}:${inspection.by_split_subtype?.val?.[key] ?? 0}`).join(" · ")} />
            <Stat label="Test sous-types" value={["NORMAL", "VIRUS", "BACTERIA"].map((key) => `${key}:${inspection.by_split_subtype?.test?.[key] ?? 0}`).join(" · ")} />
            <Stat label="Modes" value={Object.entries(inspection.modes).map(([k, v]) => `${k}:${v}`).join(" · ") || "-"} />
            <Stat label="Résolutions fréquentes" value={inspection.common_resolutions.slice(0, 3).map((r) => `${r.resolution} (${r.count})`).join(" · ") || "-"} />
        </div>
    );
}

function Stat({ label, value }: { label: string; value: string | number }) {
    return (
        <div className="rounded-md border border-border p-3">
            <p className="text-xs text-muted-foreground">{label}</p>
            <p className="mt-1 break-words text-sm font-medium">{value}</p>
        </div>
    );
}

function Field({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
    return <div className="grid gap-1.5"><InlineLabel label={label} hint={hint} />{children}</div>;
}

function InlineLabel({ label, hint }: { label: string; hint?: string }) {
    return (
        <div className="flex items-center gap-1">
            <Label>{label}</Label>
            {hint ? <Hint text={hint} /> : null}
        </div>
    );
}

function Hint({ text }: { text: string }) {
    return (
        <span className="group relative inline-flex">
            <span
                tabIndex={0}
                className="inline-flex h-4 w-4 items-center justify-center rounded-full text-muted-foreground transition-colors hover:text-foreground focus:text-foreground focus:outline-none"
                aria-label="Explication"
            >
                <HelpCircle className="h-3.5 w-3.5" />
            </span>
            <span className="pointer-events-none absolute bottom-full left-1/2 z-50 mb-2 hidden w-72 -translate-x-1/2 rounded-md border border-border bg-card px-3 py-2 text-xs font-normal text-card-foreground shadow-md group-hover:block group-focus-within:block">
                {text}
            </span>
        </span>
    );
}

function interpolationOptions() {
    return [
        { value: "nearest", label: "Nearest" },
        { value: "bilinear", label: "Bilinear" },
        { value: "bicubic", label: "Bicubic" },
        { value: "lanczos", label: "Lanczos" },
    ];
}

function mutationHint(id: string) {
    const hints: Record<string, string> = {
        rotation: "Tourne legerement l'image pour rendre le modele moins sensible a l'orientation du patient ou du cadrage.",
        brightness: "Modifie la luminosite pour simuler des radios plus claires ou plus sombres.",
        contrast: "Modifie le contraste pour rendre le modele moins fragile aux differences d'appareils ou d'exposition.",
    };
    return hints[id] ?? "Mutation optionnelle appliquee seulement aux images d'entrainement.";
}

function BlueprintCard({ blueprint }: { blueprint: ModelBlueprint }) {
    return (
        <div className="rounded-md border border-border p-3">
            <p className="text-sm font-semibold uppercase">{blueprint.algorithm}</p>
            <p className="mt-1 text-xs text-muted-foreground">Entrée {blueprint.input_size}px · {blueprint.n_classes} classes · {blueprint.node_count} noeuds/unités</p>
            <div className="mt-3 grid gap-1">
                {blueprint.layers.map((layer, index) => (
                    <div key={index} className="rounded border border-border/70 px-2 py-1 font-mono text-[11px] text-muted-foreground">
                        {Object.entries(layer).map(([key, value]) => `${key}:${value}`).join(" · ")}
                    </div>
                ))}
            </div>
        </div>
    );
}
