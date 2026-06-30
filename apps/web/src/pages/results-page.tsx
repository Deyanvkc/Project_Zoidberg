import { useEffect, useMemo, useRef, useState } from "react";
import { BarChart3, Loader2, RefreshCw, SlidersHorizontal, Trash2 } from "lucide-react";

import { Badge } from "@/shared/ui/badge";
import { Button } from "@/shared/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/shared/ui/card";
import {
    deleteTrainingResult,
    getThresholdCurve,
    getTrainingResults,
    type ThresholdCurveResponse,
    type TrainingResult,
} from "@/features/train/lib/train-api";

const THRESHOLD_SAMPLE_LIMIT = 40;
const THRESHOLD_TIMEOUT_MS = 60000;

export function ResultsPage() {
    const [results, setResults] = useState<TrainingResult[]>([]);
    const [error, setError] = useState<string | null>(null);
    const [loading, setLoading] = useState(false);
    const [thresholdCurve, setThresholdCurve] = useState<ThresholdCurveResponse | null>(null);
    const [thresholdRunName, setThresholdRunName] = useState("");
    const [thresholdValue, setThresholdValue] = useState(0.5);
    const [thresholdLoadingId, setThresholdLoadingId] = useState<string | null>(null);
    const [thresholdError, setThresholdError] = useState<string | null>(null);
    const thresholdAbortRef = useRef<AbortController | null>(null);

    const refresh = async () => {
        setLoading(true);
        setError(null);
        try {
            const response = await getTrainingResults();
            setResults(response.items);
        } catch (cause) {
            setError(cause instanceof Error ?cause.message : "Impossible de charger les résultats.");
        } finally {
            setLoading(false);
        }
    };

    useEffect(() => {
        void refresh();
    }, []);

    useEffect(() => {
        return () => thresholdAbortRef.current?.abort();
    }, []);

    const completed = useMemo(() => results.filter((item) => item.status !== "error"), [results]);
    const best = useMemo(
        () => completed.reduce<TrainingResult | null>((winner, item) => {
            if (!winner) return item;
            return score(item.best_accuracy) > score(winner.best_accuracy) ?item : winner;
        }, null),
        [completed],
    );

    const handleDelete = async (id: string) => {
        await deleteTrainingResult(id);
        setResults((items) => items.filter((item) => item.id !== id));
    };

    const handleExploreThreshold = async (result: TrainingResult) => {
        if (!result.save_path) {
            setThresholdError("Ce run n'a pas de modele sauvegarde exploitable.");
            return;
        }
        thresholdAbortRef.current?.abort();
        const controller = new AbortController();
        thresholdAbortRef.current = controller;
        const timeoutId = window.setTimeout(() => controller.abort(), THRESHOLD_TIMEOUT_MS);
        setThresholdLoadingId(result.id);
        setThresholdError(null);
        setThresholdCurve(null);
        setThresholdRunName(result.name || result.save_path);
        try {
            const curve = await getThresholdCurve({
                model_base_path: result.save_path,
                backend_choice: normalizeBackend(result.backend),
                dataset: result.dataset === "mnist" ?"mnist" : "pneumonia",
                test_limit: THRESHOLD_SAMPLE_LIMIT,
                pneumonia_image_size: getResultImageSize(result),
                steps: 101,
            }, {
                signal: controller.signal,
            });
            setThresholdCurve(curve);
            setThresholdRunName(result.name || result.save_path);
            setThresholdValue(clampThreshold(result.decision_threshold ?? curve.current_threshold ?? 0.5));
        } catch (cause) {
            if (controller.signal.aborted) {
                setThresholdError("Calcul interrompu : le modele est trop lent a evaluer pour l'explorateur interactif.");
            } else {
                setThresholdError(cause instanceof Error ?cause.message : "Impossible de calculer la courbe de seuil.");
            }
        } finally {
            window.clearTimeout(timeoutId);
            if (thresholdAbortRef.current === controller) {
                thresholdAbortRef.current = null;
            }
            setThresholdLoadingId((current) => (current === result.id ?null : current));
        }
    };

    return (
        <section className="space-y-6">
            <Card>
                <CardHeader>
                    <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                        <div>
                            <CardTitle className="flex items-center gap-2">
                                <BarChart3 className="h-4 w-4" />
                                Résultats d'entraînement
                            </CardTitle>
                            <CardDescription>
                                Comparaison des runs sauvegardés automatiquement en fin d'entraînement.
                            </CardDescription>
                        </div>
                        <Button onClick={() => void refresh()} disabled={loading} variant="secondary">
                            <RefreshCw className="h-4 w-4" />
                            Rafraichir
                        </Button>
                    </div>
                </CardHeader>
                <CardContent>
                    {error ?(
                        <div className="rounded-md border border-rose-300 bg-rose-100 px-3 py-2 text-sm text-rose-800">{error}</div>
                    ) : null}
                </CardContent>
            </Card>

            <div className="grid gap-6 xl:grid-cols-3">
                <MetricCard title="Runs sauvegardes" value={String(results.length)} hint="Source : data/training_registry/results.json" />
                <MetricCard title="Meilleure accuracy" value={formatPercent(best?.best_accuracy)} hint={best ?`${best.algorithm} - ${best.backend ?? "-"}` : "Aucun run complet"} />
                <MetricCard title="Dernier run" value={results[0]?.algorithm ?? "-"} hint={results[0]?.created_at ?formatDate(results[0].created_at) : "Aucun entraînement"} />
            </div>

            <Card>
                <CardHeader>
                    <CardTitle>Historique comparable</CardTitle>
                    <CardDescription>
                        Chaque ligne pointe vers le modele sauvegarde, le JSON de stats et la courbe SVG produits par le run.
                    </CardDescription>
                </CardHeader>
                <CardContent>
                    {results.length === 0 ?(
                        <p className="text-sm text-muted-foreground">Aucun resultat enregistre pour le moment.</p>
                    ) : (
                        <div className="overflow-auto rounded-md border border-border">
                            <table className="w-full min-w-[980px] text-left text-sm">
                                <thead className="bg-muted/60 text-muted-foreground">
                                    <tr>
                                        <th className="px-3 py-2">Date</th>
                                        <th className="px-3 py-2">Algo</th>
                                        <th className="px-3 py-2">Backend</th>
                                        <th className="px-3 py-2">Image</th>
                                        <th className="px-3 py-2">Seuil</th>
                                        <th className="px-3 py-2">Epochs</th>
                                        <th className="px-3 py-2">Best acc</th>
                                        <th className="px-3 py-2">Loss</th>
                                        <th className="px-3 py-2">Artefacts</th>
                                        <th className="px-3 py-2" />
                                    </tr>
                                </thead>
                                <tbody>
                                    {results.map((row) => (
                                        <tr key={row.id} className="border-t border-border">
                                            <td className="px-3 py-2">{formatDate(row.created_at)}</td>
                                            <td className="px-3 py-2"><Badge variant="secondary">{row.algorithm}</Badge></td>
                                            <td className="px-3 py-2">{row.backend ?? "-"}</td>
                                            <td className="px-3 py-2">{row.image_size ?`${row.image_size}px` : "-"}</td>
                                            <td className="px-3 py-2">{formatDecisionThreshold(row)}</td>
                                            <td className="px-3 py-2">{row.epochs ?? "-"}</td>
                                            <td className="px-3 py-2">{formatPercent(row.best_accuracy)}</td>
                                            <td className="px-3 py-2">{formatNumber(row.final_loss)}</td>
                                            <td className="max-w-sm px-3 py-2 font-mono text-xs text-muted-foreground">
                                                <p className="truncate">modèle: {row.save_path ?? "-"}</p>
                                                <p className="truncate">stats: {row.stats_path ?? row.artifacts?.stats ?? "-"}</p>
                                                <p className="truncate">courbe: {row.curve_path ?? row.artifacts?.curves ?? "-"}</p>
                                            </td>
                                            <td className="space-x-2 px-3 py-2 text-right">
                                                <Button
                                                    type="button"
                                                    variant="outline"
                                                    size="sm"
                                                    disabled={!row.save_path || thresholdLoadingId === row.id}
                                                    onClick={() => void handleExploreThreshold(row)}
                                                    title="Explorer l'impact du seuil sur l'accuracy"
                                                >
                                                    {thresholdLoadingId === row.id ?(
                                                        <Loader2 className="h-4 w-4 animate-spin" />
                                                    ) : (
                                                        <SlidersHorizontal className="h-4 w-4" />
                                                    )}
                                                </Button>
                                                <Button type="button" variant="outline" size="sm" onClick={() => void handleDelete(row.id)}>
                                                    <Trash2 className="h-4 w-4" />
                                                </Button>
                                            </td>
                                        </tr>
                                    ))}
                                </tbody>
                            </table>
                        </div>
                    )}
                </CardContent>
            </Card>

            {thresholdError ?(
                <div className="rounded-md border border-rose-300 bg-rose-100 px-3 py-2 text-sm text-rose-800">{thresholdError}</div>
            ) : null}

            {thresholdLoadingId ?(
                <div className="rounded-md border border-sky-200 bg-sky-50 px-3 py-3 text-sm text-sky-900">
                    <div className="flex items-center gap-2 font-medium">
                        <Loader2 className="h-4 w-4 animate-spin" />
                        Calcul de la courbe de seuil
                    </div>
                    <p className="mt-1 text-sky-800">
                        Evaluation du modele {thresholdRunName || "selectionne"} sur un echantillon stratifie de {THRESHOLD_SAMPLE_LIMIT} images test. Le levier apparaitra juste ici.
                    </p>
                </div>
            ) : null}

            {thresholdCurve ?(
                <ThresholdExplorer
                    curve={thresholdCurve}
                    runName={thresholdRunName}
                    value={thresholdValue}
                    onValueChange={setThresholdValue}
                />
            ) : null}
        </section>
    );
}

function MetricCard({ title, value, hint }: { title: string; value: string; hint: string }) {
    return (
        <Card>
            <CardHeader className="pb-2">
                <CardTitle className="text-sm font-medium text-muted-foreground">{title}</CardTitle>
            </CardHeader>
            <CardContent>
                <p className="text-2xl font-semibold">{value}</p>
                <p className="mt-1 text-xs text-muted-foreground">{hint}</p>
            </CardContent>
        </Card>
    );
}

function score(value: unknown) {
    const num = typeof value === "number" ?value : NaN;
    return Number.isFinite(num) ?num : -1;
}

function formatDecisionThreshold(result: TrainingResult) {
    if (!result.decision_threshold_enabled) return "off";
    return result.decision_threshold != null ? Number(result.decision_threshold).toFixed(2) : "0.50";
}

function ThresholdExplorer({
    curve,
    runName,
    value,
    onValueChange,
}: {
    curve: ThresholdCurveResponse;
    runName: string;
    value: number;
    onValueChange: (value: number) => void;
}) {
    const selected = nearestThresholdPoint(curve, value);
    const bestAccuracy = useMemo(
        () => curve.points.reduce((best, point) => (point.accuracy > best.accuracy ?point : best), curve.points[0]),
        [curve.points],
    );
    const bestF1 = useMemo(
        () => curve.points.reduce((best, point) => (point.f1 > best.f1 ?point : best), curve.points[0]),
        [curve.points],
    );

    return (
        <Card>
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <SlidersHorizontal className="h-4 w-4" />
                    Exploration du seuil
                </CardTitle>
                <CardDescription>
                    {runName} - {curve.samples} images test - classe positive : {curve.positive_class_name}
                </CardDescription>
            </CardHeader>
            <CardContent className="space-y-5">
                <div className="grid gap-4 lg:grid-cols-[minmax(260px,1fr)_auto] lg:items-end">
                    <label className="space-y-2">
                        <div className="flex items-center justify-between text-sm">
                            <span className="font-medium">Seuil applique a la probabilite positive</span>
                            <span className="font-mono text-base">{selected.threshold.toFixed(2)}</span>
                        </div>
                        <input
                            className="h-2 w-full cursor-pointer accent-sky-600"
                            min={0}
                            max={1}
                            step={0.01}
                            type="range"
                            value={value}
                            onChange={(event) => onValueChange(Number(event.target.value))}
                        />
                    </label>
                    <div className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
                        <Badge variant="secondary">meilleure acc {formatPercent(bestAccuracy.accuracy)} @ {bestAccuracy.threshold.toFixed(2)}</Badge>
                        <Badge variant="secondary">meilleur F1 {formatPercent(bestF1.f1)} @ {bestF1.threshold.toFixed(2)}</Badge>
                        <Badge variant="outline">modele {curve.backend}</Badge>
                        <Badge variant="outline">{curve.label_mode}</Badge>
                    </div>
                </div>

                <div className="grid gap-3 md:grid-cols-4">
                    <MetricStat title="Accuracy" value={formatPercent(selected.accuracy)} hint="Recalculee au seuil choisi" />
                    <MetricStat title="Precision" value={formatPercent(selected.precision)} hint={`Predictions ${curve.positive_class_name}`} />
                    <MetricStat title="Recall" value={formatPercent(selected.recall)} hint="Vrais positifs retrouves" />
                    <MetricStat title="F1" value={formatPercent(selected.f1)} hint="Equilibre precision / recall" />
                </div>

                <div className="grid gap-3 md:grid-cols-2">
                    <div className="rounded-md border border-border p-3">
                        <p className="mb-2 text-sm font-medium">Matrice binaire au seuil choisi</p>
                        <div className="grid grid-cols-2 gap-2 text-sm">
                            <div className="rounded border border-emerald-200 bg-emerald-50 p-2">TP: {selected.true_positive}</div>
                            <div className="rounded border border-rose-200 bg-rose-50 p-2">FP: {selected.false_positive}</div>
                            <div className="rounded border border-emerald-200 bg-emerald-50 p-2">TN: {selected.true_negative}</div>
                            <div className="rounded border border-rose-200 bg-rose-50 p-2">FN: {selected.false_negative}</div>
                        </div>
                    </div>
                    <div className="rounded-md border border-border p-3">
                        <p className="mb-2 text-sm font-medium">Volume predit positif</p>
                        <div className="h-3 overflow-hidden rounded-full bg-muted">
                            <div
                                className="h-full bg-sky-600"
                                style={{ width: `${curve.samples ?(selected.predicted_positive / curve.samples) * 100 : 0}%` }}
                            />
                        </div>
                        <p className="mt-2 text-sm text-muted-foreground">
                            {selected.predicted_positive}/{curve.samples} images classees {curve.positive_class_name}.
                        </p>
                    </div>
                </div>
            </CardContent>
        </Card>
    );
}

function MetricStat({ title, value, hint }: { title: string; value: string; hint: string }) {
    return (
        <div className="rounded-md border border-border p-3">
            <p className="text-xs font-medium text-muted-foreground">{title}</p>
            <p className="mt-1 text-xl font-semibold">{value}</p>
            <p className="mt-1 text-xs text-muted-foreground">{hint}</p>
        </div>
    );
}

function nearestThresholdPoint(curve: ThresholdCurveResponse, value: number) {
    return curve.points.reduce((nearest, point) => (
        Math.abs(point.threshold - value) < Math.abs(nearest.threshold - value) ?point : nearest
    ), curve.points[0]);
}

function normalizeBackend(value: unknown): "auto" | "python" | "numpy" | "numba" {
    return value === "python" || value === "numpy" || value === "numba" ?value : "auto";
}

function getResultImageSize(result: TrainingResult) {
    const fromResult = typeof result.image_size === "number" ?result.image_size : NaN;
    const fromSettings = typeof result.settings?.pneumonia_image_size === "number" ?result.settings.pneumonia_image_size : NaN;
    const value = Number.isFinite(fromResult) ?fromResult : fromSettings;
    return Number.isFinite(value) ?Number(value) : 64;
}

function clampThreshold(value: unknown) {
    const num = typeof value === "number" ?value : Number(value);
    if (!Number.isFinite(num)) return 0.5;
    return Math.max(0, Math.min(1, num));
}

function formatNumber(value: unknown) {
    const num = typeof value === "number" ?value : NaN;
    if (!Number.isFinite(num)) return "-";
    return num <= 1 ?num.toFixed(4) : num.toFixed(2);
}

function formatPercent(value: unknown) {
    const num = typeof value === "number" ?value : NaN;
    if (!Number.isFinite(num)) return "-";
    return `${(num * 100).toFixed(2)}%`;
}

function formatDate(value: string) {
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return value;
    return date.toLocaleString();
}
