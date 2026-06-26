import { useEffect, useMemo, useState } from "react";
import { BarChart3, RefreshCw, Trash2 } from "lucide-react";

import { Badge } from "@/shared/ui/badge";
import { Button } from "@/shared/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/shared/ui/card";
import { deleteTrainingResult, getTrainingResults, type TrainingResult } from "@/features/train/lib/train-api";

export function ResultsPage() {
    const [results, setResults] = useState<TrainingResult[]>([]);
    const [error, setError] = useState<string | null>(null);
    const [loading, setLoading] = useState(false);

    const refresh = async () => {
        setLoading(true);
        setError(null);
        try {
            const response = await getTrainingResults();
            setResults(response.items);
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Impossible de charger les resultats.");
        } finally {
            setLoading(false);
        }
    };

    useEffect(() => {
        void refresh();
    }, []);

    const completed = useMemo(() => results.filter((item) => item.status !== "error"), [results]);
    const best = useMemo(
        () => completed.reduce<TrainingResult | null>((winner, item) => {
            if (!winner) return item;
            return score(item.best_accuracy) > score(winner.best_accuracy) ? item : winner;
        }, null),
        [completed],
    );

    const handleDelete = async (id: string) => {
        await deleteTrainingResult(id);
        setResults((items) => items.filter((item) => item.id !== id));
    };

    return (
        <section className="space-y-6">
            <Card>
                <CardHeader>
                    <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                        <div>
                            <CardTitle className="flex items-center gap-2">
                                <BarChart3 className="h-4 w-4" />
                                Resultats d'entrainement
                            </CardTitle>
                            <CardDescription>
                                Comparaison des runs sauvegardes automatiquement en fin d'entrainement.
                            </CardDescription>
                        </div>
                        <Button onClick={() => void refresh()} disabled={loading} variant="secondary">
                            <RefreshCw className="h-4 w-4" />
                            Rafraichir
                        </Button>
                    </div>
                </CardHeader>
                <CardContent>
                    {error ? (
                        <div className="rounded-md border border-rose-300 bg-rose-100 px-3 py-2 text-sm text-rose-800">{error}</div>
                    ) : null}
                </CardContent>
            </Card>

            <div className="grid gap-6 xl:grid-cols-3">
                <MetricCard title="Runs sauvegardes" value={String(results.length)} hint="Source : data/training_registry/results.json" />
                <MetricCard title="Meilleure accuracy" value={formatPercent(best?.best_accuracy)} hint={best ? `${best.algorithm} - ${best.backend ?? "-"}` : "Aucun run complet"} />
                <MetricCard title="Dernier run" value={results[0]?.algorithm ?? "-"} hint={results[0]?.created_at ? formatDate(results[0].created_at) : "Aucun entrainement"} />
            </div>

            <Card>
                <CardHeader>
                    <CardTitle>Historique comparable</CardTitle>
                    <CardDescription>
                        Chaque ligne pointe vers le modele sauvegarde, le JSON de stats et la courbe SVG produits par le run.
                    </CardDescription>
                </CardHeader>
                <CardContent>
                    {results.length === 0 ? (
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
                                            <td className="px-3 py-2">{row.image_size ? `${row.image_size}px` : "-"}</td>
                                            <td className="px-3 py-2">{row.epochs ?? "-"}</td>
                                            <td className="px-3 py-2">{formatPercent(row.best_accuracy)}</td>
                                            <td className="px-3 py-2">{formatNumber(row.final_loss)}</td>
                                            <td className="max-w-sm px-3 py-2 font-mono text-xs text-muted-foreground">
                                                <p className="truncate">modele: {row.save_path ?? "-"}</p>
                                                <p className="truncate">stats: {row.stats_path ?? row.artifacts?.stats ?? "-"}</p>
                                                <p className="truncate">courbe: {row.curve_path ?? row.artifacts?.curves ?? "-"}</p>
                                            </td>
                                            <td className="px-3 py-2 text-right">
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
    const num = typeof value === "number" ? value : NaN;
    return Number.isFinite(num) ? num : -1;
}

function formatNumber(value: unknown) {
    const num = typeof value === "number" ? value : NaN;
    if (!Number.isFinite(num)) return "-";
    return num <= 1 ? num.toFixed(4) : num.toFixed(2);
}

function formatPercent(value: unknown) {
    const num = typeof value === "number" ? value : NaN;
    if (!Number.isFinite(num)) return "-";
    return `${(num * 100).toFixed(2)}%`;
}

function formatDate(value: string) {
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return value;
    return date.toLocaleString();
}
