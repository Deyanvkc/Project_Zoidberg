import { useEffect, useMemo, useState } from "react";
import { BarChart3, FileBarChart, RefreshCw } from "lucide-react";

import { Badge } from "@/shared/ui/badge";
import { Button } from "@/shared/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/shared/ui/card";
import type { ProjectResults } from "@/shared/lib/types";
import { getProjectResults } from "@/features/project/lib/project-api";

export function ResultsPage() {
    const [results, setResults] = useState<ProjectResults | null>(null);
    const [error, setError] = useState<string | null>(null);
    const [loading, setLoading] = useState(false);

    const refresh = async () => {
        setLoading(true);
        setError(null);
        try {
            setResults(await getProjectResults());
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Impossible de charger les résultats.");
        } finally {
            setLoading(false);
        }
    };

    useEffect(() => {
        void refresh();
    }, []);

    const latestRuns = useMemo(() => [...(results?.runs ?? [])].reverse().slice(0, 12), [results]);
    const final = results?.final_evaluation?.result as Record<string, unknown> | undefined;
    const simple = results?.simple_split_results?.approaches as Array<Record<string, unknown>> | undefined;
    const cvApproaches = results?.cv_results?.approaches as Record<string, { aggregated?: Record<string, number> }> | undefined;

    return (
        <section className="space-y-6">
            <Card>
                <CardHeader>
                    <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                        <div>
                            <CardTitle className="flex items-center gap-2">
                                <BarChart3 className="h-4 w-4" />
                                Résultats du projet
                            </CardTitle>
                            <CardDescription>
                                Lecture des artefacts partagés produits par le dashboard, les scripts et les notebooks.
                            </CardDescription>
                        </div>
                        <Button onClick={() => void refresh()} disabled={loading} variant="secondary">
                            <RefreshCw className="h-4 w-4" />
                            Rafraîchir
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
                <MetricCard title="Validation croisée" value={cvApproaches ? `${Object.keys(cvApproaches).length} approches` : "Aucun artefact"} hint="Fichier attendu : report/cv_results.json" />
                <MetricCard title="Comparaison entraînement/test" value={simple ? `${simple.length} approches` : "Aucun artefact"} hint="Fichier attendu : report/simple_split_results.json" />
                <MetricCard title="Évaluation finale" value={formatPercent(final?.accuracy)} hint="Score sur le test officiel du checkpoint sélectionné" />
            </div>

            <div className="grid gap-6 xl:grid-cols-2">
                <ComparisonTable rows={simple ?? []} />
                <CvTable approaches={cvApproaches ?? {}} />
            </div>

            <FinalEvaluation final={final} />
            <RunHistory rows={latestRuns} />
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

function ComparisonTable({ rows }: { rows: Array<Record<string, unknown>> }) {
    return (
        <Card>
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <FileBarChart className="h-4 w-4" />
                    Comparaison simple
                </CardTitle>
                <CardDescription>Régression logistique, MLP et CNN sur un protocole entraînement/test reproductible.</CardDescription>
            </CardHeader>
            <CardContent>
                {rows.length === 0 ? (
                    <p className="text-sm text-muted-foreground">Aucune comparaison disponible. Lance “Comparer entraînement/test”.</p>
                ) : (
                    <ResultTable
                        rows={rows}
                        columns={[
                            ["approche", "Approche"],
                            ["accuracy", "Exactitude"],
                            ["recall_pneumonia", "Rappel pneumonie"],
                            ["f1_macro", "F1 macro"],
                            ["roc_auc", "ROC-AUC"],
                        ]}
                    />
                )}
            </CardContent>
        </Card>
    );
}

function CvTable({ approaches }: { approaches: Record<string, { aggregated?: Record<string, number> }> }) {
    const rows = Object.entries(approaches).map(([name, value]) => ({
        approche: name,
        accuracy: value.aggregated?.accuracy_mean,
        f1_macro: value.aggregated?.macro_f1_mean,
        roc_auc: value.aggregated?.roc_auc_mean,
        average_precision: value.aggregated?.average_precision_mean,
    }));
    return (
        <Card>
            <CardHeader>
                <CardTitle>Validation croisée</CardTitle>
                <CardDescription>Moyennes des folds générées dans report/cv_results.json.</CardDescription>
            </CardHeader>
            <CardContent>
                {rows.length === 0 ? (
                    <p className="text-sm text-muted-foreground">Aucune validation croisée disponible.</p>
                ) : (
                    <ResultTable
                        rows={rows}
                        columns={[
                            ["approche", "Approche"],
                            ["accuracy", "Exactitude"],
                            ["f1_macro", "F1 macro"],
                            ["roc_auc", "ROC-AUC"],
                            ["average_precision", "Précision moyenne"],
                        ]}
                    />
                )}
            </CardContent>
        </Card>
    );
}

function FinalEvaluation({ final }: { final?: Record<string, unknown> }) {
    const perClass = final?.per_class_metrics as Record<string, Record<string, number>> | undefined;
    const rows = perClass
        ? Object.entries(perClass).map(([classId, metrics]) => ({ classe: classId, ...metrics }))
        : [];
    return (
        <Card>
            <CardHeader>
                <CardTitle>Évaluation finale</CardTitle>
                <CardDescription>Résultat du modèle choisi sur le test officiel, après sélection par validation.</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
                {!final ? (
                    <p className="text-sm text-muted-foreground">Aucune évaluation finale disponible.</p>
                ) : (
                    <>
                        <div className="grid gap-2 text-sm sm:grid-cols-2 lg:grid-cols-4">
                            <p><strong>Modèle :</strong> {String(final.model_path ?? "-")}</p>
                            <p><strong>Exactitude :</strong> {formatPercent(final.accuracy)}</p>
                            <p><strong>ROC-AUC :</strong> {formatNumber(final.roc_auc)}</p>
                            <p><strong>Précision moyenne :</strong> {formatNumber(final.average_precision)}</p>
                        </div>
                        {rows.length > 0 ? (
                            <ResultTable
                                rows={rows}
                                columns={[
                                    ["classe", "Classe"],
                                    ["precision", "Précision"],
                                    ["recall", "Rappel"],
                                    ["f1", "F1"],
                                    ["support", "Support"],
                                ]}
                            />
                        ) : null}
                    </>
                )}
            </CardContent>
        </Card>
    );
}

function RunHistory({ rows }: { rows: Array<Record<string, string>> }) {
    return (
        <Card>
            <CardHeader>
                <CardTitle>Historique des exécutions</CardTitle>
                <CardDescription>Dernières lignes de experiments/runs.csv.</CardDescription>
            </CardHeader>
            <CardContent>
                {rows.length === 0 ? (
                    <p className="text-sm text-muted-foreground">Aucune exécution enregistrée.</p>
                ) : (
                    <div className="overflow-auto rounded-md border border-border">
                        <table className="w-full min-w-[900px] text-left text-sm">
                            <thead className="bg-muted/60 text-muted-foreground">
                                <tr>
                                    <th className="px-3 py-2">Date</th>
                                    <th className="px-3 py-2">Algo</th>
                                    <th className="px-3 py-2">Exactitude</th>
                                    <th className="px-3 py-2">Rappel pneumonie</th>
                                    <th className="px-3 py-2">F1 macro</th>
                                    <th className="px-3 py-2">Checkpoint</th>
                                </tr>
                            </thead>
                            <tbody>
                                {rows.map((row, index) => (
                                    <tr key={`${row.date}-${index}`} className="border-t border-border">
                                        <td className="px-3 py-2">{row.date}</td>
                                        <td className="px-3 py-2"><Badge variant="secondary">{row.algo}</Badge></td>
                                        <td className="px-3 py-2">{formatNumber(row.accuracy)}</td>
                                        <td className="px-3 py-2">{formatNumber(row.recall_pneumonia)}</td>
                                        <td className="px-3 py-2">{formatNumber(row.f1_macro)}</td>
                                        <td className="max-w-xs truncate px-3 py-2 font-mono text-xs">{row.checkpoint_path}</td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                )}
            </CardContent>
        </Card>
    );
}

function ResultTable({ rows, columns }: { rows: Array<Record<string, unknown>>; columns: Array<[string, string]> }) {
    return (
        <div className="overflow-auto rounded-md border border-border">
            <table className="w-full text-left text-sm">
                <thead className="bg-muted/60 text-muted-foreground">
                    <tr>
                        {columns.map(([, label]) => <th key={label} className="px-3 py-2">{label}</th>)}
                    </tr>
                </thead>
                <tbody>
                    {rows.map((row, index) => (
                        <tr key={index} className="border-t border-border">
                            {columns.map(([key]) => <td key={key} className="px-3 py-2">{formatCell(row[key])}</td>)}
                        </tr>
                    ))}
                </tbody>
            </table>
        </div>
    );
}

function formatCell(value: unknown) {
    if (typeof value === "number") return formatNumber(value);
    if (value == null || value === "") return "-";
    return String(value);
}

function formatNumber(value: unknown) {
    const num = typeof value === "string" ? Number(value) : typeof value === "number" ? value : NaN;
    if (!Number.isFinite(num)) return "-";
    return num <= 1 ? num.toFixed(3) : num.toFixed(2);
}

function formatPercent(value: unknown) {
    const num = typeof value === "string" ? Number(value) : typeof value === "number" ? value : NaN;
    if (!Number.isFinite(num)) return "Aucun artefact";
    return `${(num * 100).toFixed(2)}%`;
}
