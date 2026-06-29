import { useState } from "react";
import { BarChart3 } from "lucide-react";

import { Button } from "@/shared/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/shared/ui/card";
import { Input } from "@/shared/ui/input";
import { Label } from "@/shared/ui/label";
import { Select } from "@/shared/ui/select";
import { StatCard } from "@/shared/ui/stat-card";
import type { EvaluateResponse } from "@/shared/lib/types";

import { evaluateModel } from "@/features/evaluate/lib/evaluate-api";

interface EvaluateSectionProps {
    modelPath: string;
    onModelPathChange: (value: string) => void;
}

export function EvaluateSection({ modelPath, onModelPathChange }: EvaluateSectionProps) {
    const [backend, setBackend] = useState<"auto" | "python" | "numba">("auto");
    const [dataset, setDataset] = useState<"mnist" | "pneumonia">("pneumonia");
    const [testLimit, setTestLimit] = useState(500);
    const [pneumoniaImageSize, setPneumoniaImageSize] = useState(64);
    const [forceReload, setForceReload] = useState(false);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [result, setResult] = useState<EvaluateResponse | null>(null);

    const runEvaluation = async () => {
        setLoading(true);
        setError(null);
        try {
            const response = await evaluateModel({
                model_base_path: modelPath,
                backend_choice: backend,
                dataset,
                test_limit: testLimit,
                pneumonia_image_size: pneumoniaImageSize,
                force_reload: forceReload,
            });
            setResult(response);
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "L'évaluation a échoué.");
        } finally {
            setLoading(false);
        }
    };

    return (
        <Card>
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <BarChart3 className="h-4 w-4" />
                    Évaluer le modèle
                </CardTitle>
                <CardDescription>Calcule les métriques de test et le détail par classe sur un checkpoint sauvegardé.</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
                <div className="grid gap-2">
                    <Label>Chemin du modèle</Label>
                    <Input value={modelPath} onChange={(event) => onModelPathChange(event.target.value)} />
                </div>

                <div className="grid gap-4 sm:grid-cols-2">
                    <div className="grid gap-2">
                        <Label>Jeu de données</Label>
                        <Select
                            value={dataset}
                            options={[
                                { value: "pneumonia", label: "Radiographies thoraciques" },
                                { value: "mnist", label: "MNIST" },
                            ]}
                            onChange={(event) => setDataset(event.target.value as "mnist" | "pneumonia")}
                        />
                    </div>
                    <div className="grid gap-2">
                        <Label>Moteur de calcul</Label>
                        <Select
                            value={backend}
                            options={[
                                { value: "auto", label: "Auto" },
                                { value: "python", label: "Python" },
                                { value: "numba", label: "Numba" },
                            ]}
                            onChange={(event) => setBackend(event.target.value as "auto" | "python" | "numba")}
                        />
                    </div>
                    <div className="grid gap-2">
                        <Label>Échantillons test (0=tout)</Label>
                        <Input type="number" min={0} value={testLimit} onChange={(event) => setTestLimit(Number(event.target.value) || 0)} />
                    </div>
                    {dataset === "pneumonia" ? (
                        <div className="grid gap-2">
                            <Label>Taille d'image</Label>
                            <Input
                                type="number"
                                min={24}
                                value={pneumoniaImageSize}
                                onChange={(event) => setPneumoniaImageSize(Number(event.target.value) || 64)}
                            />
                        </div>
                    ) : null}
                    <label className="inline-flex items-end gap-2 pb-2 text-sm text-muted-foreground">
                        <input
                            type="checkbox"
                            checked={forceReload}
                            onChange={(event) => setForceReload(event.target.checked)}
                        />
                        Recharger depuis le disque
                    </label>
                </div>

                <Button onClick={runEvaluation} disabled={loading}>
                    {loading ? "Évaluation en cours..." : "Lancer l'évaluation"}
                </Button>

                {error ? (
                    <div className="rounded-md border border-rose-300 bg-rose-100 px-3 py-2 text-sm text-rose-800">{error}</div>
                ) : null}

                {result ? (
                    <div className="space-y-4 rounded-md border border-border p-4">
                        <div className="grid gap-3 sm:grid-cols-3">
                            <StatCard
                                label="Exactitude"
                                value={`${(result.accuracy * 100).toFixed(2)}%`}
                                icon={<BarChart3 className="h-4 w-4" />}
                            />
                            <StatCard label="Échantillons testés" value={result.samples} />
                            <StatCard
                                label="Moteur de calcul"
                                value={result.backend}
                                hint={result.dataset === "pneumonia" ? "Radiographies thoraciques" : "MNIST"}
                            />
                        </div>
                        <p className="break-all font-mono text-xs text-muted-foreground">
                            Modèle : {result.model_path}
                        </p>
                        <div className="overflow-auto rounded-md border border-border">
                            <table className="w-full text-left text-sm">
                                <thead className="bg-muted/60 text-muted-foreground">
                                    <tr>
                                        <th className="px-3 py-2">Classe</th>
                                        <th className="px-3 py-2">Exactitude</th>
                                        <th className="px-3 py-2">Correct</th>
                                        <th className="px-3 py-2">Total</th>
                                    </tr>
                                </thead>
                                <tbody>
                                    {result.per_class.map((item) => (
                                        <tr key={item.class_id} className="border-t border-border">
                                            <td className="px-3 py-2 font-medium">{item.class_name}</td>
                                            <td className="px-3 py-2">{(item.accuracy * 100).toFixed(1)}%</td>
                                            <td className="px-3 py-2">{item.correct}</td>
                                            <td className="px-3 py-2">{item.total}</td>
                                        </tr>
                                    ))}
                                </tbody>
                            </table>
                        </div>
                    </div>
                ) : null}
            </CardContent>
        </Card>
    );
}
