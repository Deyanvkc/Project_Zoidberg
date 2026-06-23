import { useState } from "react";
import { BarChart3 } from "lucide-react";

import { Button } from "@/shared/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/shared/ui/card";
import { Input } from "@/shared/ui/input";
import { Label } from "@/shared/ui/label";
import { Select } from "@/shared/ui/select";
import type { DatasetName, EvaluateResponse } from "@/shared/lib/types";

import { evaluateModel } from "@/features/evaluate/lib/evaluate-api";
import { ModelPicker } from "@/features/checkpoints/components/model-picker";

interface EvaluateSectionProps {
    modelPath: string;
    onModelPathChange: (value: string) => void;
    dataset?: DatasetName;
}

export function EvaluateSection({ modelPath, onModelPathChange, dataset = "mnist" }: EvaluateSectionProps) {
    const [backend, setBackend] = useState<"auto" | "python" | "numba">("auto");
    const [testLimit, setTestLimit] = useState(500);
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
                force_reload: forceReload,
            });
            setResult(response);
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Evaluation failed.");
        } finally {
            setLoading(false);
        }
    };

    return (
        <Card>
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <BarChart3 className="h-4 w-4" />
                    Evaluate Model
                </CardTitle>
                <CardDescription>Run test accuracy and per-class breakdown on a saved checkpoint.</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
                <ModelPicker value={modelPath} onChange={onModelPathChange} dataset={dataset} />

                <div className="grid gap-4 sm:grid-cols-2">
                    <div className="grid gap-2">
                        <Label>Backend</Label>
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
                        <Label>Test samples (0=all)</Label>
                        <Input type="number" min={0} value={testLimit} onChange={(event) => setTestLimit(Number(event.target.value) || 0)} />
                    </div>
                    <label className="inline-flex items-end gap-2 pb-2 text-sm text-muted-foreground">
                        <input
                            type="checkbox"
                            checked={forceReload}
                            onChange={(event) => setForceReload(event.target.checked)}
                        />
                        Force reload from disk
                    </label>
                </div>

                <Button onClick={runEvaluation} disabled={loading}>
                    {loading ? "Running..." : "Run Evaluation"}
                </Button>

                {error ? (
                    <div className="rounded-md border border-rose-300 bg-rose-100 px-3 py-2 text-sm text-rose-800">{error}</div>
                ) : null}

                {result ? (
                    <div className="space-y-4 rounded-md border border-border p-4">
                        <div className="grid gap-2 text-sm sm:grid-cols-2">
                            <p><strong>Model:</strong> {result.model_path}</p>
                            <p><strong>Backend:</strong> {result.backend}</p>
                            <p><strong>Samples:</strong> {result.samples}</p>
                            <p><strong>Accuracy:</strong> {(result.accuracy * 100).toFixed(2)}%</p>
                        </div>
                        <div className="overflow-auto rounded-md border border-border">
                            <table className="w-full text-left text-sm">
                                <thead className="bg-muted/60 text-muted-foreground">
                                    <tr>
                                        <th className="px-3 py-2">{dataset === "chest_Xray" ? "Class" : "Digit"}</th>
                                        <th className="px-3 py-2">Accuracy</th>
                                        <th className="px-3 py-2">Correct</th>
                                        <th className="px-3 py-2">Total</th>
                                    </tr>
                                </thead>
                                <tbody>
                                    {result.per_class.map((item, i) => (
                                        <>
                                            <tr key={item.class_name ?? item.digit ?? i} className="border-t border-border">
                                                <td className="px-3 py-2 font-medium">{item.class_name ?? item.digit}</td>
                                                <td className="px-3 py-2">{(item.accuracy * 100).toFixed(1)}%</td>
                                                <td className="px-3 py-2">{item.correct}</td>
                                                <td className="px-3 py-2">{item.total}</td>
                                            </tr>
                                            {item.subtypes?.map((sub) => (
                                                <tr key={sub.class_name} className="border-t border-border/40 bg-muted/20">
                                                    <td className="py-1.5 pl-8 pr-3 text-muted-foreground">
                                                        ↳ {sub.class_name}
                                                    </td>
                                                    <td className="px-3 py-1.5 text-muted-foreground">{(sub.accuracy * 100).toFixed(1)}%</td>
                                                    <td className="px-3 py-1.5 text-muted-foreground">{sub.correct}</td>
                                                    <td className="px-3 py-1.5 text-muted-foreground">{sub.total}</td>
                                                </tr>
                                            ))}
                                        </>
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
