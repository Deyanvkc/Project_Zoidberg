import { useRef, useState } from "react";
import { Sparkles } from "lucide-react";

import { Button } from "@/shared/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/shared/ui/card";
import { Input } from "@/shared/ui/input";
import { Label } from "@/shared/ui/label";
import { Select } from "@/shared/ui/select";
import { Progress } from "@/shared/ui/progress";
import type { DatasetName, PredictResponse } from "@/shared/lib/types";

import { DrawingCanvas, type DrawingCanvasHandle } from "@/features/predict/components/drawing-canvas";
import { predictDigit } from "@/features/predict/lib/predict-api";
import { ModelPicker } from "@/features/checkpoints/components/model-picker";

interface PredictSectionProps {
    modelPath: string;
    onModelPathChange: (value: string) => void;
    /** Incremented every time a prediction fires so the visualizer can animate */
    onPredict?: () => void;
    dataset?: DatasetName;
}

export function PredictSection({ modelPath, onModelPathChange, onPredict, dataset = "mnist" }: PredictSectionProps) {
    const [backend, setBackend] = useState<"auto" | "python" | "numba">("auto");
    const [topK, setTopK] = useState(3);
    const [reuseCachedModel, setReuseCachedModel] = useState(true);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [prediction, setPrediction] = useState<PredictResponse | null>(null);

    const canvasRef = useRef<DrawingCanvasHandle | null>(null);

    const runPrediction = async () => {
        if (!canvasRef.current) {
            return;
        }
        setLoading(true);
        setError(null);

        try {
            const imageData = canvasRef.current.toDataURL();
            const response = await predictDigit({
                model_base_path: modelPath,
                backend_choice: backend,
                image_data: imageData,
                top_k: topK,
                force_reload: !reuseCachedModel,
            });
            setPrediction(response);
            onPredict?.();
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Prediction failed.");
        } finally {
            setLoading(false);
        }
    };


    return (
        <Card>
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <Sparkles className="h-4 w-4" />
                    Draw and Predict
                </CardTitle>
                <CardDescription>Sketch a digit and inspect class probabilities in real time.</CardDescription>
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
                        <Label>Top-K</Label>
                        <Input
                            type="number"
                            min={1}
                            max={10}
                            value={topK}
                            onChange={(event) => setTopK(Math.min(10, Math.max(1, Number(event.target.value) || 1)))}
                        />
                    </div>
                </div>

                <label className="inline-flex items-center gap-2 text-sm text-muted-foreground">
                    <input
                        type="checkbox"
                        checked={reuseCachedModel}
                        onChange={(event) => setReuseCachedModel(event.target.checked)}
                    />
                    Reuse cached model (faster)
                </label>

                <div className="flex flex-col gap-6 md:flex-row">
                    <div className="flex shrink-0 flex-col gap-4">
                        <DrawingCanvas ref={canvasRef} />

                        <div className="flex flex-wrap gap-2">
                            <Button onClick={runPrediction} disabled={loading}>
                                {loading ? "Predicting..." : "Predict"}
                            </Button>
                            <Button
                                variant="outline"
                                onClick={() => {
                                    canvasRef.current?.clear();
                                    setPrediction(null);
                                    setError(null);
                                }}
                            >
                                Clear Canvas
                            </Button>
                        </div>
                    </div>

                    <div className="flex-1 space-y-3 rounded-md border border-border p-4">
                        {error ? (
                            <div className="rounded-md border border-rose-300 bg-rose-100 px-3 py-2 text-sm text-rose-800">{error}</div>
                        ) : null}

                        <p className="text-sm"><strong>Backend:</strong> {prediction?.backend || "Waiting..."}</p>
                        <p className="text-sm"><strong>Predicted digit:</strong> {prediction?.predicted_digit ?? "-"}</p>
                        <div className="grid gap-2 sm:grid-cols-[140px_minmax(0,1fr)] sm:items-start">
                            {prediction?.preprocessed_image_data ? (
                                <img
                                    src={prediction.preprocessed_image_data}
                                    alt="Preprocessed 28x28 model input"
                                    className="h-[140px] w-[140px] rounded-md border border-border bg-black object-contain [image-rendering:pixelated]"
                                />
                            ) : (
                                <div className="flex h-[140px] w-[140px] items-center justify-center rounded-md border border-border bg-black/5 text-xs text-muted-foreground">
                                    No input
                                </div>
                            )}
                            <div className="text-xs text-muted-foreground">
                                <p className="font-medium text-foreground">Model Input Preview</p>
                                <p>Converted to 28×28 grayscale then upscaled for visibility.</p>
                                <p className="mt-1 font-mono">Tensor shape: [1, 28, 28]</p>
                            </div>
                        </div>
                        <div className="space-y-2">
                            {(prediction?.top_k || Array.from({ length: topK }, (_, i) => ({ digit: i, score: 0 }))).map((entry, idx) => (
                                <div key={prediction ? `rank-${entry.digit}` : `empty-${idx}`}>
                                    <div className="mb-1 flex items-center justify-between text-xs text-muted-foreground">
                                        <span>Digit {prediction ? entry.digit : '-'}</span>
                                        <span>{prediction ? (entry.score * 100).toFixed(2) : '0.00'}%</span>
                                    </div>
                                    <Progress value={prediction ? entry.score * 100 : 0} />
                                </div>
                            ))}
                        </div>
                    </div>
                </div>
            </CardContent>
        </Card>
    );
}
