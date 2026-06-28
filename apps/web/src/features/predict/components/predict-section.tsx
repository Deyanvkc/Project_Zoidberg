import { useRef, useState } from "react";
import { Sparkles } from "lucide-react";

import { Button } from "@/shared/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/shared/ui/card";
import { Input } from "@/shared/ui/input";
import { Label } from "@/shared/ui/label";
import { Select } from "@/shared/ui/select";
import { Progress } from "@/shared/ui/progress";
import type { PredictResponse } from "@/shared/lib/types";

import { DrawingCanvas, type DrawingCanvasHandle } from "@/features/predict/components/drawing-canvas";
import { predictDigit } from "@/features/predict/lib/predict-api";

interface PredictSectionProps {
    modelPath: string;
    onModelPathChange: (value: string) => void;
    /** Incremented every time a prediction fires so the visualizer can animate */
    onPredict?: () => void;
}

export function PredictSection({ modelPath, onModelPathChange, onPredict }: PredictSectionProps) {
    const [backend, setBackend] = useState<"auto" | "python" | "numba">("auto");
    const [dataset, setDataset] = useState<"mnist" | "pneumonia">("pneumonia");
    const [topK, setTopK] = useState(3);
    const [pneumoniaImageSize, setPneumoniaImageSize] = useState(64);
    const [uploadedImage, setUploadedImage] = useState<string>("");
    const [reuseCachedModel, setReuseCachedModel] = useState(true);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [prediction, setPrediction] = useState<PredictResponse | null>(null);

    const canvasRef = useRef<DrawingCanvasHandle | null>(null);

    const handleFileChange = (file: File | undefined) => {
        setPrediction(null);
        setError(null);
        if (!file) {
            setUploadedImage("");
            return;
        }
        const reader = new FileReader();
        reader.onload = () => setUploadedImage(String(reader.result || ""));
        reader.onerror = () => setError("Impossible de lire l'image sélectionnée.");
        reader.readAsDataURL(file);
    };

    const runPrediction = async () => {
        setLoading(true);
        setError(null);

        try {
            const imageData = dataset === "mnist" ? canvasRef.current?.toDataURL() : uploadedImage;
            if (!imageData) {
                throw new Error(dataset === "mnist" ? "Dessine un chiffre avant de prédire." : "Sélectionne une radiographie thoracique avant de prédire.");
            }
            const response = await predictDigit({
                model_base_path: modelPath,
                backend_choice: backend,
                dataset,
                image_data: imageData,
                top_k: topK,
                pneumonia_image_size: pneumoniaImageSize,
                force_reload: !reuseCachedModel,
            });
            setPrediction(response);
            onPredict?.();
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "La prédiction a échoué.");
        } finally {
            setLoading(false);
        }
    };


    return (
        <Card>
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <Sparkles className="h-4 w-4" />
                    Prédiction
                </CardTitle>
                <CardDescription>Charge une radiographie thoracique ou utilise le dessin MNIST pour les anciens checkpoints.</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
                <div className="grid gap-2">
                    <Label>Chemin du modèle</Label>
                    <Input value={modelPath} onChange={(event) => onModelPathChange(event.target.value)} />
                </div>

                <div className="grid gap-4 sm:grid-cols-2">
                    <div className="grid gap-2">
                        <Label>Dataset</Label>
                        <Select
                            value={dataset}
                            options={[
                                { value: "pneumonia", label: "Radiographies thoraciques" },
                                { value: "mnist", label: "MNIST" },
                            ]}
                            onChange={(event) => {
                                setDataset(event.target.value as "mnist" | "pneumonia");
                                setPrediction(null);
                                setError(null);
                            }}
                        />
                    </div>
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
                </div>

                <label className="inline-flex items-center gap-2 text-sm text-muted-foreground">
                    <input
                        type="checkbox"
                        checked={reuseCachedModel}
                        onChange={(event) => setReuseCachedModel(event.target.checked)}
                    />
                    Réutiliser le modèle en cache
                </label>

                {dataset === "mnist" ? (
                    <DrawingCanvas ref={canvasRef} />
                ) : (
                    <div className="grid gap-3">
                        <Label>Image de radiographie thoracique</Label>
                        <Input
                            type="file"
                            accept="image/png,image/jpeg,image/jpg"
                            onChange={(event) => handleFileChange(event.target.files?.[0])}
                        />
                        {uploadedImage ? (
                            <img
                                src={uploadedImage}
                                alt="Radiographie sélectionnée"
                                className="max-h-[360px] w-full rounded-md border border-border bg-black object-contain"
                            />
                        ) : null}
                    </div>
                )}

                <div className="flex flex-wrap gap-2">
                    <Button onClick={runPrediction} disabled={loading}>
                        {loading ? "Prédiction en cours..." : "Prédire"}
                    </Button>
                    {dataset === "mnist" ? (
                        <Button
                            variant="outline"
                            onClick={() => {
                                canvasRef.current?.clear();
                                setPrediction(null);
                                setError(null);
                            }}
                        >
                            Effacer le dessin
                        </Button>
                    ) : null}
                </div>

                {error ? (
                    <div className="rounded-md border border-rose-300 bg-rose-100 px-3 py-2 text-sm text-rose-800">{error}</div>
                ) : null}

                {prediction ? (
                    <div className="space-y-3 rounded-md border border-border p-4">
                        <p className="text-sm"><strong>Moteur de calcul :</strong> {prediction.backend}</p>
                        <p className="text-sm"><strong>Jeu de données :</strong> {prediction.dataset === "pneumonia" ? "Radiographies thoraciques" : "MNIST"}</p>
                        <p className="text-sm"><strong>Prédiction :</strong> {prediction.predicted_class_name}</p>
                        <div className="grid gap-2 sm:grid-cols-[140px_minmax(0,1fr)] sm:items-start">
                            <img
                                src={prediction.preprocessed_image_data}
                                alt="Entrée prétraitée du modèle"
                                className="h-[140px] w-[140px] rounded-md border border-border bg-black object-contain [image-rendering:pixelated]"
                            />
                            <div className="text-xs text-muted-foreground">
                                <p className="font-medium text-foreground">Aperçu de l'entrée du modèle</p>
                                <p>Conversion en niveaux de gris, redimensionnement puis normalisation pour le CNN.</p>
                                <p className="mt-1 font-mono">Forme du tenseur : [1, {prediction.dataset === "pneumonia" ? pneumoniaImageSize : 28}, {prediction.dataset === "pneumonia" ? pneumoniaImageSize : 28}]</p>
                            </div>
                        </div>
                        <div className="space-y-2">
                            {prediction.top_k.map((entry) => (
                                <div key={`rank-${entry.class_id}`}>
                                    <div className="mb-1 flex items-center justify-between text-xs text-muted-foreground">
                                        <span>{entry.class_name}</span>
                                        <span>{(entry.score * 100).toFixed(2)}%</span>
                                    </div>
                                    <Progress value={entry.score * 100} />
                                </div>
                            ))}
                        </div>
                    </div>
                ) : null}
            </CardContent>
        </Card>
    );
}
