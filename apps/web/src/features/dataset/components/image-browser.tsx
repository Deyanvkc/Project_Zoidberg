import { useEffect, useRef, useState } from "react";
import { ImageIcon, Loader2, Sparkles } from "lucide-react";
import { Button } from "@/shared/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/shared/ui/card";
import { Input } from "@/shared/ui/input";
import { Label } from "@/shared/ui/label";
import { Select } from "@/shared/ui/select";
import { Progress } from "@/shared/ui/progress";
import type { DatasetName, ImageMeta, XRayPredictResponse } from "@/shared/lib/types";
import {
    fetchChestXrayImages,
    fetchThumbnail,
    predictChestXray,
} from "@/features/dataset/lib/dataset-api";
import { ModelPicker } from "@/features/checkpoints/components/model-picker";

const SPLIT_OPTIONS = [
    { value: "test", label: "Test" },
    { value: "val", label: "Validation" },
    { value: "train", label: "Train" },
];

const CLASS_OPTIONS = [
    { value: "", label: "All classes" },
    { value: "NORMAL", label: "NORMAL" },
    { value: "PNEUMONIA", label: "PNEUMONIA (all)" },
    { value: "PNEUMONIA (Bacterial)", label: "PNEUMONIA — Bacterial" },
    { value: "PNEUMONIA (Viral)", label: "PNEUMONIA — Viral" },
];

const CLASS_COLORS: Record<string, string> = {
    NORMAL: "bg-emerald-100 text-emerald-800 border-emerald-300",
    PNEUMONIA: "bg-rose-100 text-rose-800 border-rose-300",
    "PNEUMONIA (Bacterial)": "bg-orange-100 text-orange-800 border-orange-300",
    "PNEUMONIA (Viral)": "bg-purple-100 text-purple-800 border-purple-300",
};

// Subtype values that the backend filters directly via pneumonia_subtype field
const PNEUMONIA_SUBTYPES = new Set(["PNEUMONIA (Bacterial)", "PNEUMONIA (Viral)"]);

/** Returns the most specific label to display for an image. */
function displayLabel(meta: ImageMeta): string {
    return meta.pneumonia_subtype ?? meta.class_name;
}

interface ImageBrowserProps {
    modelPath: string;
    onModelPathChange: (value: string) => void;
    onPredict?: () => void;
    dataset?: DatasetName;
}

interface ThumbnailEntry {
    meta: ImageMeta;
    dataUrl: string | null;
    loading: boolean;
}

export function ImageBrowser({ modelPath, onModelPathChange, onPredict, dataset = "chest_Xray" }: ImageBrowserProps) {
    const [split, setSplit] = useState("test");
    const [classFilter, setClassFilter] = useState("");
    const [limit, setLimit] = useState(50);
    const [backend, setBackend] = useState<"auto" | "python" | "numba">("auto");

    const [images, setImages] = useState<ThumbnailEntry[]>([]);
    const [loadingImages, setLoadingImages] = useState(false);
    const [listError, setListError] = useState<string | null>(null);

    const [selectedPath, setSelectedPath] = useState<string | null>(null);
    const [predicting, setPredicting] = useState(false);
    const [prediction, setPrediction] = useState<XRayPredictResponse | null>(null);
    const [predError, setPredError] = useState<string | null>(null);

    const selectedMeta = selectedPath
        ? images.find((e) => e.meta.path === selectedPath)?.meta ?? null
        : null;

    // Abort controller for thumbnail fetches
    const abortRef = useRef<AbortController | null>(null);

    const loadImages = async () => {
        setLoadingImages(true);
        setListError(null);
        setImages([]);
        setSelectedPath(null);
        setPrediction(null);

        try {
            const isPneumoniaSubtype = PNEUMONIA_SUBTYPES.has(classFilter);
            const response = await fetchChestXrayImages({
                split,
                class_name: isPneumoniaSubtype ? "PNEUMONIA" : classFilter || null,
                pneumonia_subtype: isPneumoniaSubtype ? classFilter : null,
                limit,
            });

            // Initialize entries without thumbnails
            const entries: ThumbnailEntry[] = response.items.map((meta) => ({
                meta,
                dataUrl: null,
                loading: true,
            }));
            setImages(entries);

            // Fetch thumbnails lazily, 6 at a time
            const BATCH = 6;
            for (let i = 0; i < entries.length; i += BATCH) {
                const batch = entries.slice(i, i + BATCH);
                const results = await Promise.allSettled(
                    batch.map((e) => fetchThumbnail(e.meta.path, 160))
                );
                setImages((prev) => {
                    const next = [...prev];
                    results.forEach((r, j) => {
                        const idx = i + j;
                        if (r.status === "fulfilled") {
                            next[idx] = { ...next[idx], dataUrl: r.value.data_url, loading: false };
                        } else {
                            next[idx] = { ...next[idx], loading: false };
                        }
                    });
                    return next;
                });
            }
        } catch (e) {
            setListError(e instanceof Error ? e.message : "Failed to load images.");
        } finally {
            setLoadingImages(false);
        }
    };

    const runPredict = async (path: string) => {
        setSelectedPath(path);
        setPredicting(true);
        setPredError(null);
        setPrediction(null);
        try {
            const res = await predictChestXray({
                path,
                model_base_path: modelPath,
                backend_choice: backend,
            });
            setPrediction(res);
            onPredict?.();
        } catch (e) {
            setPredError(e instanceof Error ? e.message : "Prediction failed.");
        } finally {
            setPredicting(false);
        }
    };

    // Auto-load on mount
    useEffect(() => {
        loadImages();
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    return (
        <div className="space-y-4">
            {/* Controls */}
            <Card>
                <CardHeader>
                    <CardTitle className="flex items-center gap-2">
                        <ImageIcon className="h-4 w-4" />
                        Image Browser — Chest X-Ray
                    </CardTitle>
                    <CardDescription>
                        Browse the dataset splits, select an image, and run the model.
                    </CardDescription>
                </CardHeader>
                <CardContent className="space-y-4">
                    <ModelPicker value={modelPath} onChange={onModelPathChange} dataset={dataset} />

                    <div className="grid gap-4 sm:grid-cols-4">
                        <div className="grid gap-2">
                            <Label>Split</Label>
                            <Select
                                value={split}
                                options={SPLIT_OPTIONS}
                                onChange={(e) => setSplit(e.target.value)}
                            />
                        </div>
                        <div className="grid gap-2">
                            <Label>Class filter</Label>
                            <Select
                                value={classFilter}
                                options={CLASS_OPTIONS}
                                onChange={(e) => setClassFilter(e.target.value)}
                            />
                        </div>
                        <div className="grid gap-2">
                            <Label>Max images</Label>
                            <Input
                                type="number"
                                min={1}
                                max={500}
                                value={limit}
                                onChange={(e) =>
                                    setLimit(Math.min(500, Math.max(1, Number(e.target.value) || 50)))
                                }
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
                                onChange={(e) => setBackend(e.target.value as "auto" | "python" | "numba")}
                            />
                        </div>
                    </div>

                    <Button onClick={loadImages} disabled={loadingImages}>
                        {loadingImages ? (
                            <>
                                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                                Loading…
                            </>
                        ) : (
                            "Load Images"
                        )}
                    </Button>

                    {listError ? (
                        <div className="rounded-md border border-rose-300 bg-rose-100 px-3 py-2 text-sm text-rose-800">
                            {listError}
                        </div>
                    ) : null}
                </CardContent>
            </Card>

            {/* Grid + prediction panel */}
            {images.length > 0 ? (
                <div className="grid gap-4 xl:grid-cols-3">
                    {/* Thumbnail grid */}
                    <div className="xl:col-span-2">
                        <div
                            className="grid gap-2"
                            style={{ gridTemplateColumns: "repeat(auto-fill, minmax(140px, 1fr))" }}
                        >
                            {images.map(({ meta, dataUrl, loading }) => {
                                const isSelected = selectedPath === meta.path;
                                const label = displayLabel(meta);
                                const badgeClass = CLASS_COLORS[label] ?? CLASS_COLORS[meta.class_name] ?? "bg-muted text-muted-foreground";
                                return (
                                    <button
                                        key={meta.path}
                                        onClick={() => runPredict(meta.path)}
                                        className={`group relative rounded-lg border-2 transition-all overflow-hidden text-left
                                            ${isSelected ? "border-primary shadow-md" : "border-border hover:border-primary/50"}`}
                                    >
                                        <div className="aspect-square bg-black flex items-center justify-center">
                                            {loading ? (
                                                <Loader2 className="h-6 w-6 animate-spin text-muted-foreground" />
                                            ) : dataUrl ? (
                                                <img
                                                    src={dataUrl}
                                                    alt={meta.filename}
                                                    className="w-full h-full object-cover"
                                                />
                                            ) : (
                                                <ImageIcon className="h-8 w-8 text-muted-foreground" />
                                            )}
                                        </div>
                                        <div className="p-1.5 space-y-1">
                                            <p className="text-xs truncate text-muted-foreground">{meta.filename}</p>
                                            <span className={`inline-block text-xs px-1.5 py-0.5 rounded border font-medium ${badgeClass}`}>
                                                {label}
                                            </span>
                                        </div>
                                    </button>
                                );
                            })}
                        </div>
                    </div>

                    {/* Prediction result panel */}
                    <div className="space-y-4">
                        <Card>
                            <CardHeader>
                                <CardTitle className="flex items-center gap-2 text-base">
                                    <Sparkles className="h-4 w-4" />
                                    Prediction
                                </CardTitle>
                            </CardHeader>
                            <CardContent>
                                {!selectedPath ? (
                                    <p className="text-sm text-muted-foreground">
                                        Click an image to run the model.
                                    </p>
                                ) : predicting ? (
                                    <div className="flex items-center gap-2 text-sm text-muted-foreground">
                                        <Loader2 className="h-4 w-4 animate-spin" /> Running inference…
                                    </div>
                                ) : predError ? (
                                    <div className="rounded-md border border-rose-300 bg-rose-100 px-3 py-2 text-sm text-rose-800">
                                        {predError}
                                    </div>
                                ) : prediction ? (
                                    <div className="space-y-3">
                                        <div className="grid grid-cols-[120px_1fr] gap-3 items-start">
                                            <img
                                                src={prediction.preprocessed_image_data}
                                                alt="Preprocessed model input"
                                                className="w-[120px] h-[120px] rounded border border-border bg-black object-contain"
                                            />
                                            <div className="text-xs text-muted-foreground space-y-1">
                                                <p className="font-medium text-foreground">Model Input</p>
                                                <p>Letterboxed &amp; grayscale</p>
                                                <p className="font-mono mt-1">Backend: {prediction.backend}</p>
                                            </div>
                                        </div>

                                        {/* Ground truth with subtype */}
                                        {selectedMeta && (
                                            <div className="text-sm">
                                                <span className="text-muted-foreground">Ground truth: </span>
                                                <span className={`rounded px-2 py-0.5 text-xs border font-medium ${CLASS_COLORS[displayLabel(selectedMeta)] ?? "bg-muted"}`}>
                                                    {displayLabel(selectedMeta)}
                                                </span>
                                            </div>
                                        )}

                                        <div>
                                            <p className="text-sm font-medium">
                                                Predicted:{" "}
                                                <span
                                                    className={`rounded px-2 py-0.5 text-sm border font-bold ${CLASS_COLORS[prediction.predicted_class] ?? "bg-muted"
                                                        }`}
                                                >
                                                    {prediction.predicted_class}
                                                </span>
                                            </p>
                                            {prediction.predicted_class === "PNEUMONIA" && (
                                                <p className="mt-1 text-xs text-muted-foreground">
                                                    The model predicts binary NORMAL / PNEUMONIA.
                                                    Bacterial vs viral subtype is derived from the filename.
                                                </p>
                                            )}
                                        </div>

                                        <div className="space-y-2">
                                            {prediction.top_k.map((entry) => (
                                                <div key={entry.class_name}>
                                                    <div className="mb-1 flex justify-between text-xs text-muted-foreground">
                                                        <span>{entry.class_name}</span>
                                                        <span>{(entry.score * 100).toFixed(2)}%</span>
                                                    </div>
                                                    <Progress value={entry.score * 100} className="h-2" />
                                                </div>
                                            ))}
                                        </div>
                                    </div>
                                ) : null}
                            </CardContent>
                        </Card>
                    </div>
                </div>
            ) : null}
        </div>
    );
}
