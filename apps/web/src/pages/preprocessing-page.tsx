import { useEffect, useState, useCallback } from "react";
import type { DatasetName, ResolutionStats, PreprocessResponse } from "@/shared/lib/types";
import { AugmentationPanel } from "@/features/dataset/components/augmentation-panel";
import { fetchResolutionStats, preprocessChestXray } from "@/features/dataset/lib/dataset-api";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/shared/ui/card";
import { Badge } from "@/shared/ui/badge";
import { Input } from "@/shared/ui/input";
import { Label } from "@/shared/ui/label";
import { Button } from "@/shared/ui/button";
import { ScanLine, Ruler, Play } from "lucide-react";

interface PreprocessingPageProps {
    dataset: DatasetName;
}

// ---------------------------------------------------------------------------
// Static pipeline description — always visible, content adapts per dataset
// ---------------------------------------------------------------------------

const MNIST_STEPS = [
    { label: "Read IDX binary", detail: "train-images.idx3-ubyte / t10k-images.idx3-ubyte" },
    { label: "Unpack pixels", detail: "Raw uint8 → shape (N, 28, 28)" },
    { label: "Normalise", detail: "Divide by 255 → float32 in [0, 1]" },
    { label: "Reshape to tensor", detail: "[1][28][28] — 1 grayscale channel" },
];

function xraySteps(tw: number, th: number) {
    return [
        { label: "Preprocess (offline)", detail: `Run "Preprocess Dataset" below — images saved to data/chest_Xray/pre_processed/ at ${tw} × ${th}` },
        { label: "Load from pre_processed/", detail: "Training reads from pre_processed/ automatically (falls back to raw if not yet preprocessed)" },
        { label: "Normalise at runtime", detail: "Divide by 255 → float32 in [0, 1]" },
        { label: "Reshape to tensor", detail: `[1][${th}][${tw}] — 1 grayscale channel` },
    ];
}

function PipelineTable({ steps }: { steps: { label: string; detail: string }[] }) {
    return (
        <ol className="space-y-1.5">
            {steps.map((s, i) => (
                <li key={i} className="flex items-start gap-3 text-sm">
                    <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-primary/15 text-[11px] font-bold text-primary">
                        {i + 1}
                    </span>
                    <span>
                        <span className="font-medium text-foreground">{s.label}</span>
                        <span className="ml-2 text-muted-foreground">{s.detail}</span>
                    </span>
                </li>
            ))}
        </ol>
    );
}

// ---------------------------------------------------------------------------
// Shared stat cell
// ---------------------------------------------------------------------------

function StatCell({ label, value }: { label: string; value: string | number }) {
    return (
        <div className="flex flex-col gap-0.5">
            <span className="text-[11px] text-muted-foreground uppercase tracking-wide">{label}</span>
            <span className="text-sm font-semibold tabular-nums">{value}</span>
        </div>
    );
}

// ---------------------------------------------------------------------------
// Resolution stats panel (whole-dataset median, chest_Xray only)
// ---------------------------------------------------------------------------

function ResolutionStatsPanel() {
    const [stats, setStats] = useState<ResolutionStats | null>(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);

    const load = useCallback(async () => {
        setLoading(true);
        setError(null);
        try {
            setStats(await fetchResolutionStats());
        } catch (e) {
            setError(e instanceof Error ? e.message : "Failed to load resolution stats.");
        } finally {
            setLoading(false);
        }
    }, []);

    useEffect(() => { void load(); }, [load]);

    return (
        <Card>
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <Ruler className="h-4 w-4" />
                    Dataset Resolution
                </CardTitle>
                <CardDescription>
                    Median image dimensions across all splits (train + val + test combined).
                    Use these values to pick an appropriate preprocessing target resolution below.
                </CardDescription>
            </CardHeader>
            <CardContent className="space-y-5">
                {loading && (
                    <p className="text-sm text-muted-foreground animate-pulse">
                        Scanning image headers…
                    </p>
                )}
                {error && (
                    <p className="text-sm text-destructive">{error}</p>
                )}
                {stats && !loading && (
                    <div className="space-y-4">
                        {/* Combined stats */}
                        <div className="rounded-md border border-border bg-muted/30 p-3 space-y-3">
                            <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                                All classes — {stats.count.toLocaleString()} images
                            </p>
                            <div className="grid grid-cols-2 gap-x-6 gap-y-2 sm:grid-cols-4">
                                <StatCell label="Median W" value={stats.median_w} />
                                <StatCell label="Median H" value={stats.median_h} />
                                <StatCell label="Min W×H" value={`${stats.min_w}×${stats.min_h}`} />
                                <StatCell label="Max W×H" value={`${stats.max_w}×${stats.max_h}`} />
                            </div>
                            <p className="text-xs text-muted-foreground">
                                Median pixel count:{" "}
                                <span className="font-medium">{stats.median_pixels.toLocaleString()}</span>
                                {" "}px² ≈{" "}
                                <span className="font-medium">
                                    {Math.round(Math.sqrt(stats.median_pixels))} × {Math.round(Math.sqrt(stats.median_pixels))}
                                </span>
                                {" "}if square
                            </p>
                        </div>

                        {/* Per-class breakdown */}
                        <div className="grid gap-3 sm:grid-cols-2">
                            {stats.per_class.map((cls) => (
                                <div key={cls.class_name} className="rounded-md border border-border p-3 space-y-2">
                                    <p className="text-xs font-semibold">{cls.class_name} — {cls.count.toLocaleString()} images</p>
                                    <div className="grid grid-cols-2 gap-x-4 gap-y-1 text-xs">
                                        <span className="text-muted-foreground">Median</span>
                                        <span className="font-medium tabular-nums">{cls.median_w} × {cls.median_h}</span>
                                        <span className="text-muted-foreground">Min</span>
                                        <span className="font-medium tabular-nums">{cls.min_w} × {cls.min_h}</span>
                                        <span className="text-muted-foreground">Max</span>
                                        <span className="font-medium tabular-nums">{cls.max_w} × {cls.max_h}</span>
                                    </div>
                                </div>
                            ))}
                        </div>
                    </div>
                )}
            </CardContent>
        </Card>
    );
}

// ---------------------------------------------------------------------------
// Preprocess action panel (chest_Xray only)
// ---------------------------------------------------------------------------

const DEFAULT_PREPROCESS_SIZE = 64;

function PreprocessPanel({ onTargetChange }: { onTargetChange?: (w: number, h: number) => void }) {
    const [targetW, setTargetW] = useState(DEFAULT_PREPROCESS_SIZE);
    const [targetH, setTargetH] = useState(DEFAULT_PREPROCESS_SIZE);
    const [rawW, setRawW] = useState(String(DEFAULT_PREPROCESS_SIZE));
    const [rawH, setRawH] = useState(String(DEFAULT_PREPROCESS_SIZE));
    const [running, setRunning] = useState(false);
    const [result, setResult] = useState<PreprocessResponse | null>(null);
    const [error, setError] = useState<string | null>(null);

    const commitW = () => {
        const n = Math.max(16, parseInt(rawW, 10) || targetW);
        setRawW(String(n));
        setTargetW(n);
        onTargetChange?.(n, targetH);
    };
    const commitH = () => {
        const n = Math.max(16, parseInt(rawH, 10) || targetH);
        setRawH(String(n));
        setTargetH(n);
        onTargetChange?.(targetW, n);
    };

    const handlePreprocess = async () => {
        setRunning(true);
        setError(null);
        setResult(null);
        try {
            const res = await preprocessChestXray({ target_w: targetW, target_h: targetH });
            setResult(res);
        } catch (e) {
            setError(e instanceof Error ? e.message : "Preprocessing failed.");
        } finally {
            setRunning(false);
        }
    };

    return (
        <Card>
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <Play className="h-4 w-4" />
                    Preprocess Dataset
                </CardTitle>
                <CardDescription>
                    Convert all raw Chest X-Ray images (train / val / test) to grayscale and
                    letterbox-resize them to the chosen dimensions. Output is saved to{" "}
                    <code className="rounded bg-muted px-1 py-0.5 text-xs">data/chest_Xray/pre_processed/</code>.
                    Training will automatically use these images instead of the raw files.
                </CardDescription>
            </CardHeader>
            <CardContent className="space-y-5">
                {/* Resolution inputs */}
                <div className="space-y-3">
                    <p className="text-sm font-semibold">Target resolution</p>
                    <p className="text-xs text-muted-foreground">
                        Images are letterbox-resized to fit inside this box — aspect ratio is
                        preserved and any empty space is filled with black. Minimum 16 px.
                    </p>
                    <div className="flex flex-wrap items-center gap-3">
                        <div className="flex items-center gap-2">
                            <Label htmlFor="pre-target-w" className="w-5 shrink-0 text-sm">W</Label>
                            <Input
                                id="pre-target-w"
                                type="number"
                                min={16}
                                className="w-24"
                                value={rawW}
                                onChange={(e) => setRawW(e.target.value)}
                                onBlur={commitW}
                            />
                        </div>
                        <span className="text-muted-foreground">×</span>
                        <div className="flex items-center gap-2">
                            <Label htmlFor="pre-target-h" className="w-5 shrink-0 text-sm">H</Label>
                            <Input
                                id="pre-target-h"
                                type="number"
                                min={16}
                                className="w-24"
                                value={rawH}
                                onChange={(e) => setRawH(e.target.value)}
                                onBlur={commitH}
                            />
                        </div>
                        <Badge variant="secondary" className="ml-auto">
                            {targetW} × {targetH} px
                        </Badge>
                    </div>
                </div>

                <Button onClick={handlePreprocess} disabled={running}>
                    <Play className="h-4 w-4" />
                    {running ? "Preprocessing…" : "Preprocess Dataset"}
                </Button>

                {error && (
                    <p className="text-sm text-destructive">{error}</p>
                )}

                {result && (
                    <div className="rounded-md border border-border bg-muted/30 p-4 space-y-3">
                        <p className="text-sm font-semibold text-foreground">{result.message}</p>
                        <div className="grid grid-cols-2 gap-x-6 gap-y-2 sm:grid-cols-4">
                            <StatCell label="Target W" value={result.target_w} />
                            <StatCell label="Target H" value={result.target_h} />
                            <StatCell label="Total written" value={result.total_written.toLocaleString()} />
                            <StatCell label="Errors" value={result.errors.length} />
                        </div>
                        <div className="grid gap-2 sm:grid-cols-3">
                            {Object.entries(result.splits).map(([split, count]) => (
                                <div key={split} className="rounded border border-border bg-background px-3 py-2 text-xs">
                                    <span className="font-semibold capitalize">{split}</span>
                                    <span className="ml-2 text-muted-foreground">{count.toLocaleString()} images</span>
                                </div>
                            ))}
                        </div>
                        {result.errors.length > 0 && (
                            <details className="text-xs">
                                <summary className="cursor-pointer text-destructive">
                                    {result.errors.length} error(s)
                                </summary>
                                <ul className="mt-1 space-y-0.5 pl-3 text-destructive">
                                    {result.errors.slice(0, 20).map((e, i) => (
                                        <li key={i}>{e}</li>
                                    ))}
                                </ul>
                            </details>
                        )}
                    </div>
                )}
            </CardContent>
        </Card>
    );
}

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

export function PreprocessingPage({ dataset }: PreprocessingPageProps) {
    const [preprocessTargetW, setPreprocessTargetW] = useState(DEFAULT_PREPROCESS_SIZE);
    const [preprocessTargetH, setPreprocessTargetH] = useState(DEFAULT_PREPROCESS_SIZE);

    return (
        <div className="flex flex-col gap-6">
            {/* ── Normalisation pipeline card ─────────────────────────────── */}
            <Card>
                <CardHeader>
                    <CardTitle className="flex items-center gap-2">
                        <ScanLine className="h-4 w-4" />
                        Normalisation Pipeline
                    </CardTitle>
                    <CardDescription>
                        How raw images are transformed into float tensors before entering the network.
                    </CardDescription>
                </CardHeader>
                <CardContent>
                    {dataset === "mnist" ? (
                        <div className="space-y-4">
                            <div className="flex flex-wrap gap-2">
                                <Badge variant="secondary">28 × 28 px</Badge>
                                <Badge variant="secondary">Grayscale</Badge>
                                <Badge variant="secondary">float32 [0, 1]</Badge>
                                <Badge variant="secondary">IDX binary format</Badge>
                            </div>
                            <PipelineTable steps={MNIST_STEPS} />
                            <p className="text-xs text-muted-foreground">
                                MNIST images are already uniform in size and resolution — no letterboxing
                                is needed. Augmentation is not used for this dataset.
                            </p>
                        </div>
                    ) : (
                        <div className="space-y-3">
                            <div className="flex flex-wrap gap-2">
                                <Badge variant="secondary">{preprocessTargetW} × {preprocessTargetH} px</Badge>
                                <Badge variant="secondary">Grayscale</Badge>
                                <Badge variant="secondary">float32 [0, 1]</Badge>
                                <Badge variant="secondary">Letterbox (no stretch)</Badge>
                                <Badge variant="secondary">Offline preprocessing</Badge>
                            </div>
                            <PipelineTable steps={xraySteps(preprocessTargetW, preprocessTargetH)} />
                        </div>
                    )}
                </CardContent>
            </Card>

            {dataset === "chest_Xray" ? (
                <>
                    <ResolutionStatsPanel />
                    <PreprocessPanel
                        onTargetChange={(w: number, h: number) => {
                            setPreprocessTargetW(w);
                            setPreprocessTargetH(h);
                        }}
                    />
                    <AugmentationPanel />
                </>
            ) : (
                <Card>
                    <CardContent className="py-8 text-center text-sm text-muted-foreground">
                        Data augmentation and preprocessing are only available for the{" "}
                        <strong>Chest X-Ray</strong> dataset. Switch the dataset selector in the
                        header to access those features.
                    </CardContent>
                </Card>
            )}
        </div>
    );
}
