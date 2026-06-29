import { useEffect, useRef, useState, useCallback } from "react";
import { Network } from "lucide-react";

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/shared/ui/card";
import { Button } from "@/shared/ui/button";
import type { NetworkInfo, NetworkLayerInfo } from "@/shared/lib/types";
import { fetchNetworkInfo } from "@/features/predict/lib/predict-api";

/* ─────────────────────────────────────────────────────── helpers ── */

function lerp(a: number, b: number, t: number) {
    return a + (b - a) * t;
}

/** Map normalised [0,1] value to an HSL colour.
 *  0 → cool blue (#3b82f6)  0.5 → dark background  1 → warm amber (#f59e0b)
 */
function valueToColor(v: number): string {
    if (v <= 0.5) {
        const t = v / 0.5;
        const r = Math.round(lerp(59, 17, t));
        const g = Math.round(lerp(130, 24, t));
        const b = Math.round(lerp(246, 39, t));
        return `rgb(${r},${g},${b})`;
    } else {
        const t = (v - 0.5) / 0.5;
        const r = Math.round(lerp(17, 245, t));
        const g = Math.round(lerp(24, 158, t));
        const b = Math.round(lerp(39, 11, t));
        return `rgb(${r},${g},${b})`;
    }
}

/* ─────────────────────────────────────── filter heatmap canvas ── */

interface FilterCanvasProps {
    kernel: number[][];
    size?: number;
}

function FilterCanvas({ kernel, size = 36 }: FilterCanvasProps) {
    const ref = useRef<HTMLCanvasElement>(null);

    useEffect(() => {
        const canvas = ref.current;
        if (!canvas) return;
        const rows = kernel.length;
        if (rows === 0) return;
        const cols = kernel[0].length;
        canvas.width = cols;
        canvas.height = rows;
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        const img = ctx.createImageData(cols, rows);
        for (let y = 0; y < rows; y++) {
            for (let x = 0; x < cols; x++) {
                const v = kernel[y][x];
                const color = valueToColor(v);
                const match = color.match(/rgb\((\d+),(\d+),(\d+)\)/);
                const idx = (y * cols + x) * 4;
                if (match) {
                    img.data[idx] = parseInt(match[1]);
                    img.data[idx + 1] = parseInt(match[2]);
                    img.data[idx + 2] = parseInt(match[3]);
                    img.data[idx + 3] = 255;
                }
            }
        }
        ctx.putImageData(img, 0, 0);
    }, [kernel]);

    return (
        <canvas
            ref={ref}
            title="Filtre de convolution : bleu = poids faible, orange = poids fort"
            style={{
                width: size,
                height: size,
                imageRendering: "pixelated",
                borderRadius: 3,
                display: "block",
            }}
        />
    );
}

/* ─────────────────────────────────────────── layer block ── */

interface LayerBlockProps {
    layer: NetworkLayerInfo;
    index: number;
    lit: boolean;
}

function layerLabel(layer: NetworkLayerInfo): string {
    switch (layer.type) {
        case "ConvolutionalLayer":
            return `Conv ${layer.nb_filters}×${layer.filter_size}²`;
        case "PoolingLayer":
            return `Pool ${layer.pool_size}${layer.stride && layer.stride !== layer.pool_size ? `/${layer.stride}` : ""}`;
        case "ReLULayer":
            return "ReLU";
        case "FlattenLayer":
            return "Flatten";
        case "FullyConnectedLayer":
            return `FC ${layer.input_size}→${layer.output_size}`;
        default:
            return layer.type;
    }
}

function LayerBlock({ layer, index, lit }: LayerBlockProps) {
    const isConv = layer.type === "ConvolutionalLayer";
    const filters = layer.filters ?? [];

    return (
        <div
            className="flex flex-col items-center gap-2"
            style={{ transition: "opacity 300ms", opacity: lit ? 1 : 0.45 }}
        >
            {/* glow ring when lit */}
            <div
                className="relative flex flex-col items-center rounded-lg border p-2 text-center"
                style={{
                    minWidth: 72,
                    borderColor: lit ? "hsl(var(--primary))" : "hsl(var(--border))",
                    background: lit ? "hsl(var(--primary) / 0.08)" : "hsl(var(--muted) / 0.4)",
                    boxShadow: lit ? "0 0 10px 2px hsl(var(--primary) / 0.25)" : "none",
                    transition: "border-color 300ms, box-shadow 300ms, background 300ms",
                }}
            >
                <span className="mb-1 text-[10px] font-mono text-muted-foreground">#{index + 1}</span>
                <span className="text-xs font-semibold leading-tight text-foreground">{layerLabel(layer)}</span>
                {isConv && filters.length > 0 && (
                    <div
                        className="mt-2 flex flex-wrap justify-center gap-[3px]"
                        style={{ maxWidth: 160 }}
                    >
                        {filters.slice(0, 16).map((kernel, ki) => (
                            <FilterCanvas key={ki} kernel={kernel} size={28} />
                        ))}
                        {filters.length > 16 && (
                            <span className="w-full text-center text-[9px] text-muted-foreground">
                                +{filters.length - 16} more
                            </span>
                        )}
                    </div>
                )}
                {layer.type === "FullyConnectedLayer" && (
                    <span className="mt-1 text-[9px] text-muted-foreground font-mono">
                        {layer.input_size} → {layer.output_size}
                    </span>
                )}
                {layer.type === "PoolingLayer" && (
                    <span className="mt-1 text-[9px] text-muted-foreground font-mono">
                        {layer.pooling_mode ?? "max"}
                    </span>
                )}
            </div>

            {/* connector arrow (not after last) */}
        </div>
    );
}

/* ─────────────────────────────────────── main component ── */

interface NetworkVisualizerProps {
    modelPath: string;
    backend: "auto" | "python" | "numba";
    /** When this increments a new forward-pass animation fires */
    animateTick: number;
    /** Card title — defaults to a model-agnostic label. */
    title?: string;
}

export function NetworkVisualizer({ modelPath, backend, animateTick, title }: NetworkVisualizerProps) {
    const [networkInfo, setNetworkInfo] = useState<NetworkInfo | null>(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [litLayer, setLitLayer] = useState<number | null>(null);
    const animRef = useRef<ReturnType<typeof setTimeout> | null>(null);

    const load = useCallback(async () => {
        if (!modelPath.trim()) return;
        setLoading(true);
        setError(null);
        try {
            const info = await fetchNetworkInfo({
                model_base_path: modelPath,
                backend_choice: backend,
                force_reload: false,
            });
            setNetworkInfo(info);
        } catch (e) {
            setError(e instanceof Error ? e.message : "Impossible de charger l'architecture du réseau.");
        } finally {
            setLoading(false);
        }
    }, [modelPath, backend]);

    // Load on mount + when modelPath/backend change
    useEffect(() => {
        load();
    }, [load]);

    // Animate forward pass whenever animateTick changes (i.e. Predict was pressed)
    useEffect(() => {
        if (animateTick === 0 || !networkInfo) return;
        const layers = networkInfo.layers;
        if (layers.length === 0) return;

        // Clear any running animation
        if (animRef.current) clearTimeout(animRef.current);
        setLitLayer(null);

        let idx = 0;
        const step = () => {
            setLitLayer(idx);
            if (idx < layers.length - 1) {
                animRef.current = setTimeout(() => {
                    idx++;
                    step();
                }, 320);
            } else {
                // Hold last layer lit for a moment then clear
                animRef.current = setTimeout(() => setLitLayer(null), 900);
            }
        };
        step();
        return () => {
            if (animRef.current) clearTimeout(animRef.current);
        };
    }, [animateTick, networkInfo]);

    return (
        <Card>
            <CardHeader className="pb-3">
                <CardTitle className="flex items-center gap-2 text-sm">
                    <Network className="h-4 w-4" />
                    {title ?? "Architecture du réseau"}
                </CardTitle>
                <CardDescription className="text-xs">
                    Visualisation couche par couche du modèle actif. Pour un CNN, les filtres de
                    convolution sont affichés en cartes de chaleur : bleu = poids faible, orange = poids fort.
                </CardDescription>
            </CardHeader>
            <CardContent>
                {loading && (
                    <p className="text-xs text-muted-foreground animate-pulse">Chargement de l'architecture du réseau...</p>
                )}
                {error && (
                    <div className="rounded-md border border-rose-300 bg-rose-100 px-3 py-2 text-xs text-rose-800">
                        {error}
                    </div>
                )}
                {!loading && !error && !networkInfo && (
                    <p className="text-xs text-muted-foreground">Aucun modèle chargé pour le moment.</p>
                )}
                {networkInfo && (
                    <div className="space-y-3">
                        <p className="text-[10px] font-mono text-muted-foreground">
                            moteur : {networkInfo.backend} · {networkInfo.layers.length} couches
                        </p>
                        {/* Horizontal scrollable layer strip */}
                        <div className="flex items-start gap-1 overflow-x-auto pb-2">
                            {networkInfo.layers.map((layer, i) => (
                                <div key={i} className="flex items-start gap-1 shrink-0">
                                    <LayerBlock
                                        layer={layer}
                                        index={i}
                                        lit={litLayer === null ? true : litLayer === i}
                                    />
                                    {i < networkInfo.layers.length - 1 && (
                                        <div
                                            className="self-center shrink-0 text-muted-foreground"
                                            style={{
                                                opacity: litLayer === null ? 0.35 : litLayer >= i ? 0.9 : 0.2,
                                                transition: "opacity 300ms",
                                                paddingTop: 2,
                                                fontSize: 16,
                                            }}
                                        >
                                            →
                                        </div>
                                    )}
                                </div>
                            ))}
                        </div>
                        <div className="flex items-center gap-3 pt-1">
                            <Button variant="outline" size="sm" onClick={load} disabled={loading} className="text-xs h-7">
                                Recharger les poids
                            </Button>
                            <span className="text-[10px] text-muted-foreground">
                                Les poids sont rechargés automatiquement quand le chemin du modèle change.
                            </span>
                        </div>
                    </div>
                )}
            </CardContent>
        </Card>
    );
}
