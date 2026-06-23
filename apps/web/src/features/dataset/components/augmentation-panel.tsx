import { useState, useEffect, useCallback } from "react";
import { Shuffle } from "lucide-react";
import { Button } from "@/shared/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/shared/ui/card";
import { Input } from "@/shared/ui/input";
import { Label } from "@/shared/ui/label";
import { Select } from "@/shared/ui/select";
import type { AugmentResponse, ClassCountResult } from "@/shared/lib/types";
import { augmentChestXray, fetchChestXrayCounts } from "@/features/dataset/lib/dataset-api";

const SPLIT_OPTIONS = [
    { value: "train", label: "Train" },
    { value: "val", label: "Validation" },
    { value: "test", label: "Test" },
];

const CLASS_OPTIONS = [
    { value: "NORMAL", label: "NORMAL" },
    { value: "PNEUMONIA", label: "PNEUMONIA" },
];

export function AugmentationPanel() {
    const [split, setSplit] = useState("train");
    const [className, setClassName] = useState("NORMAL");
    const [mutations, setMutations] = useState(2);
    const [flipH, setFlipH] = useState(true);
    const [flipV, setFlipV] = useState(false);
    const [flipD, setFlipD] = useState(false);

    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [result, setResult] = useState<AugmentResponse | null>(null);

    const [counts, setCounts] = useState<ClassCountResult[] | null>(null);
    const [countsLoading, setCountsLoading] = useState(false);

    const refreshCounts = useCallback(async (s: string) => {
        setCountsLoading(true);
        try {
            const data = await fetchChestXrayCounts(s);
            setCounts(data);
        } catch {
            // non-critical — silently ignore
        } finally {
            setCountsLoading(false);
        }
    }, []);

    useEffect(() => {
        refreshCounts(split);
    }, [split, refreshCounts]);

    const runAugmentation = async () => {
        setLoading(true);
        setError(null);
        setResult(null);
        try {
            const res = await augmentChestXray({
                split,
                class_name: className,
                mutations_per_image: mutations,
                flip_horizontal: flipH,
                flip_vertical: flipV,
                flip_diagonal: flipD,
            });
            setResult(res);
            // Refresh counts to reflect newly created files
            await refreshCounts(split);
        } catch (e) {
            setError(e instanceof Error ? e.message : "Augmentation failed.");
        } finally {
            setLoading(false);
        }
    };

    return (
        <Card>
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <Shuffle className="h-4 w-4" />
                    Data Augmentation
                </CardTitle>
                <CardDescription>
                    Generate flipped variants of images in a split. New files are written
                    alongside the originals with an <code>_aug_N</code> suffix.
                </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
                {/* Per-class counts table */}
                <div className="rounded-md border border-border overflow-hidden">
                    <div className="flex items-center justify-between bg-muted/60 px-3 py-2">
                        <span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                            Current counts — {split}
                        </span>
                        {countsLoading ? (
                            <span className="text-xs text-muted-foreground animate-pulse">Loading…</span>
                        ) : null}
                    </div>
                    <table className="w-full text-sm">
                        <thead>
                            <tr className="border-b border-border text-left text-xs text-muted-foreground">
                                <th className="px-3 py-1.5">Class</th>
                                <th className="px-3 py-1.5 text-right">Originals</th>
                                <th className="px-3 py-1.5 text-right">Augmented</th>
                                <th className="px-3 py-1.5 text-right">Total</th>
                            </tr>
                        </thead>
                        <tbody>
                            {counts
                                ? counts.map((row) => (
                                    <>
                                        <tr key={row.class_name} className="border-t border-border">
                                            <td className="px-3 py-2 font-medium">{row.class_name}</td>
                                            <td className="px-3 py-2 text-right tabular-nums">{row.originals}</td>
                                            <td className="px-3 py-2 text-right tabular-nums text-blue-600 dark:text-blue-400">
                                                {row.augmented > 0 ? `+${row.augmented}` : "—"}
                                            </td>
                                            <td className="px-3 py-2 text-right tabular-nums font-semibold">{row.total}</td>
                                        </tr>
                                        {row.subtypes?.map((sub) => (
                                            <tr key={sub.class_name} className="border-t border-border/40 bg-muted/20">
                                                <td className="py-1 pl-7 pr-3 text-xs text-muted-foreground">↳ {sub.class_name}</td>
                                                <td className="px-3 py-1 text-right text-xs tabular-nums text-muted-foreground">{sub.originals}</td>
                                                <td className="px-3 py-1 text-right text-xs tabular-nums text-blue-500 dark:text-blue-400">
                                                    {sub.augmented > 0 ? `+${sub.augmented}` : "—"}
                                                </td>
                                                <td className="px-3 py-1 text-right text-xs tabular-nums text-muted-foreground">{sub.total}</td>
                                            </tr>
                                        ))}
                                    </>
                                ))
                                : (
                                    <tr>
                                        <td colSpan={4} className="px-3 py-3 text-center text-muted-foreground text-xs">
                                            {countsLoading ? "Loading…" : "No data"}
                                        </td>
                                    </tr>
                                )}
                            {counts ? (
                                <tr className="border-t-2 border-border bg-muted/30 text-xs font-semibold text-muted-foreground">
                                    <td className="px-3 py-1.5">Total</td>
                                    <td className="px-3 py-1.5 text-right tabular-nums">
                                        {counts.reduce((s, r) => s + r.originals, 0)}
                                    </td>
                                    <td className="px-3 py-1.5 text-right tabular-nums text-blue-600 dark:text-blue-400">
                                        {(() => {
                                            const aug = counts.reduce((s, r) => s + r.augmented, 0);
                                            return aug > 0 ? `+${aug}` : "—";
                                        })()}
                                    </td>
                                    <td className="px-3 py-1.5 text-right tabular-nums">
                                        {counts.reduce((s, r) => s + r.total, 0)}
                                    </td>
                                </tr>
                            ) : null}
                        </tbody>
                    </table>
                </div>

                <div className="grid gap-4 sm:grid-cols-2">
                    <div className="grid gap-2">
                        <Label>Split</Label>
                        <Select
                            value={split}
                            options={SPLIT_OPTIONS}
                            onChange={(e) => setSplit(e.target.value)}
                        />
                    </div>
                    <div className="grid gap-2">
                        <Label>Class</Label>
                        <Select
                            value={className}
                            options={CLASS_OPTIONS}
                            onChange={(e) => setClassName(e.target.value)}
                        />
                    </div>
                </div>

                <div className="grid gap-2">
                    <Label>Mutations per image (1–20)</Label>
                    <Input
                        type="number"
                        min={1}
                        max={20}
                        value={mutations}
                        onChange={(e) =>
                            setMutations(Math.min(20, Math.max(1, Number(e.target.value) || 1)))
                        }
                    />
                </div>

                <div className="space-y-2">
                    <Label>Flip modes</Label>
                    <div className="flex flex-wrap gap-4">
                        {(
                            [
                                { key: "flipH", label: "Horizontal", value: flipH, set: setFlipH },
                                { key: "flipV", label: "Vertical", value: flipV, set: setFlipV },
                                { key: "flipD", label: "Diagonal (transpose)", value: flipD, set: setFlipD },
                            ] as const
                        ).map(({ key, label, value, set }) => (
                            <label key={key} className="inline-flex items-center gap-2 text-sm">
                                <input
                                    type="checkbox"
                                    checked={value}
                                    onChange={(e) => set(e.target.checked)}
                                />
                                {label}
                            </label>
                        ))}
                    </div>
                </div>

                <Button onClick={runAugmentation} disabled={loading || (!flipH && !flipV && !flipD)}>
                    {loading ? "Augmenting…" : "Run Augmentation"}
                </Button>

                {error ? (
                    <div className="rounded-md border border-rose-300 bg-rose-100 px-3 py-2 text-sm text-rose-800">
                        {error}
                    </div>
                ) : null}

                {result ? (
                    <div className="space-y-2 rounded-md border border-border p-4 text-sm">
                        <p className="font-medium">{result.message}</p>
                        <div className="grid grid-cols-3 gap-2 text-muted-foreground">
                            <span>Source images: <strong className="text-foreground">{result.source_images}</strong></span>
                            <span>Created: <strong className="text-foreground">{result.created}</strong></span>
                            <span>Skipped (exist): <strong className="text-foreground">{result.skipped}</strong></span>
                        </div>
                        {result.errors.length > 0 ? (
                            <details className="text-xs text-rose-700">
                                <summary>{result.errors.length} error(s)</summary>
                                <ul className="mt-1 list-disc pl-4 space-y-0.5">
                                    {result.errors.map((e, i) => (
                                        <li key={i}>{e}</li>
                                    ))}
                                </ul>
                            </details>
                        ) : null}
                    </div>
                ) : null}
            </CardContent>
        </Card>
    );
}
