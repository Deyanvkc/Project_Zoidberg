import { useEffect, useMemo, useState } from "react";
import { Activity, BarChart3, Cpu, FolderTree, Network, RefreshCw } from "lucide-react";
import type { LucideIcon } from "lucide-react";

import { Button } from "@/shared/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/shared/ui/card";
import { Input } from "@/shared/ui/input";
import { Label } from "@/shared/ui/label";
import { cn } from "@/shared/lib/cn";

import { fetchCheckpoints } from "@/features/checkpoints/lib/checkpoints-api";

interface CheckpointsSectionProps {
    modelPath: string;
    onSelectModelPath: (value: string) => void;
}

// The API returns absolute paths (.../checkpoints/<family>/<name>.json). We
// derive a model family from the folder segment after "checkpoints" so the
// list reads as "CNN / MLP / Baseline / ..." instead of run-on absolute paths.
interface Family {
    key: string;
    label: string;
    Icon: LucideIcon;
}

const FAMILIES: Family[] = [
    { key: "cnn", label: "CNN — Réseau convolutif", Icon: Cpu },
    { key: "mlp", label: "MLP — Perceptron multicouche", Icon: Network },
    { key: "baseline", label: "Baseline — Régression logistique", Icon: BarChart3 },
    { key: "hierarchical", label: "Cascade hiérarchique", Icon: Activity },
    { key: "som", label: "SOM — Carte auto-organisatrice", Icon: FolderTree },
    { key: "other", label: "Autres", Icon: FolderTree },
];

const toSlashes = (p: string) => p.replace(/\\/g, "/");

function familyKey(path: string): string {
    const parts = toSlashes(path).toLowerCase().split("/");
    const idx = parts.lastIndexOf("checkpoints");
    const folder = idx >= 0 && idx < parts.length - 2 ? parts[idx + 1] : "";
    const hay = folder || toSlashes(path).toLowerCase();
    if (hay.includes("cnn")) return "cnn";
    if (hay.includes("mlp")) return "mlp";
    if (hay.includes("baseline") || hay.includes("_lr") || hay.includes("logistic")) return "baseline";
    if (hay.includes("hierarch") || hay.includes("cascade")) return "hierarchical";
    if (hay.includes("som")) return "som";
    return "other";
}

const shortName = (path: string) =>
    toSlashes(path).split("/").pop()?.replace(/\.json$/i, "") ?? path;

// Robust against absolute (API) vs relative (default) paths: a checkpoint is
// the active model if its path (sans .json) equals or ends with the selection.
function isSelected(path: string, modelPath: string): boolean {
    const chk = toSlashes(path).replace(/\.json$/i, "").toLowerCase();
    const sel = toSlashes(modelPath).replace(/\.json$/i, "").toLowerCase();
    return chk === sel || chk.endsWith(`/${sel}`);
}

export function CheckpointsSection({ modelPath, onSelectModelPath }: CheckpointsSectionProps) {
    const [items, setItems] = useState<string[]>([]);
    const [search, setSearch] = useState("");
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);

    const loadCheckpoints = async () => {
        setLoading(true);
        setError(null);
        try {
            const response = await fetchCheckpoints();
            setItems(response.items);
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Impossible de charger les checkpoints.");
        } finally {
            setLoading(false);
        }
    };

    useEffect(() => {
        void loadCheckpoints();
    }, []);

    const groups = useMemo(() => {
        const q = search.toLowerCase();
        const filtered = items.filter(
            (item) => shortName(item).toLowerCase().includes(q) || toSlashes(item).toLowerCase().includes(q),
        );
        return FAMILIES.map((family) => ({
            family,
            entries: filtered.filter((item) => familyKey(item) === family.key),
        })).filter((group) => group.entries.length > 0);
    }, [items, search]);

    const total = items.length;

    return (
        <Card>
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <FolderTree className="h-4 w-4" />
                    Checkpoints
                    {total > 0 ? (
                        <span className="ml-1 rounded-full bg-muted px-2 py-0.5 text-xs font-medium text-muted-foreground tnum">
                            {total}
                        </span>
                    ) : null}
                </CardTitle>
                <CardDescription>
                    Modèles sauvegardés, regroupés par famille. Un clic définit le modèle actif pour l'entraînement,
                    l'évaluation et la prédiction.
                </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
                <div className="flex flex-wrap items-end gap-2">
                    <div className="min-w-[220px] flex-1 space-y-2">
                        <Label>Filtre</Label>
                        <Input
                            value={search}
                            onChange={(event) => setSearch(event.target.value)}
                            placeholder="Rechercher par nom (cnn, mlp, best…)"
                        />
                    </div>
                    <Button variant="outline" onClick={loadCheckpoints} disabled={loading}>
                        <RefreshCw className={cn("h-4 w-4", loading && "animate-spin")} />
                        {loading ? "Rafraîchissement" : "Rafraîchir"}
                    </Button>
                </div>

                {error ? (
                    <div className="rounded-md border border-rose-300 bg-rose-100 px-3 py-2 text-sm text-rose-800">{error}</div>
                ) : null}

                <div className="max-h-[34rem] min-h-[8rem] space-y-5 overflow-auto rounded-md border border-border p-3">
                    {groups.length === 0 ? (
                        <p className="px-2 py-3 text-sm text-muted-foreground">Aucun checkpoint trouvé.</p>
                    ) : (
                        groups.map(({ family, entries }) => (
                            <div key={family.key} className="space-y-1.5">
                                <div className="flex items-center gap-2 px-1 text-[11px] font-semibold uppercase tracking-wide text-muted-foreground">
                                    <family.Icon className="h-3.5 w-3.5" />
                                    {family.label}
                                    <span className="text-muted-foreground/70 tnum">({entries.length})</span>
                                </div>
                                {entries.map((path) => {
                                    const selected = isSelected(path, modelPath);
                                    return (
                                        <button
                                            key={path}
                                            type="button"
                                            title={path}
                                            className={cn(
                                                "flex w-full flex-col gap-0.5 rounded-md border px-3 py-2 text-left transition",
                                                selected
                                                    ? "border-primary bg-primary/10 text-primary"
                                                    : "border-border hover:border-primary/30 hover:bg-muted",
                                            )}
                                            onClick={() => onSelectModelPath(toSlashes(path).replace(/\.json$/i, ""))}
                                        >
                                            <span className="text-sm font-medium">{shortName(path)}</span>
                                            <span className="truncate font-mono text-[11px] text-muted-foreground">
                                                {toSlashes(path).split("/checkpoints/").pop() ?? path}
                                            </span>
                                        </button>
                                    );
                                })}
                            </div>
                        ))
                    )}
                </div>
            </CardContent>
        </Card>
    );
}
