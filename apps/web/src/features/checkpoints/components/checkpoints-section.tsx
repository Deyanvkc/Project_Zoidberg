import { useEffect, useMemo, useState } from "react";
import { FolderTree, RefreshCw } from "lucide-react";

import { Button } from "@/shared/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/shared/ui/card";
import { Input } from "@/shared/ui/input";
import { Label } from "@/shared/ui/label";

import { fetchCheckpoints } from "@/features/checkpoints/lib/checkpoints-api";

interface CheckpointsSectionProps {
    modelPath: string;
    onSelectModelPath: (value: string) => void;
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

    const filtered = useMemo(
        () => items.filter((item) => item.toLowerCase().includes(search.toLowerCase())),
        [items, search],
    );

    return (
        <Card>
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <FolderTree className="h-4 w-4" />
                    Checkpoints
                </CardTitle>
                <CardDescription>Parcours les checkpoints disponibles et sélectionne celui utilisé par les pages du dashboard.</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
                <div className="flex flex-wrap items-end gap-2">
                    <div className="min-w-[220px] flex-1 space-y-2">
                        <Label>Filtre</Label>
                        <Input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Rechercher un checkpoint" />
                    </div>
                    <Button variant="outline" onClick={loadCheckpoints} disabled={loading}>
                        <RefreshCw className="h-4 w-4" />
                        {loading ? "Rafraîchissement" : "Rafraîchir"}
                    </Button>
                </div>

                {error ? (
                    <div className="rounded-md border border-rose-300 bg-rose-100 px-3 py-2 text-sm text-rose-800">{error}</div>
                ) : null}

                <div className="max-h-[32rem] min-h-[8rem] space-y-2 overflow-auto rounded-md border border-border p-2">
                    {filtered.length === 0 ? (
                        <p className="px-2 py-3 text-sm text-muted-foreground">Aucun checkpoint trouvé.</p>
                    ) : (
                        filtered.map((path) => {
                            const selected = path === `${modelPath}.json` || path === modelPath;
                            return (
                                <button
                                    key={path}
                                    type="button"
                                    className={`w-full rounded-md border px-3 py-2 text-left text-sm transition ${selected
                                            ? "border-primary bg-primary/10 text-primary"
                                            : "border-border hover:border-primary/30 hover:bg-muted"
                                        }`}
                                    onClick={() => onSelectModelPath(path.replace(/\.json$/, ""))}
                                >
                                    {path}
                                </button>
                            );
                        })
                    )}
                </div>
            </CardContent>
        </Card>
    );
}
