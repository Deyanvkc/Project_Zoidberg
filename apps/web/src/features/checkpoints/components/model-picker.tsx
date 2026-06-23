import { useEffect, useRef, useState } from "react";
import { CheckCircle2, ChevronDown, FolderOpen } from "lucide-react";
import { fetchCheckpoints } from "@/features/checkpoints/lib/checkpoints-api";
import type { DatasetName } from "@/shared/lib/types";

/** Dataset-scoped default save paths */
export const DATASET_DEFAULTS: Record<DatasetName, string> = {
    mnist: "checkpoints/mnist_cnn",
    chest_Xray: "checkpoints/chest_xray_cnn",
};

interface ModelPickerProps {
    /** Current model path (without .json extension) */
    value: string;
    onChange: (path: string) => void;
    dataset?: DatasetName;
    /** Label shown above the picker — defaults to "Model checkpoint" */
    label?: string;
}

/**
 * Replaces the raw text <Input> for model paths.
 *
 * Shows the active path as a styled chip, plus a dropdown that lists all
 * available checkpoints fetched from the API, and a dataset-scoped default
 * shortcut at the top.
 */
export function ModelPicker({ value, onChange, dataset = "mnist", label = "Model checkpoint" }: ModelPickerProps) {
    const [checkpoints, setCheckpoints] = useState<string[]>([]);
    const [open, setOpen] = useState(false);
    const [loading, setLoading] = useState(false);
    const [customInput, setCustomInput] = useState(false);
    const ref = useRef<HTMLDivElement>(null);

    const defaultPath = DATASET_DEFAULTS[dataset];
    const displayValue = value || defaultPath;

    const loadCheckpoints = async () => {
        setLoading(true);
        try {
            const res = await fetchCheckpoints();
            setCheckpoints(res.items.map((p) => p.replace(/\.json$/, "")));
        } catch {
            /* non-fatal */
        } finally {
            setLoading(false);
        }
    };

    // Load on first open
    const handleOpen = () => {
        if (!open) void loadCheckpoints();
        setOpen((v) => !v);
        setCustomInput(false);
    };

    // Close on outside click
    useEffect(() => {
        if (!open) return;
        const handler = (e: MouseEvent) => {
            if (ref.current && !ref.current.contains(e.target as Node)) {
                setOpen(false);
                setCustomInput(false);
            }
        };
        document.addEventListener("mousedown", handler);
        return () => document.removeEventListener("mousedown", handler);
    }, [open]);

    const select = (path: string) => {
        onChange(path);
        setOpen(false);
        setCustomInput(false);
    };

    // Build option list: dataset default first (if not already in list), then all checkpoints
    const options: Array<{ path: string; isDefault: boolean }> = [];
    if (!checkpoints.includes(defaultPath)) {
        options.push({ path: defaultPath, isDefault: true });
    }
    for (const cp of checkpoints) {
        options.push({ path: cp, isDefault: cp === defaultPath });
    }

    return (
        <div className="grid gap-1.5">
            <label className="text-sm font-medium leading-none">{label}</label>
            <div ref={ref} className="relative">
                {/* Trigger button */}
                <button
                    type="button"
                    onClick={handleOpen}
                    className="flex w-full items-center gap-2 rounded-md border border-input bg-background px-3 py-2 text-sm
                               ring-offset-background transition-colors hover:bg-muted focus:outline-none focus:ring-2
                               focus:ring-ring focus:ring-offset-2"
                >
                    <FolderOpen className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
                    <span className="flex-1 truncate text-left font-mono text-xs">
                        {displayValue}
                        <span className="text-muted-foreground">.json</span>
                    </span>
                    {value === defaultPath || value === "" ? (
                        <span className="shrink-0 rounded-full bg-primary/10 px-1.5 py-0.5 text-[10px] font-medium text-primary">
                            default
                        </span>
                    ) : null}
                    <ChevronDown className={`h-3.5 w-3.5 shrink-0 text-muted-foreground transition-transform ${open ? "rotate-180" : ""}`} />
                </button>

                {/* Dropdown */}
                {open ? (
                    <div className="absolute left-0 right-0 top-[calc(100%+4px)] z-50 rounded-md border border-border
                                    bg-card shadow-lg">
                        {/* Dataset shortcut bar */}
                        <div className="flex flex-wrap gap-1.5 border-b border-border px-2 py-2">
                            {(Object.entries(DATASET_DEFAULTS) as [DatasetName, string][]).map(([ds, path]) => (
                                <button
                                    key={ds}
                                    type="button"
                                    onClick={() => select(path)}
                                    className={`rounded-full border px-2 py-0.5 text-xs font-medium transition-colors
                                        ${path === displayValue
                                            ? "border-primary bg-primary/10 text-primary"
                                            : "border-border bg-background text-muted-foreground hover:border-primary/40 hover:text-foreground"
                                        }`}
                                >
                                    {ds === "mnist" ? "MNIST default" : "Chest X-Ray default"}
                                </button>
                            ))}
                            <button
                                type="button"
                                onClick={() => { setCustomInput(true); }}
                                className="rounded-full border border-border bg-background px-2 py-0.5 text-xs
                                           text-muted-foreground hover:border-primary/40 hover:text-foreground transition-colors"
                            >
                                + custom path
                            </button>
                        </div>

                        {/* Custom input */}
                        {customInput ? (
                            <form
                                className="flex gap-2 px-2 py-2 border-b border-border"
                                onSubmit={(e) => {
                                    e.preventDefault();
                                    const fd = new FormData(e.currentTarget);
                                    const v = (fd.get("custom") as string).replace(/\.json$/, "").trim();
                                    if (v) select(v);
                                }}
                            >
                                <input
                                    name="custom"
                                    autoFocus
                                    defaultValue={displayValue}
                                    placeholder="checkpoints/my_model"
                                    className="flex-1 rounded border border-input bg-background px-2 py-1 font-mono text-xs
                                               focus:outline-none focus:ring-2 focus:ring-ring"
                                />
                                <button type="submit" className="rounded bg-primary px-2 py-1 text-xs font-medium text-primary-foreground">
                                    Use
                                </button>
                            </form>
                        ) : null}

                        {/* Checkpoint list */}
                        <div className="max-h-56 overflow-y-auto py-1">
                            {loading ? (
                                <p className="px-3 py-2 text-xs text-muted-foreground">Loading checkpoints…</p>
                            ) : options.length === 0 ? (
                                <p className="px-3 py-2 text-xs text-muted-foreground">No checkpoints found.</p>
                            ) : (
                                options.map(({ path, isDefault }) => {
                                    const active = path === displayValue;
                                    return (
                                        <button
                                            key={path}
                                            type="button"
                                            onClick={() => select(path)}
                                            className={`flex w-full items-center gap-2 px-3 py-1.5 text-left text-xs transition-colors
                                                ${active
                                                    ? "bg-primary/10 text-primary"
                                                    : "text-foreground hover:bg-muted"
                                                }`}
                                        >
                                            {active
                                                ? <CheckCircle2 className="h-3 w-3 shrink-0 text-primary" />
                                                : <span className="h-3 w-3 shrink-0" />
                                            }
                                            <span className="flex-1 truncate font-mono">{path}</span>
                                            {isDefault ? (
                                                <span className="shrink-0 rounded-full bg-primary/10 px-1.5 text-[10px] font-medium text-primary">
                                                    default
                                                </span>
                                            ) : null}
                                        </button>
                                    );
                                })
                            )}
                        </div>
                    </div>
                ) : null}
            </div>
        </div>
    );
}
