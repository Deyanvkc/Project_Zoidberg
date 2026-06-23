import { useEffect, useState } from "react";
import { Database } from "lucide-react";
import { fetchDatasets } from "@/features/dataset/lib/dataset-api";
import type { DatasetInfo, DatasetName } from "@/shared/lib/types";

interface DatasetSelectorProps {
    value: DatasetName;
    onChange: (name: DatasetName) => void;
}

export function DatasetSelector({ value, onChange }: DatasetSelectorProps) {
    const [datasets, setDatasets] = useState<DatasetInfo[]>([]);

    useEffect(() => {
        fetchDatasets()
            .then(setDatasets)
            .catch(() => {
                // fallback – populate from known names so the UI never breaks
                setDatasets([
                    { name: "mnist", label: "MNIST (Handwritten Digits)", splits: ["train", "test"], classes: [] },
                    { name: "chest_Xray", label: "Chest X-Ray (Pneumonia)", splits: ["train", "val", "test"], classes: [] },
                ]);
            });
    }, []);

    return (
        <div className="flex items-center gap-2">
            <Database className="h-4 w-4 text-muted-foreground shrink-0" />
            <select
                value={value}
                onChange={(e) => onChange(e.target.value as DatasetName)}
                className="h-8 rounded-md border border-input bg-background px-2 py-1 text-sm ring-offset-background
                           focus:outline-none focus:ring-2 focus:ring-ring focus:ring-offset-2"
            >
                {datasets.map((ds) => (
                    <option key={ds.name} value={ds.name}>
                        {ds.label}
                    </option>
                ))}
            </select>
        </div>
    );
}
