import type { DatasetName } from "@/shared/lib/types";
import { EvaluateSection } from "@/features/evaluate/components/evaluate-section";
import { CheckpointsSection } from "@/features/checkpoints/components/checkpoints-section";

interface EvaluationPageProps {
    modelPath: string;
    onModelPathChange: (value: string) => void;
    dataset: DatasetName;
}

export function EvaluationPage({ modelPath, onModelPathChange, dataset }: EvaluationPageProps) {
    return (
        <section className="grid items-start gap-6 xl:grid-cols-3 2xl:grid-cols-4">
            <div className="xl:col-span-2 2xl:col-span-3">
                <EvaluateSection modelPath={modelPath} onModelPathChange={onModelPathChange} dataset={dataset} />
            </div>
            <div className="flex flex-col gap-6">
                <CheckpointsSection modelPath={modelPath} onSelectModelPath={onModelPathChange} />
            </div>
        </section>
    );
}
