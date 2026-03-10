import { EvaluateSection } from "@/features/evaluate/components/evaluate-section";
import { CheckpointsSection } from "@/features/checkpoints/components/checkpoints-section";

interface EvaluationPageProps {
    modelPath: string;
    onModelPathChange: (value: string) => void;
}

export function EvaluationPage({ modelPath, onModelPathChange }: EvaluationPageProps) {
    return (
        <section className="grid gap-6 xl:grid-cols-3 2xl:grid-cols-4">
            <div className="xl:col-span-2 2xl:col-span-3">
                <EvaluateSection modelPath={modelPath} onModelPathChange={onModelPathChange} />
            </div>
            <div>
                <CheckpointsSection modelPath={modelPath} onSelectModelPath={onModelPathChange} />
            </div>
        </section>
    );
}
