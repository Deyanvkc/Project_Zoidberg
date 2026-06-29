import { useModel } from "@/app/model-context";
import { EvaluateSection } from "@/features/evaluate/components/evaluate-section";
import { CheckpointsSection } from "@/features/checkpoints/components/checkpoints-section";

export function EvaluationPage() {
    const { modelPath, setModelPath } = useModel();
    return (
        <section className="grid items-start gap-6 xl:grid-cols-3 2xl:grid-cols-4">
            <div className="xl:col-span-2 2xl:col-span-3">
                <EvaluateSection modelPath={modelPath} onModelPathChange={setModelPath} />
            </div>
            <div className="flex flex-col gap-6">
                <CheckpointsSection modelPath={modelPath} onSelectModelPath={setModelPath} />
            </div>
        </section>
    );
}
