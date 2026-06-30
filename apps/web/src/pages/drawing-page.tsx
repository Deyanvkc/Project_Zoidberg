import { useModel } from "@/app/model-context";
import { PredictSection } from "@/features/predict/components/predict-section";
import { CheckpointsSection } from "@/features/checkpoints/components/checkpoints-section";

export function DrawingPage() {
    const { modelPath, setModelPath } = useModel();
    return (
        <section className="grid items-start gap-6 xl:grid-cols-3 2xl:grid-cols-4">
            <div className="flex flex-col gap-6 xl:col-span-2 2xl:col-span-3">
                <PredictSection modelPath={modelPath} onModelPathChange={setModelPath} />
            </div>
            <div className="flex flex-col gap-6">
                <CheckpointsSection modelPath={modelPath} onSelectModelPath={setModelPath} />
            </div>
        </section>
    );
}
