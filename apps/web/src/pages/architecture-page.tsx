import { useModel } from "@/app/model-context";
import { NetworkVisualizer } from "@/features/predict/components/network-visualizer";
import { CheckpointsSection } from "@/features/checkpoints/components/checkpoints-section";

// Visualises the architecture of the *active* model. Picking a checkpoint in
// the sidebar (grouped by family: CNN / MLP / Baseline / …) switches which
// model is drawn, so every model can be inspected from one page.
export function ArchitecturePage() {
    const { modelPath, modelLabel, setModelPath } = useModel();
    return (
        <section className="grid items-start gap-6 xl:grid-cols-3 2xl:grid-cols-4">
            <div className="flex flex-col gap-6 xl:col-span-2 2xl:col-span-3">
                <NetworkVisualizer
                    modelPath={modelPath}
                    backend="auto"
                    animateTick={0}
                    title={`Architecture — ${modelLabel}`}
                />
            </div>
            <div className="flex flex-col gap-6">
                <CheckpointsSection modelPath={modelPath} onSelectModelPath={setModelPath} />
            </div>
        </section>
    );
}
