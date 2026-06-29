import { useModel } from "@/app/model-context";
import { TrainSection } from "@/features/train/components/train-section";

// TrainSection is itself a full config | monitor two-pane layout, so the page
// is just a full-width host. Model switching lives in the Sauvegarde group
// (Checkpoint existant) and on the dedicated Checkpoints page.
export function TrainingPage() {
    const { modelPath, setModelPath } = useModel();
    return <TrainSection modelPath={modelPath} onModelPathChange={setModelPath} />;
}
