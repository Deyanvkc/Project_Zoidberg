import { TrainSection } from "@/features/train/components/train-section";
import { CheckpointsSection } from "@/features/checkpoints/components/checkpoints-section";

interface TrainingPageProps {
  modelPath: string;
  onModelPathChange: (value: string) => void;
}

export function TrainingPage({ modelPath, onModelPathChange }: TrainingPageProps) {
  return (
    <section className="grid gap-6 xl:grid-cols-3">
      <div className="xl:col-span-2">
        <TrainSection modelPath={modelPath} onModelPathChange={onModelPathChange} />
      </div>
      <div>
        <CheckpointsSection modelPath={modelPath} onSelectModelPath={onModelPathChange} />
      </div>
    </section>
  );
}
