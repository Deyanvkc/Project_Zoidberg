import { PredictSection } from "@/features/predict/components/predict-section";
import { CheckpointsSection } from "@/features/checkpoints/components/checkpoints-section";

interface DrawingPageProps {
  modelPath: string;
  onModelPathChange: (value: string) => void;
}

export function DrawingPage({ modelPath, onModelPathChange }: DrawingPageProps) {
  return (
    <section className="grid gap-6 xl:grid-cols-3">
      <div className="xl:col-span-2">
        <PredictSection modelPath={modelPath} onModelPathChange={onModelPathChange} />
      </div>
      <div>
        <CheckpointsSection modelPath={modelPath} onSelectModelPath={onModelPathChange} />
      </div>
    </section>
  );
}
