import { TrainSection } from "@/features/train/components/train-section";

interface TrainingPageProps {
    modelPath: string;
    onModelPathChange: (value: string) => void;
}

export function TrainingPage({ modelPath, onModelPathChange }: TrainingPageProps) {
    return (
        <section>
            <TrainSection modelPath={modelPath} onModelPathChange={onModelPathChange} />
        </section>
    );
}
