import { useState } from "react";
import { PredictSection } from "@/features/predict/components/predict-section";
import { CheckpointsSection } from "@/features/checkpoints/components/checkpoints-section";
import { NetworkVisualizer } from "@/features/predict/components/network-visualizer";

interface DrawingPageProps {
    modelPath: string;
    onModelPathChange: (value: string) => void;
}

export function DrawingPage({ modelPath, onModelPathChange }: DrawingPageProps) {
    const [animateTick, setAnimateTick] = useState(0);

    return (
        <section className="grid items-start gap-6 xl:grid-cols-3 2xl:grid-cols-4">
            <div className="flex flex-col gap-6 xl:col-span-2 2xl:col-span-3">
                <PredictSection
                    modelPath={modelPath}
                    onModelPathChange={onModelPathChange}
                    onPredict={() => setAnimateTick((t) => t + 1)}
                />
                <NetworkVisualizer
                    modelPath={modelPath}
                    backend="auto"
                    animateTick={animateTick}
                />
            </div>
            <div className="flex flex-col gap-6">
                <CheckpointsSection modelPath={modelPath} onSelectModelPath={onModelPathChange} />
            </div>
        </section>
    );
}
