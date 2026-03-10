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
        <div className="space-y-6">
            <section className="grid gap-6 xl:grid-cols-3 2xl:grid-cols-4">
                <div className="xl:col-span-2 2xl:col-span-3">
                    <PredictSection
                        modelPath={modelPath}
                        onModelPathChange={onModelPathChange}
                        onPredict={() => setAnimateTick((t) => t + 1)}
                    />
                </div>
                <div>
                    <CheckpointsSection modelPath={modelPath} onSelectModelPath={onModelPathChange} />
                </div>
            </section>

            <NetworkVisualizer
                modelPath={modelPath}
                backend="auto"
                animateTick={animateTick}
            />
        </div>
    );
}
