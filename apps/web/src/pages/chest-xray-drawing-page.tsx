import { useState } from "react";
import type { DatasetName } from "@/shared/lib/types";
import { ImageBrowser } from "@/features/dataset/components/image-browser";
import { CheckpointsSection } from "@/features/checkpoints/components/checkpoints-section";
import { NetworkVisualizer } from "@/features/predict/components/network-visualizer";

interface ChestXrayDrawingPageProps {
    modelPath: string;
    onModelPathChange: (value: string) => void;
    dataset: DatasetName;
}

export function ChestXrayDrawingPage({ modelPath, onModelPathChange, dataset }: ChestXrayDrawingPageProps) {
    const [animateTick, setAnimateTick] = useState(0);

    return (
        <section className="grid items-start gap-6 xl:grid-cols-4">
            {/* Main column: image browser */}
            <div className="flex flex-col gap-6 xl:col-span-3">
                <ImageBrowser
                    modelPath={modelPath}
                    onModelPathChange={onModelPathChange}
                    onPredict={() => setAnimateTick((t) => t + 1)}
                    dataset={dataset}
                />
                <NetworkVisualizer
                    modelPath={modelPath}
                    backend="auto"
                    animateTick={animateTick}
                />
            </div>

            {/* Right column: checkpoints */}
            <div className="flex flex-col gap-6">
                <CheckpointsSection modelPath={modelPath} onSelectModelPath={onModelPathChange} />
            </div>
        </section>
    );
}
