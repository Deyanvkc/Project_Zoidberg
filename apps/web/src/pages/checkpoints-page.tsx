import { CheckpointsSection } from "@/features/checkpoints/components/checkpoints-section";

interface CheckpointsPageProps {
  modelPath: string;
  onModelPathChange: (value: string) => void;
}

export function CheckpointsPage({ modelPath, onModelPathChange }: CheckpointsPageProps) {
  return (
    <section className="grid gap-6 lg:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
      <article className="rounded-xl border border-border bg-card p-6 shadow-soft">
        <h2 className="text-xl font-semibold">Checkpoint Browser</h2>
        <p className="mt-2 text-sm text-muted-foreground">
          Select an existing checkpoint to update the active model path used by training, evaluation, and drawing.
        </p>
        <p className="mt-4 font-mono text-xs text-muted-foreground">Active model: {modelPath}.json</p>
      </article>
      <CheckpointsSection modelPath={modelPath} onSelectModelPath={onModelPathChange} />
    </section>
  );
}
