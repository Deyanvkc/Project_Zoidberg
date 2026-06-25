import { CheckpointsSection } from "@/features/checkpoints/components/checkpoints-section";

interface CheckpointsPageProps {
    modelPath: string;
    onModelPathChange: (value: string) => void;
}

export function CheckpointsPage({ modelPath, onModelPathChange }: CheckpointsPageProps) {
    return (
        <section className="grid items-start gap-6 xl:grid-cols-3 2xl:grid-cols-4">
            <div className="xl:col-span-2 2xl:col-span-3">
                <CheckpointsSection modelPath={modelPath} onSelectModelPath={onModelPathChange} />
            </div>
            <div className="rounded-xl border border-border bg-card p-6 shadow-soft">
                <h2 className="text-lg font-semibold">Navigateur de checkpoints</h2>
                <p className="mt-2 text-sm text-muted-foreground">
                    Sélectionne un checkpoint existant pour mettre à jour le modèle actif utilisé par l'entraînement, l'évaluation et la prédiction.
                </p>
                <div className="mt-4 space-y-1">
                    <p className="text-xs text-muted-foreground">Modèle actif</p>
                    <p className="break-all font-mono text-xs text-foreground">{modelPath}.json</p>
                </div>
                <div className="mt-6 space-y-3 text-xs text-muted-foreground">
                    <p>Les checkpoints sont stockés dans le dossier <code className="font-mono">checkpoints/</code>.</p>
                    <p>Ils sont sauvegardés automatiquement pendant l'entraînement selon l'intervalle configuré.</p>
                    <p>Un clic sur un checkpoint le définit comme modèle actif pour les autres pages.</p>
                </div>
            </div>
        </section>
    );
}
