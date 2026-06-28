import { useMemo, useState } from "react";
import { Cpu, Layers3, Sparkles, FolderTree, Gauge } from "lucide-react";

import { Badge } from "@/shared/ui/badge";
import { TrainSection } from "@/features/train/components/train-section";
import { EvaluateSection } from "@/features/evaluate/components/evaluate-section";
import { PredictSection } from "@/features/predict/components/predict-section";
import { CheckpointsSection } from "@/features/checkpoints/components/checkpoints-section";

const DEFAULT_MODEL_PATH = "checkpoints/mnist_cnn";
const NAV_ITEMS = [
  { id: "overview", label: "Vue d'ensemble", Icon: Gauge },
  { id: "training", label: "Entraînement", Icon: Cpu },
  { id: "checkpoints", label: "Checkpoints", Icon: FolderTree },
  { id: "evaluation", label: "Évaluation", Icon: Layers3 },
  { id: "drawing", label: "Dessin", Icon: Sparkles },
];

export function DashboardPage() {
  const [modelPath, setModelPath] = useState(DEFAULT_MODEL_PATH);

  const modelPathLabel = useMemo(() => `${modelPath}.json`, [modelPath]);

  return (
    <main className="min-h-screen px-4 py-6 md:px-6 lg:px-10">
      <div className="mx-auto flex w-full max-w-7xl flex-col gap-6">
        <header id="overview" className="scroll-mt-28 rounded-xl border border-border bg-card p-5 shadow-soft">
          <div className="flex flex-col gap-4 md:flex-row md:items-start md:justify-between">
            <div className="space-y-2">
              <p className="text-xs uppercase tracking-[0.2em] text-muted-foreground">Laboratoire de détection de pneumonie</p>
              <h1 className="text-2xl font-bold tracking-tight md:text-3xl">Classifieur de radiographies thoraciques</h1>
              <p className="max-w-2xl text-sm text-muted-foreground md:text-base">
                Dashboard de soutenance pour entraîner, comparer, évaluer et générer les artefacts du projet.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant="secondary"><Cpu className="mr-1 h-3.5 w-3.5" /> Entraînement</Badge>
              <Badge variant="secondary"><Layers3 className="mr-1 h-3.5 w-3.5" /> Évaluation</Badge>
              <Badge variant="secondary"><Sparkles className="mr-1 h-3.5 w-3.5" /> Dessin</Badge>
            </div>
          </div>
          <p className="mt-4 truncate font-mono text-xs text-muted-foreground">Modèle actif : {modelPathLabel}</p>
        </header>

        <nav className="sticky top-2 z-20 overflow-x-auto rounded-xl border border-border/80 bg-card/90 px-2 py-2 shadow-soft backdrop-blur">
          <ul className="flex min-w-max items-center gap-2">
            {NAV_ITEMS.map(({ id, label, Icon }) => (
              <li key={id}>
                <a
                  href={`#${id}`}
                  className="inline-flex items-center gap-1.5 rounded-md border border-border bg-background px-3 py-1.5 text-xs font-medium text-muted-foreground transition-colors hover:border-primary/30 hover:bg-primary/10 hover:text-primary"
                >
                  <Icon className="h-3.5 w-3.5" />
                  {label}
                </a>
              </li>
            ))}
          </ul>
        </nav>

        <section className="grid gap-6 xl:grid-cols-3">
          <div id="training" className="scroll-mt-28 xl:col-span-2">
            <TrainSection modelPath={modelPath} onModelPathChange={setModelPath} />
          </div>
          <div id="checkpoints" className="scroll-mt-28">
            <CheckpointsSection modelPath={modelPath} onSelectModelPath={setModelPath} />
          </div>
        </section>

        <section className="grid gap-6 lg:grid-cols-2">
          <div id="evaluation" className="scroll-mt-28">
            <EvaluateSection modelPath={modelPath} onModelPathChange={setModelPath} />
          </div>
          <div id="drawing" className="scroll-mt-28">
            <PredictSection modelPath={modelPath} onModelPathChange={setModelPath} />
          </div>
        </section>
      </div>
    </main>
  );
}
