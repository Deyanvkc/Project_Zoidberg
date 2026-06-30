import { useModel } from "@/app/model-context";
import { StatusPill } from "@/shared/ui/status-pill";

export function ContextBar() {
  const { modelLabel, modelFile } = useModel();
  return (
    <header className="sticky top-0 z-20 flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-border bg-card/85 px-4 py-3 backdrop-blur md:px-6">
      <span className="text-[11px] font-semibold uppercase tracking-wide text-muted-foreground">Modèle actif</span>
      <span className="min-w-0 truncate font-semibold">{modelLabel}</span>
      <StatusPill status="ready" />
      <span
        className="ml-auto hidden max-w-[44ch] truncate font-mono text-[11px] text-muted-foreground sm:inline"
        title={modelFile}
      >
        {modelFile}
      </span>
    </header>
  );
}
