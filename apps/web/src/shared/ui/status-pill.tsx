import { cn } from "@/shared/lib/cn";

export type RunStatus = "ready" | "running" | "paused" | "idle" | "error";

const MAP: Record<RunStatus, { label: string; dot: string; tone: string }> = {
  ready: { label: "prêt", dot: "bg-success", tone: "bg-success/10 text-success border-success/30" },
  running: { label: "en cours", dot: "bg-primary animate-pulse-soft", tone: "bg-primary/10 text-primary border-primary/30" },
  paused: { label: "en pause", dot: "bg-warn", tone: "bg-warn/10 text-warn-foreground border-warn/40" },
  idle: { label: "inactif", dot: "bg-muted-foreground", tone: "bg-muted text-muted-foreground border-border" },
  error: { label: "erreur", dot: "bg-destructive", tone: "bg-destructive/10 text-destructive border-destructive/30" },
};

export function StatusPill({ status, label, className }: { status: RunStatus; label?: string; className?: string }) {
  const s = MAP[status];
  return (
    <span className={cn("inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium", s.tone, className)}>
      <span className={cn("h-1.5 w-1.5 rounded-full", s.dot)} />
      {label ?? s.label}
    </span>
  );
}
