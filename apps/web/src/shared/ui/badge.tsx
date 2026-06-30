import { cn } from "@/shared/lib/cn";
import type { ReactNode } from "react";

type BadgeVariant = "default" | "secondary" | "outline" | "success" | "warning" | "error";

const style: Record<BadgeVariant, string> = {
  default: "bg-primary/10 text-primary border border-primary/30",
  secondary: "bg-accent text-accent-foreground border border-border",
  outline: "bg-transparent text-foreground border border-border",
  success: "bg-emerald-100 text-emerald-700 border border-emerald-300",
  warning: "bg-amber-100 text-amber-700 border border-amber-300",
  error: "bg-rose-100 text-rose-700 border border-rose-300",
};

export function Badge({
  className,
  variant = "default",
  children,
}: {
  className?: string;
  variant?: BadgeVariant;
  children: ReactNode;
}) {
  return (
    <span className={cn("inline-flex items-center rounded-full px-2.5 py-1 text-xs font-medium", style[variant], className)}>
      {children}
    </span>
  );
}
