import { NavLink } from "react-router-dom";
import { Activity, BarChart3, Cpu, Database, FolderTree, Images, Network, Sparkles } from "lucide-react";

import { cn } from "@/shared/lib/cn";

const NAV = [
  { to: "/data", label: "Données", Icon: Database },
  { to: "/training", label: "Entraînement", Icon: Cpu },
  { to: "/evaluation", label: "Évaluation", Icon: Activity },
  { to: "/drawing", label: "Démo", Icon: Sparkles },
  { to: "/architecture", label: "Architecture", Icon: Network },
  { to: "/analyses", label: "Analyses", Icon: Images },
  { to: "/checkpoints", label: "Checkpoints", Icon: FolderTree },
  { to: "/results", label: "Résultats", Icon: BarChart3 },
];

export function Sidebar() {
  return (
    <aside className="z-30 flex w-full shrink-0 flex-col border-border bg-card md:sticky md:top-0 md:h-screen md:w-60 md:self-start md:border-r">
      <div className="hidden items-center gap-2.5 px-4 pb-2 pt-5 md:flex">
        <div className="grid h-9 w-9 place-items-center rounded-lg bg-primary text-primary-foreground shadow-soft">
          <Cpu className="h-5 w-5" />
        </div>
        <div className="leading-tight">
          <p className="text-sm font-bold">Pneumo-CAD</p>
          <p className="text-[11px] text-muted-foreground">Détection de pneumonie</p>
        </div>
      </div>
      <nav className="flex gap-1 overflow-x-auto p-2 md:flex-col md:overflow-visible md:p-3">
        {NAV.map(({ to, label, Icon }) => (
          <NavLink
            key={to}
            to={to}
            className={({ isActive }) =>
              cn(
                "inline-flex items-center gap-2.5 whitespace-nowrap rounded-md px-3 py-2 text-sm font-medium transition-colors",
                isActive
                  ? "bg-primary/10 text-primary"
                  : "text-muted-foreground hover:bg-muted hover:text-foreground",
              )
            }
          >
            <Icon className="h-4 w-4 shrink-0" />
            {label}
          </NavLink>
        ))}
      </nav>
    </aside>
  );
}
