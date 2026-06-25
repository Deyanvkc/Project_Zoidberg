import { useCallback, useMemo, useState } from "react";
import { BarChart3, ClipboardList, Cpu, FolderTree, Layers3, Sparkles } from "lucide-react";
import { BrowserRouter, NavLink, Navigate, Route, Routes } from "react-router-dom";

import { Badge } from "@/shared/ui/badge";
import { TrainingPage } from "@/pages/training-page";
import { EvaluationPage } from "@/pages/evaluation-page";
import { DrawingPage } from "@/pages/drawing-page";
import { CheckpointsPage } from "@/pages/checkpoints-page";
import { ProjectPipelinePage } from "@/pages/project-pipeline-page";
import { ResultsPage } from "@/pages/results-page";

const DEFAULT_MODEL_PATH = "checkpoints/mnist_cnn";
const MODEL_PATH_STORAGE_KEY = "mnist-dashboard:model-path";

const NAV_ITEMS = [
    { to: "/pipeline", label: "Pipeline Projet", Icon: ClipboardList },
    { to: "/results", label: "Résultats", Icon: BarChart3 },
    { to: "/training", label: "Entraînement", Icon: Cpu },
    { to: "/evaluation", label: "Évaluation", Icon: Layers3 },
    { to: "/drawing", label: "Dessin", Icon: Sparkles },
    { to: "/checkpoints", label: "Checkpoints", Icon: FolderTree },
];

export function App() {
    const [modelPath, setModelPath] = useState(() => {
        try {
            return localStorage.getItem(MODEL_PATH_STORAGE_KEY) ?? DEFAULT_MODEL_PATH;
        } catch {
            return DEFAULT_MODEL_PATH;
        }
    });

    const handleModelPathChange = useCallback((path: string) => {
        setModelPath(path);
        try {
            localStorage.setItem(MODEL_PATH_STORAGE_KEY, path);
        } catch { /* ignore quota errors */ }
    }, []);
    const modelPathLabel = useMemo(() => `${modelPath}.json`, [modelPath]);

    return (
        <BrowserRouter>
            <main className="min-h-screen px-4 py-6 md:px-8 lg:px-12 xl:px-16">
                <div className="mx-auto flex w-full max-w-screen-2xl flex-col gap-6">
                    <header className="rounded-xl border border-border bg-card p-5 shadow-soft">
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
                                <Badge variant="secondary"><Sparkles className="mr-1 h-3.5 w-3.5" /> Démo</Badge>
                            </div>
                        </div>
                        <p className="mt-4 truncate font-mono text-xs text-muted-foreground">Modèle actif : {modelPathLabel}</p>
                    </header>

                    <nav className="sticky top-2 z-20 overflow-x-auto rounded-xl border border-border/80 bg-card/90 px-2 py-2 shadow-soft backdrop-blur">
                        <ul className="flex min-w-max items-center gap-2">
                            {NAV_ITEMS.map(({ to, label, Icon }) => (
                                <li key={to}>
                                    <NavLink
                                        to={to}
                                        className={({ isActive }) =>
                                            `inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-xs font-medium transition-colors ${isActive
                                                ? "border-primary/40 bg-primary/15 text-primary"
                                                : "border-border bg-background text-muted-foreground hover:border-primary/30 hover:bg-primary/10 hover:text-primary"
                                            }`
                                        }
                                    >
                                        <Icon className="h-3.5 w-3.5" />
                                        {label}
                                    </NavLink>
                                </li>
                            ))}
                        </ul>
                    </nav>

                    <Routes>
                        <Route path="/" element={<Navigate to="/pipeline" replace />} />
                        <Route path="/pipeline" element={<ProjectPipelinePage />} />
                        <Route path="/results" element={<ResultsPage />} />
                        <Route
                            path="/training"
                            element={<TrainingPage modelPath={modelPath} onModelPathChange={handleModelPathChange} />}
                        />
                        <Route
                            path="/evaluation"
                            element={<EvaluationPage modelPath={modelPath} onModelPathChange={handleModelPathChange} />}
                        />
                        <Route
                            path="/drawing"
                            element={<DrawingPage modelPath={modelPath} onModelPathChange={handleModelPathChange} />}
                        />
                        <Route
                            path="/checkpoints"
                            element={<CheckpointsPage modelPath={modelPath} onModelPathChange={handleModelPathChange} />}
                        />
                        <Route path="*" element={<Navigate to="/training" replace />} />
                    </Routes>
                </div>
            </main>
        </BrowserRouter>
    );
}
