import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";

import { AppShell } from "@/app/app-shell";
import { ModelProvider } from "@/app/model-context";
import { AnalysesPage } from "@/pages/analyses-page";
import { ArchitecturePage } from "@/pages/architecture-page";
import { CheckpointsPage } from "@/pages/checkpoints-page";
import { DataPrepPage } from "@/pages/data-prep-page";
import { DrawingPage } from "@/pages/drawing-page";
import { EvaluationPage } from "@/pages/evaluation-page";
import { ResultsPage } from "@/pages/results-page";
import { TrainingPage } from "@/pages/training-page";

// Pages read the active model from ModelContext via useModel(); the shell
// route renders the sidebar + context bar around an <Outlet/>.
export function App() {
  return (
    <ModelProvider>
      <BrowserRouter>
        <Routes>
          <Route element={<AppShell />}>
            <Route path="/" element={<Navigate to="/data" replace />} />
            <Route path="/data" element={<DataPrepPage />} />
            <Route path="/training" element={<TrainingPage />} />
            <Route path="/evaluation" element={<EvaluationPage />} />
            <Route path="/drawing" element={<DrawingPage />} />
            <Route path="/architecture" element={<ArchitecturePage />} />
            <Route path="/analyses" element={<AnalysesPage />} />
            <Route path="/checkpoints" element={<CheckpointsPage />} />
            <Route path="/results" element={<ResultsPage />} />
            <Route path="*" element={<Navigate to="/data" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </ModelProvider>
  );
}
