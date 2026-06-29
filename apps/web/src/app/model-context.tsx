import { createContext, useCallback, useContext, useMemo, useState, type ReactNode } from "react";

const DEFAULT_MODEL_PATH = "checkpoints/cnn/cnn_pneumonia_best";
const STORAGE_KEY = "pneumo-cad:model-path";

interface ModelContextValue {
  /** Base path without extension, e.g. "checkpoints/cnn/cnn_pneumonia_best". */
  modelPath: string;
  /** Full file the API expects, e.g. "<path>.json". */
  modelFile: string;
  /** Short basename for display, e.g. "cnn_pneumonia_best". */
  modelLabel: string;
  setModelPath: (path: string) => void;
}

const ModelContext = createContext<ModelContextValue | null>(null);

export function ModelProvider({ children }: { children: ReactNode }) {
  const [modelPath, setModelPathState] = useState(() => {
    try {
      return localStorage.getItem(STORAGE_KEY) ?? DEFAULT_MODEL_PATH;
    } catch {
      return DEFAULT_MODEL_PATH;
    }
  });

  const setModelPath = useCallback((path: string) => {
    setModelPathState(path);
    try {
      localStorage.setItem(STORAGE_KEY, path);
    } catch {
      /* ignore quota errors */
    }
  }, []);

  const value = useMemo<ModelContextValue>(
    () => ({
      modelPath,
      setModelPath,
      modelFile: `${modelPath}.json`,
      modelLabel: modelPath.split(/[\\/]/).pop() ?? modelPath,
    }),
    [modelPath, setModelPath],
  );

  return <ModelContext.Provider value={value}>{children}</ModelContext.Provider>;
}

export function useModel(): ModelContextValue {
  const ctx = useContext(ModelContext);
  if (!ctx) {
    throw new Error("useModel must be used within <ModelProvider>");
  }
  return ctx;
}
