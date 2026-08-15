#!/usr/bin/env node
// Launches the FastAPI dev server from the local .venv, avoiding a hard
// dependency on `uv` being present on PATH (uv is often only reachable via
// `python -m uv` unless the interpreter's Scripts/bin dir is on PATH).
const { spawn } = require("node:child_process");
const path = require("node:path");
const fs = require("node:fs");

const isWin = process.platform === "win32";
const venvPython = path.join(
  ".venv",
  isWin ? "Scripts" : "bin",
  isWin ? "python.exe" : "python"
);
const python = fs.existsSync(venvPython) ? venvPython : "python3";

const host = process.env.API_HOST || "0.0.0.0";
const port = process.env.API_PORT || "8000";

const child = spawn(
  python,
  ["-m", "uvicorn", "apps.api.main:app", "--reload", "--host", host, "--port", port],
  { stdio: "inherit" }
);

child.on("exit", (code) => process.exit(code ?? 1));
