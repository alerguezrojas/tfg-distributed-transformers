// Regenerates the API types from the backend's OpenAPI:
//   FastAPI app -> src/api/openapi.json -> src/api/schema.d.ts (openapi-typescript).
// Both files are committed so the frontend builds (CI) without Python. Run it after changing
// src/api/*_schemas.py or the routes. Python: $PYTHON, else the repo's .venv, else python3.
import { execFileSync } from "node:child_process";
import { existsSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const frontend = resolve(here, "..");
const repo = resolve(frontend, "..");
const venvPython = resolve(repo, ".venv/bin/python");
const python = process.env.PYTHON ?? (existsSync(venvPython) ? venvPython : "python3");

const code =
  "import json; from src.api.app import create_app; " +
  "print(json.dumps(create_app().openapi(), indent=2, sort_keys=True))";
const spec = execFileSync(python, ["-c", code], { cwd: repo, encoding: "utf8" });
const specPath = resolve(frontend, "src/api/openapi.json");
writeFileSync(specPath, spec);

const cli = resolve(frontend, "node_modules/.bin/openapi-typescript");
execFileSync(cli, [specPath, "-o", resolve(frontend, "src/api/schema.d.ts")], { stdio: "inherit" });
console.log("API types regenerated.");
