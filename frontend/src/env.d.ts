// Injected by Vite (vite.config.ts) from the version in pyproject.toml.
declare const __APP_VERSION__: string;

// vite.config.ts reads pyproject.toml with node:fs; this avoids a dependency on @types/node.
declare module "node:fs" {
  export function readFileSync(path: URL | string, encoding: "utf8"): string;
}
