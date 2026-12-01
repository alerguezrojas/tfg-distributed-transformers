import type { components } from "../api/schema";

export type RunRow = components["schemas"]["RunRow"];
export type RunDetail = components["schemas"]["RunDetail"];
export type RunLayers = components["schemas"]["RunLayers"];
export type LayerHeatmap = components["schemas"]["LayerHeatmap"];

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function getJson<T>(path: string): Promise<T> {
  const res = await fetch(path, { headers: { Accept: "application/json" } });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = (await res.json()) as { detail?: unknown };
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      // not JSON: keep the status text
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

export const api = {
  runs: () => getJson<RunRow[]>("/api/runs"),
  run: (id: string) => getJson<RunDetail>(`/api/runs/${encodeURIComponent(id)}`),
  layers: (id: string) => getJson<RunLayers>(`/api/runs/${encodeURIComponent(id)}/layers`),
};
