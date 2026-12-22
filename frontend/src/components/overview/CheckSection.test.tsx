import { render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { Providers, createQueryClient } from "../../App";
import type { RunCheckView } from "../../lib/api";
import { checkBars, checkSummary } from "../../lib/check";
import { CheckSection } from "./CheckSection";

function mockApi(routes: Record<string, unknown>) {
  vi.stubGlobal("fetch", vi.fn(async (input: string) => {
    const hit = routes[new URL(input, "http://localhost").pathname];
    return new Response(JSON.stringify(hit ?? { detail: "Not found" }), { status: hit ? 200 : 404 });
  }));
}

function renderCheck() {
  const client = createQueryClient();
  client.setDefaultOptions({ queries: { retry: false } });
  return render(
    <Providers client={client}>
      <MemoryRouter>
        <CheckSection runId="r1" />
      </MemoryRouter>
    </Providers>,
  );
}

const CHECK: RunCheckView = {
  available: true,
  reason: "",
  setup: "Tesla T4, batch 96, fp32, 224 px",
  rows: [
    { key: "epoch", predicted: 210, benchmark: 180, measured: 200, predicted_error_pct: 5, benchmark_error_pct: -10 },
    { key: "vram", predicted: 11, benchmark: null, measured: 10, predicted_error_pct: 10, benchmark_error_pct: null },
  ],
  no_prediction: "",
  prediction_notes: [],
  kind: "",
  benchmark_id: "benchmark_24062026_175820",
  no_benchmark: "",
  benchmark_notes: [],
  run_notes: [],
  gpu: "Tesla T4",
  can_measure: true,
};
const NONE: RunCheckView = { ...CHECK, benchmark_id: null, no_benchmark: "Nobody has measured this network yet.", rows: [{ key: "epoch", predicted: 210, benchmark: null, measured: 200, predicted_error_pct: 5, benchmark_error_pct: null }] };

describe("expected and measured", () => {
  it("sums the epoch up in one sentence and draws the three on one scale", () => {
    expect(checkSummary(CHECK)).toMatch(/5 % over and the benchmark 10 % under/);
    expect(checkBars(CHECK).map((b) => [b.key, Number(b.share.toFixed(3))])).toEqual([["predicted", 1], ["benchmark", 0.857], ["measured", 0.952]]);
    expect(checkSummary(NONE)).not.toMatch(/benchmark/i);
  });

  it("shows each quantity with the error of each source and links to the report", async () => {
    mockApi({ "/api/runs/r1/check": CHECK });
    renderCheck();
    const memory = await screen.findByRole("row", { name: /Peak memory/ });
    expect(within(memory).getAllByRole("cell").map((c) => c.textContent)).toEqual(["11.0 GB+10 %", "-", "10.0 GB"]);
    expect(screen.getByRole("link", { name: "Open the benchmark report" })).toHaveAttribute("href", "/predictor?view=benchmark&bench=benchmark_24062026_175820");
  });

  it("offers to measure only on a machine with the run's GPU", async () => {
    mockApi({ "/api/runs/r1/check": NONE, "/api/launch/options": { gpus: [{ index: 0, name: "Tesla T4" }] } });
    const { unmount } = renderCheck();
    expect(await screen.findByRole("link", { name: "Measure this setup" })).toHaveAttribute("href", "/predictor?view=benchmark&measure=r1");
    unmount();
    mockApi({ "/api/runs/r1/check": NONE, "/api/launch/options": { gpus: [{ index: 0, name: "NVIDIA GeForce RTX 3060 Ti" }] } });
    renderCheck();
    expect(await screen.findByText(/Nobody has measured/)).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Measure this setup" })).toBeNull();
  });
});
