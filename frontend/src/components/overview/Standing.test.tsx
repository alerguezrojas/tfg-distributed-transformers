import { render } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";
import { Providers, createQueryClient } from "../../App";
import type { RunStanding } from "../../lib/api";
import { runRow } from "../../test/fixtures";
import { Standing } from "./Standing";

const BASE: RunStanding = {
  dataset: "panda",
  metric_name: "QWK",
  value: 0.8,
  place: 3,
  n_runs: 14,
  rival_id: "top",
  rival_model: "vit_base_patch16_224",
  rival_started_at: "2026-11-02T10:00:00",
  rival_value: 0.85,
};

async function text(over: Partial<RunStanding> | null) {
  vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(over && { ...BASE, ...over }), { status: 200 })));
  const { container } = render(
    <Providers client={createQueryClient()}>
      <MemoryRouter>
        <Standing run={runRow({ id: "r1" })} />
      </MemoryRouter>
    </Providers>,
  );
  await vi.waitFor(() => expect(fetch).toHaveBeenCalled());
  await new Promise((r) => setTimeout(r, 20));
  return container.textContent;
}

afterEach(() => vi.unstubAllGlobals());

it.each([
  [{}, /^Place 3 of 14 PANDA runs by validation QWK, 0\.050 below the best: ViT-B\/16, .*\(0\.850\)\.$/],
  [{ place: 1, value: 0.9 }, /^The best of the 14 PANDA runs by validation QWK, 0\.050 above the next one:/],
  [{ place: 1, value: 0.85 }, /^Tied for the best of the 14/],
  [{ place: 2, value: 0.8499 }, /^Place 2 of 14 .*< 0\.001 below the best/],
])("says where the run stands: %o", async (over, sentence) => {
  expect(await text(over)).toMatch(sentence);
});

it("says nothing with nothing to compare it with", async () => {
  expect(await text(null)).toBe("");
});
