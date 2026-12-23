import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { Providers, createQueryClient } from "../../App";
import type { FlowIndex } from "../../lib/api";
import type { StopKey } from "../../lib/net3d/figure";
import { OverviewPanel } from "./NetPanels";

const INDEX = {
  available: true, classes: ["benign", "melanoma"], notes: [], tensor_steps: [0], attn_scale: [], units_scale: [], contrib_scale: [],
  shape: { grid: [2, 5], n_prefix: 1, has_cls: true, dim: 8, heads: 2, units: 4, blocks: 2, params: 100 },
  samples: [{ index: 0, pos: 0, label: [1], thumbnail: null }],
  snapshots: [{ step: 0, epoch: 1, batch: 0, probs: [[0.25, 0.75]] }],
} as unknown as FlowIndex;

function panel(stop: StopKey | null, more: { kept?: boolean; head?: number | null } = {}) {
  const onSet = vi.fn();
  const onHead = vi.fn();
  render(
    <Providers client={createQueryClient()}>
      <OverviewPanel
        runId="r1" index={INDEX} sample={0} snap={INDEX.snapshots![0]!} stop={stop} block={1} kept={more.kept ?? true}
        head={more.head ?? null} change={false} neuron={null}
        units={{ shape: [2, 4], data: Float32Array.from([1, 1, 1, 1, -0.1, 2, 0, 3]) }}
        looks={Float32Array.from([0, 0, 0, 0, 0, 0, 0.5, 0.1, 0, 0])}
        onSample={() => {}} onHead={onHead} onChange={() => {}} onForget={() => {}} onRecenter={() => {}} onSet={onSet}
      />
    </Providers>,
  );
  return { onSet, onHead };
}

describe("the walk through the network", () => {
  it("starts at the image and has a stop for every piece", () => {
    const { onSet } = panel(null);
    fireEvent.click(screen.getByRole("button", { name: "Start" }));
    expect(onSet).toHaveBeenCalledWith({ stop: 1 });
    fireEvent.click(screen.getByRole("button", { name: "9. Answer" }));
    expect(onSet).toHaveBeenCalledWith({ stop: 9 });
  });

  it("goes on, goes back and ends", () => {
    const { onSet } = panel("image");
    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    fireEvent.click(screen.getByRole("button", { name: "Previous" }));
    expect(onSet.mock.calls).toEqual([[{ stop: 2 }], [{ stop: null }]]);
  });

  it("says what was measured in the open block: attention, active neurons and answer", () => {
    panel("attention");
    expect(screen.getByText("In block 2, 50 % of its attention goes to 1 patches. The one it looks at most is in row 2, column 2.")).toBeInTheDocument();
  });

  it("counts the neurons that are on", () => {
    panel("mlp");
    expect(screen.getByText("In block 2, 2 of 4 neurons are active for the class token.")).toBeInTheDocument();
  });

  it("names the most likely class", () => {
    panel("answer");
    expect(screen.getByText("For this image, the most likely class is melanoma, at 75 %.")).toBeInTheDocument();
  });

  it("warns when the tokens of this image were not stored", () => {
    panel("tokens", { kept: false });
    expect(screen.getByText(/stored for the first image only/)).toBeInTheDocument();
  });

  it("opens the matrices of the open block", () => {
    const { onSet } = panel(null);
    fireEvent.click(screen.getByRole("button", { name: "See its matrices" }));
    expect(onSet).toHaveBeenCalledWith({ op: 0, block: 2 });
  });
});
