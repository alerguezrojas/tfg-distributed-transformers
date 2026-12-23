import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { Providers, createQueryClient } from "../../App";
import { ImportRuns } from "./ImportRuns";

const RESULT = { runs: 2, runs_present: 1, benchmarks: 0, files: 9, bytes: 4_000_000, repeated: 3, different: ["kaggle/a.log"], n_different: 1, unplaced: [], n_unplaced: 0 };

function show(options = { read_only: false, write_locked: false }, status = 200, body: object = RESULT) {
  const mock = vi.fn(async (_url: string, init?: RequestInit) =>
    init?.method === "POST" ? new Response(JSON.stringify(body), { status }) : new Response(JSON.stringify(options), { status: 200 }),
  );
  vi.stubGlobal("fetch", mock);
  render(
    <Providers client={createQueryClient()}>
      <ImportRuns />
    </Providers>,
  );
  return mock;
}

const zip = new File(["PK"], "kaggle.zip", { type: "application/x-zip-compressed" });

async function choose() {
  await userEvent.click(screen.getByRole("button", { name: "Import runs" }));
  const input = screen.getByLabelText("Zip file");
  await vi.waitFor(() => expect(input).toBeEnabled());
  await userEvent.upload(input, zip);
}

afterEach(() => vi.unstubAllGlobals());

it("sends the zip itself and says what was copied and what was not", async () => {
  const mock = show();
  await choose();
  await userEvent.click(screen.getByRole("button", { name: "Import" }));
  expect(await screen.findByText(/New runs: 2\. Files copied: 9 \(4(\.0)? MB\)\. Runs already here: 1\./)).toBeInTheDocument();
  expect(screen.getByText("kaggle/a.log")).toBeInTheDocument();
  const post = mock.mock.calls.find(([, init]) => init?.method === "POST")!;
  expect(post[0]).toBe("/api/runs/import");
  expect(post[1]!.body).toBe(zip);
  // Whatever type the system gives the file, the one the server takes.
  expect((post[1]!.headers as Record<string, string>)["Content-Type"]).toBe("application/zip");
});

it("keeps the dialog open with the reason when it fails", async () => {
  show(undefined, 422, { detail: "The zip could not be imported" });
  await choose();
  await userEvent.click(screen.getByRole("button", { name: "Import" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("could not be imported");
  expect(screen.getByRole("button", { name: "Import" })).toBeEnabled();
});

it("is there in read-only mode, disabled and saying why", async () => {
  show({ read_only: true, write_locked: false });
  await userEvent.click(screen.getByRole("button", { name: "Import runs" }));
  expect(await screen.findByText(/read-only mode/)).toBeInTheDocument();
  expect(screen.getByLabelText("Zip file")).toBeDisabled();
  expect(screen.getByRole("button", { name: "Import" })).toBeDisabled();
});
