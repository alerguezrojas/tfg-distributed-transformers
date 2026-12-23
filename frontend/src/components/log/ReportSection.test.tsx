import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Providers, createQueryClient } from "../../App";
import type { RunReport } from "../../lib/api";
import { ReportSection } from "./ReportSection";

const NONE: RunReport = { state: "none", reason: "", inspected: "yes", error: "" };
const READY: RunReport = { ...NONE, state: "ready", file: { finished: 1_766_480_030, size: 4_500_000, outdated: false } };

function mockApi(report: RunReport, after: RunReport = report, options: object = { read_only: false, write_locked: false }) {
  const fetchMock = vi.fn(async (url: string, init?: RequestInit) =>
    new Response(JSON.stringify(url === "/api/launch/options" ? options : init?.method === "POST" ? after : report), { status: 200 }),
  );
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

const show = () =>
  render(
    <Providers client={createQueryClient()}>
      <ReportSection runId="r1" />
    </Providers>,
  );

afterEach(() => vi.unstubAllGlobals());

describe("report of a run", () => {
  it("asks for it with the action header and then offers to open and download it", async () => {
    const api = mockApi(NONE, READY);
    show();
    const write = await screen.findByRole("button", { name: "Write report" });
    await vi.waitFor(() => expect(write).toBeEnabled());
    await userEvent.click(write);
    const post = api.mock.calls.find(([, init]) => init?.method === "POST")!;
    expect(post[0]).toBe("/api/runs/r1/report");
    expect((post[1]!.headers as Record<string, string>)["X-Paravit-Action"]).toBe("report");
    expect(await screen.findByRole("link", { name: "Open" })).toHaveAttribute("href", "/api/runs/r1/report/html");
    expect(screen.getByRole("link", { name: "Download" })).toHaveAttribute("href", "/api/runs/r1/report/html?download=1");
  });

  it("is disabled in read-only mode, saying why, and warns without monitor data", async () => {
    mockApi({ ...NONE, inspected: "no" }, NONE, { read_only: true, write_locked: false });
    show();
    expect(await screen.findByText(/read-only mode/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Write report" })).toBeDisabled();
    expect(screen.getByText(/no --monitor data/)).toBeInTheDocument();
  });

  it("keeps offering the good report while another is written, after one fails and when it is out of date", async () => {
    mockApi({ ...READY, state: "failed", error: "disk full", file: { ...READY.file!, outdated: true } });
    show();
    expect(await screen.findByRole("alert")).toHaveTextContent("disk full");
    expect(screen.getByRole("link", { name: "Open" })).toBeInTheDocument();
    expect(screen.getByText(/has moved on since/)).toBeInTheDocument();
  });

  it("does not say that a run in its first epoch has no monitor", async () => {
    mockApi({ ...NONE, inspected: "pending" });
    show();
    expect(await screen.findByText(/has not saved any epoch yet/)).toBeInTheDocument();
  });

  it("shows why it failed", async () => {
    mockApi({ ...NONE, state: "failed", error: "no usable events" });
    show();
    expect(await screen.findByRole("alert")).toHaveTextContent("no usable events");
  });
});
