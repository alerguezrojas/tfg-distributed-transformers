import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes, Providers, createQueryClient } from "../App";
import { LangProvider, setCurrentLang } from "../i18n";
import { ThemeProvider } from "../lib/theme";
import { catalog, swinView } from "../test/modelFixtures";

const SWIN = "swin_tiny_patch4_window7_224";

function mockApi(routes: Record<string, unknown>) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: string) => {
      const hit = routes[new URL(input, "http://localhost").pathname];
      if (hit === undefined) return new Response(JSON.stringify({ detail: "Model not found" }), { status: 404 });
      return new Response(JSON.stringify(hit), { status: 200 });
    }),
  );
}

function Where() {
  const l = useLocation();
  return <output data-testid="where">{`${l.pathname}${l.search}`}</output>;
}

function renderAt(path: string) {
  const client = createQueryClient();
  client.setDefaultOptions({ queries: { retry: false, staleTime: 10_000, refetchOnWindowFocus: false } });
  return render(
    <ThemeProvider>
      <Providers client={client}>
        <LangProvider>
          <MemoryRouter initialEntries={[path]}>
            <AppRoutes />
            <Where />
          </MemoryRouter>
        </LangProvider>
      </Providers>
    </ThemeProvider>,
  );
}

beforeEach(() => {
  vi.stubGlobal("matchMedia", () => ({ matches: false }));
  mockApi({ "/api/runs": [], "/api/models": catalog(), [`/api/models/${SWIN}`]: swinView() });
});
afterEach(() => {
  vi.unstubAllGlobals();
  setCurrentLang("en");
});

describe("Models index", () => {
  it("groups the networks by family and links each to its sheet", async () => {
    renderAt("/models");
    const link = await screen.findByRole("link", { name: "Swin-T" });
    expect(link).toHaveAttribute("href", `/models/${SWIN}`);
    expect(screen.getByRole("heading", { name: "ViT" })).toBeInTheDocument();
    const row = link.closest("li") as HTMLElement;
    expect(within(row).getByText("block 6 of 12")).toBeInTheDocument();
    expect(within(row).getByRole("img", { name: /12 blocks; positions per side 56, 28, 14, 7/ })).toBeInTheDocument();
  });

  it("comes right after Dataset in the top bar", async () => {
    renderAt("/models");
    await screen.findByRole("link", { name: "Swin-T" });
    const names = within(screen.getByRole("navigation", { name: "Main" })).getAllByRole("link").map((a) => a.textContent);
    expect(names.indexOf("Models")).toBe(names.indexOf("Dataset") + 1);
  });

  it("finds a network by its name and hides the families without any", async () => {
    renderAt("/models");
    await userEvent.type(await screen.findByRole("searchbox", { name: "Search the models" }), "swin");
    expect(screen.getByRole("link", { name: "Swin-T" })).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "ViT" })).not.toBeInTheDocument();
  });

  it("keeps the order in the address", async () => {
    renderAt("/models");
    await userEvent.click(await screen.findByRole("button", { name: "By parameters" }));
    expect(screen.getByTestId("where")).toHaveTextContent("/models?order=params");
    expect(screen.queryByRole("heading", { name: "ViT" })).not.toBeInTheDocument();
  });
});

describe("Model page", () => {
  it("says what the centre has received after the chosen block", async () => {
    renderAt(`/models/${SWIN}`);
    const slider = await screen.findByRole("slider", { name: "Block of the network" });
    expect(screen.getByText(/has received 28 × 28 px of the 224 px image: 2% of its area/)).toBeInTheDocument();
    fireEvent.change(slider, { target: { value: "6" } });
    expect(screen.getByText(/has received the whole 224 px image/)).toBeInTheDocument();
    expect(screen.getByText("Block 6 of 12")).toBeInTheDocument();
  });

  it("shows its cost, its place among the others and its weights", async () => {
    renderAt(`/models/${SWIN}`);
    const cost = await screen.findByRole("table", { name: "What it costs to train" });
    expect(within(cost).getAllByRole("row")).toHaveLength(4);
    const speeds = screen.getByRole("list", { name: "Measured speed against the others" });
    expect(within(speeds).getByText("Swin-T").closest("li")).toHaveAttribute("aria-current", "true");
    expect(within(speeds).getByRole("link", { name: "ViT-B/16" })).toHaveAttribute("href", "/models/vit_base_patch16_224");
    expect(screen.getByText("ImageNet-22k, then ImageNet-1k")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /runs in the table/ })).toHaveAttribute("href", `/runs?q=${SWIN}`);
  });

  it("explains a name without a sheet", async () => {
    renderAt("/models/nada");
    expect(await screen.findByText("There is no sheet for a model called nada.")).toBeInTheDocument();
  });

  it("reads in Spanish", async () => {
    setCurrentLang("es");
    renderAt(`/models/${SWIN}`);
    expect(await screen.findByRole("heading", { name: "Cómo mira una imagen" })).toBeInTheDocument();
  });
});
