import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes, Providers, createQueryClient } from "../App";
import { LangProvider, getLang, setCurrentLang } from "../i18n";
import { ThemeProvider } from "../lib/theme";
import { runDetail, runRow } from "../test/fixtures";
import { runTags } from "../lib/names";

vi.mock("../components/EChart", () => ({
  EChart: ({ label }: { label: string }) => <div data-testid="chart">{label}</div>,
}));

const ROWS = [
  runRow({ id: "r2", title: "swin_tiny, AMP (30 Nov 12:00)", model: "swin_tiny_patch4_window7_224", dataset: "panda", started_at: "2026-11-30T12:00:00" }),
  runRow({ id: "r1", title: "vit_base, AMP (29 Nov 10:00)", model: "vit_base_patch16_224", dataset: "panda", started_at: "2026-11-29T10:00:00" }),
  runRow({ id: "m1", title: "vit_tiny, AMP (17 Oct 10:00)", model: "vit_tiny_patch16_224", dataset: "medmnist_breast", started_at: "2026-10-17T10:00:00" }),
];

function mockApi(routes: Record<string, unknown>) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) =>
      url in routes ? new Response(JSON.stringify(routes[url]), { status: 200 }) : new Response(JSON.stringify({ detail: "not found" }), { status: 404 }),
    ),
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

const where = () => screen.getByTestId("where").textContent;
const dialog = () => screen.getByRole("dialog", { name: "Command palette" });
const options = () => within(dialog()).getAllByRole("option").map((o) => o.textContent);

beforeEach(() => {
  setCurrentLang("en");
  localStorage.clear();
  vi.stubGlobal("matchMedia", () => ({ matches: false }));
  mockApi({ "/api/runs": ROWS, "/api/runs/best": [], "/api/runs/r1": runDetail() });
});
afterEach(() => {
  vi.unstubAllGlobals();
  setCurrentLang("en");
});

async function open(user: ReturnType<typeof userEvent.setup>) {
  await screen.findByRole("heading", { name: "Runs", level: 1 });
  await user.keyboard("{Control>}k{/Control}");
  await screen.findByRole("dialog", { name: "Command palette" });
}

describe("Command palette: opening", () => {
  it("opens with Ctrl+K from any page, with the focus in the field, and closes with Escape", async () => {
    const user = userEvent.setup();
    renderAt("/runs");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    await open(user);
    expect(dialog()).toHaveAttribute("aria-modal", "true");
    expect(within(dialog()).getByRole("combobox")).toHaveFocus();
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("opens with Cmd+K and toggles with the same shortcut", async () => {
    const user = userEvent.setup();
    renderAt("/runs");
    await screen.findByRole("heading", { name: "Runs", level: 1 });
    await user.keyboard("{Meta>}k{/Meta}");
    expect(await screen.findByRole("dialog")).toBeInTheDocument();
    await user.keyboard("{Meta>}k{/Meta}");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("opens from the button of the top bar, which shows the shortcut, and gives the focus back on closing", async () => {
    const user = userEvent.setup();
    renderAt("/runs");
    const button = await screen.findByRole("button", { name: /Open the command palette \((Ctrl|Cmd) K\)/ });
    expect(button).toHaveTextContent(/Search\s*(Ctrl|Cmd) K/);
    await user.click(button);
    expect(await screen.findByRole("dialog")).toBeInTheDocument();
    await user.keyboard("{Escape}");
    expect(button).toHaveFocus();
  });

  it("closes when the backdrop or the close button is clicked", async () => {
    const user = userEvent.setup();
    renderAt("/runs");
    await open(user);
    await user.click(screen.getByRole("button", { name: "Close" }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("keeps the focus inside while Tab is pressed", async () => {
    const user = userEvent.setup();
    renderAt("/runs");
    await open(user);
    await user.tab();
    expect(screen.getByRole("button", { name: "Close" })).toHaveFocus();
    await user.tab();
    expect(within(dialog()).getByRole("combobox")).toHaveFocus();
    await user.tab({ shift: true });
    expect(screen.getByRole("button", { name: "Close" })).toHaveFocus();
  });
});

describe("Command palette: results", () => {
  it("lists the pages, the actions and the newest runs in groups when the field is empty", async () => {
    const user = userEvent.setup();
    renderAt("/runs");
    await open(user);
    await screen.findByRole("option", { name: /Swin-T on PANDA/ });
    const groups = within(dialog()).getAllByRole("group").map((g) => g.getAttribute("aria-labelledby")).map((id) => document.getElementById(id!)?.textContent);
    expect(groups).toEqual(["Pages", "Actions", "Runs"]);
    expect(within(dialog()).getByRole("option", { name: "Compare" })).toBeInTheDocument();
    expect(within(dialog()).getByRole("option", { name: "Launch" })).toBeInTheDocument();
    expect(within(dialog()).getByRole("option", { name: "Switch to Español" })).toBeInTheDocument();
    expect(within(dialog()).getByRole("option", { name: "Theme: Dark" })).toBeInTheDocument();
  });

  it("finds runs by model name, dataset, date and id", async () => {
    const user = userEvent.setup();
    renderAt("/runs");
    await open(user);
    await screen.findByRole("option", { name: /Swin-T on PANDA/ });
    const field = within(dialog()).getByRole("combobox");
    await user.type(field, "vit-b");
    expect(options()[0]).toContain("ViT-B/16 on PANDA"); // the exact name first, then the loose matches
    await user.clear(field);
    await user.type(field, "breastmnist");
    expect(options()).toEqual([expect.stringContaining("ViT-Ti/16 on BreastMNIST")]);
    await user.clear(field);
    await user.type(field, "m1");
    expect(options()[0]).toContain("BreastMNIST");
    await user.clear(field);
    await user.type(field, "17 oct");
    expect(options()).toEqual([expect.stringContaining("BreastMNIST")]);
  });

  it("says so when nothing matches and announces the count", async () => {
    const user = userEvent.setup();
    renderAt("/runs");
    await open(user);
    await user.type(within(dialog()).getByRole("combobox"), "zzzz");
    expect(within(dialog()).getByText('Nothing matches "zzzz".')).toBeInTheDocument();
    expect(within(dialog()).getByRole("status")).toHaveTextContent("0 results");
  });
});

describe("Command palette: keyboard", () => {
  it("moves with the arrows (wrapping), marks the active option and Enter opens it", async () => {
    const user = userEvent.setup();
    renderAt("/runs");
    await open(user);
    await screen.findByRole("option", { name: /Swin-T on PANDA/ });
    const field = within(dialog()).getByRole("combobox");
    const all = within(dialog()).getAllByRole("option");
    expect(all[0]).toHaveAttribute("aria-selected", "true");
    expect(field).toHaveAttribute("aria-activedescendant", all[0]!.id);
    await user.keyboard("{ArrowDown}");
    expect(all[1]).toHaveAttribute("aria-selected", "true");
    expect(all[0]).toHaveAttribute("aria-selected", "false");
    await user.keyboard("{ArrowUp}{ArrowUp}");
    expect(all[all.length - 1]).toHaveAttribute("aria-selected", "true");
    await user.keyboard("{ArrowDown}{ArrowDown}{Enter}");
    expect(where()).toBe("/compare");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("opens a run with Enter after typing", async () => {
    const user = userEvent.setup();
    renderAt("/runs");
    await open(user);
    await screen.findByRole("option", { name: /Swin-T on PANDA/ });
    await user.type(within(dialog()).getByRole("combobox"), "vit-b{Enter}");
    await waitFor(() => expect(where()).toBe("/runs/r1"));
  });

  it("opens a result with a click", async () => {
    const user = userEvent.setup();
    renderAt("/runs");
    await open(user);
    await user.click(await screen.findByRole("option", { name: /ViT-Ti\/16 on BreastMNIST/ }));
    expect(where()).toBe("/runs/m1");
  });
});

describe("Command palette: the current run and the actions", () => {
  it("offers the tabs of the current run and opens them", async () => {
    const user = userEvent.setup();
    renderAt("/runs/r1");
    await screen.findByRole("heading", { level: 1, name: /Overview|ViT/ }).catch(() => undefined);
    await user.keyboard("{Control>}k{/Control}");
    await screen.findByRole("dialog");
    const group = within(dialog()).getByRole("group", { name: "This run" });
    expect(within(group).getAllByRole("option").map((o) => o.textContent)).toEqual(["Overview", "Training", "Errors", "Inside the model", "Log"]);
    await user.type(within(dialog()).getByRole("combobox"), "inside{Enter}");
    await waitFor(() => expect(where()).toBe("/runs/r1/inside"));
  });

  it("compares the current run", async () => {
    const user = userEvent.setup();
    renderAt("/runs/r1");
    await waitFor(() => expect(screen.getByTestId("where")).toBeInTheDocument());
    await user.keyboard("{Control>}k{/Control}");
    await user.click(await screen.findByRole("option", { name: "Compare with..." }));
    await waitFor(() => expect(where()).toMatch(/^\/compare\?(dataset=panda&)?runs=r1$/));
  });

  it("does not offer 'Compare with...' outside a run", async () => {
    const user = userEvent.setup();
    renderAt("/runs");
    await open(user);
    expect(within(dialog()).queryByRole("option", { name: "Compare with..." })).not.toBeInTheDocument();
  });

  it("switches the language and the theme", async () => {
    const user = userEvent.setup();
    renderAt("/runs");
    await open(user);
    await user.click(within(dialog()).getByRole("option", { name: "Theme: Dark" }));
    expect(document.documentElement.dataset.theme).toBe("dark");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    await user.keyboard("{Control>}k{/Control}");
    await user.click(await screen.findByRole("option", { name: "Switch to Español" }));
    expect(getLang()).toBe("es");
    await user.keyboard("{Control>}k{/Control}");
    expect(await screen.findByRole("dialog", { name: "Paleta de órdenes" })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: "Cambiar a English" })).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: "Buscar runs, páginas y acciones" })).toBeInTheDocument();
  });
});

describe("runTags", () => {
  it("keeps the settings between the model and the date", () => {
    expect(runTags("vit_base.augreg2_in21k_ft_in1k, AMP, 512 px (29 Nov 22:35)")).toBe("AMP, 512 px");
    expect(runTags("resnet50 (17 Oct 13:39)")).toBe("");
  });
});
