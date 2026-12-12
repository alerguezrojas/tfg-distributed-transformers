import { act, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { setCurrentLang } from "../../i18n";
import { SectionNav } from "./SectionNav";

const ITEMS = [
  { id: "summary", label: "Summary" },
  { id: "learned", label: "Learning" },
  { id: "details", label: "Details" },
];

function Where() {
  const l = useLocation();
  return <p data-testid="where">{`${l.pathname}${l.search}${l.hash}`}</p>;
}

function page(ids: string[]) {
  return (
    <MemoryRouter initialEntries={["/runs/a?epoch=3"]}>
      <SectionNav items={ITEMS} />
      {ids.map((id) => (
        <section key={id} id={id}>
          {id}
        </section>
      ))}
      <Where />
    </MemoryRouter>
  );
}

// jsdom has no layout: each section sits at the top given here (the bars end at 0).
function layout(tops: Record<string, number>) {
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
    const top = tops[this.id] ?? 0;
    return { top, bottom: top + 100, left: 0, right: 0, width: 0, height: 100, x: 0, y: top, toJSON: () => ({}) };
  });
}

beforeEach(() => {
  setCurrentLang("en");
  Object.defineProperty(window, "innerHeight", { configurable: true, value: 800 });
  Object.defineProperty(document.documentElement, "scrollHeight", { configurable: true, value: 5000 });
  Object.defineProperty(window, "scrollY", { configurable: true, value: 0 });
});
afterEach(() => vi.restoreAllMocks());

describe("SectionNav", () => {
  it("is a labelled navigation with a real anchor per section, keeping the query", async () => {
    layout({ summary: 0, learned: 900, details: 1800 });
    render(page(["summary", "learned", "details"]));
    const nav = await screen.findByRole("navigation", { name: "On this page" });
    const links = nav.querySelectorAll("a");
    expect([...links].map((a) => a.textContent)).toEqual(["Summary", "Learning", "Details"]);
    expect(links[1]).toHaveAttribute("href", "/runs/a?epoch=3#learned");
  });

  it("leaves out the sections the page does not have, and draws nothing for fewer than two", async () => {
    layout({});
    const { unmount } = render(page(["summary", "details"]));
    const nav = await screen.findByRole("navigation", { name: "On this page" });
    expect([...nav.querySelectorAll("a")].map((a) => a.textContent)).toEqual(["Summary", "Details"]);
    unmount();
    render(page(["summary"]));
    expect(screen.queryByRole("navigation", { name: "On this page" })).not.toBeInTheDocument();
  });

  it("marks the section being read", async () => {
    layout({ summary: -1500, learned: 10, details: 900 });
    render(page(["summary", "learned", "details"]));
    const nav = await screen.findByRole("navigation", { name: "On this page" });
    const current = nav.querySelector("[aria-current]");
    expect(current).toHaveTextContent("Learning");
    expect(nav.querySelectorAll("[aria-current]")).toHaveLength(1);
  });

  it("goes to the anchor replacing the entry, and keeps the query", async () => {
    layout({ summary: 0, learned: 900, details: 1800 });
    render(page(["summary", "learned", "details"]));
    await userEvent.click(await screen.findByRole("link", { name: "Details" }));
    expect(screen.getByTestId("where")).toHaveTextContent("/runs/a?epoch=3#details");
  });

  it("scrolls to the anchor itself when it is already in the address", async () => {
    layout({ summary: 0, learned: 900, details: 1800 });
    const scrollIntoView = vi.fn();
    Element.prototype.scrollIntoView = scrollIntoView;
    render(
      <MemoryRouter initialEntries={["/runs/a#details"]}>
        <SectionNav items={ITEMS} />
        <section id="summary" />
        <section id="details" />
      </MemoryRouter>,
    );
    await act(async () => {});
    await userEvent.click(await screen.findByRole("link", { name: "Details" }));
    expect(scrollIntoView).toHaveBeenCalled();
  });
});
