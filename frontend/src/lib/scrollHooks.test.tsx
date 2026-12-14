import { act, render } from "@testing-library/react";
import { useEffect } from "react";
import { Link, MemoryRouter, Route, Routes, useNavigate, type NavigateFunction, type NavigateOptions, type To } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useScrollRestoration } from "./scrollHooks";

const holder: { navigate: NavigateFunction | null } = { navigate: null };
const go = ((to: To | number, options?: NavigateOptions) => (holder.navigate as (to: To | number, o?: NavigateOptions) => void)(to, options)) as NavigateFunction;
function Shell() {
  useScrollRestoration();
  const navigate = useNavigate();
  useEffect(() => {
    holder.navigate = navigate;
  }, [navigate]);
  return (
    <>
      <Link to="/b">b</Link>
      <Routes>
        <Route path="*" element={<p>page</p>} />
      </Routes>
    </>
  );
}

let scrollY = 0;
let docHeight = 5000;
let scrollTo: ReturnType<typeof vi.fn>;

beforeEach(() => {
  vi.useFakeTimers();
  scrollY = 0;
  docHeight = 5000;
  scrollTo = vi.fn((arg: ScrollToOptions) => {
    scrollY = arg.top ?? 0;
  });
  window.scrollTo = scrollTo as unknown as typeof window.scrollTo;
  Object.defineProperty(window, "scrollY", { configurable: true, get: () => scrollY });
  Object.defineProperty(window, "innerHeight", { configurable: true, value: 800 });
  Object.defineProperty(document.documentElement, "scrollHeight", { configurable: true, get: () => docHeight });
  sessionStorage.clear();
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

const scrolled = (y: number) => {
  scrollY = y;
  act(() => {
    window.dispatchEvent(new Event("scroll"));
  });
};
const frames = (ms: number) => act(() => void vi.advanceTimersByTime(ms));

function mount(initial = "/a") {
  render(
    <MemoryRouter initialEntries={[initial]}>
      <Shell />
    </MemoryRouter>,
  );
  scrollTo.mockClear();
}

describe("useScrollRestoration", () => {
  it("turns the browser's own restoration off", () => {
    mount();
    expect(history.scrollRestoration).toBe("manual");
  });

  it("goes to the top on another route and leaves the scroll when only the query changes", () => {
    mount("/a?epoch=1");
    scrolled(1200);
    act(() => go("/a?epoch=2"));
    expect(scrollTo).not.toHaveBeenCalled();
    act(() => go("/b"));
    expect(scrollTo).toHaveBeenCalledWith(expect.objectContaining({ top: 0 }));
  });

  it("goes to the top when the mode changes", () => {
    mount("/a");
    scrolled(900);
    act(() => go("/a?mode=bench", { replace: true }));
    expect(scrollTo).toHaveBeenCalledWith(expect.objectContaining({ top: 0 }));
  });

  it("restores the position on back, waiting for the page to be tall enough", () => {
    mount("/a");
    scrolled(1500);
    act(() => go("/b"));
    docHeight = 300; // the page is still loading
    scrollY = 0;
    act(() => go(-1));
    frames(200);
    expect(scrollY).toBe(0);
    docHeight = 5000; // the data arrived
    frames(100);
    expect(scrollY).toBe(1500);
  });

  it("gives up when the reader scrolls by themselves", () => {
    mount("/a");
    scrolled(1500);
    act(() => go("/b"));
    docHeight = 300;
    scrollY = 0;
    act(() => go(-1));
    frames(100);
    act(() => {
      window.dispatchEvent(new Event("wheel"));
    });
    docHeight = 5000;
    frames(500);
    expect(scrollY).toBe(0);
  });

  it("stops trying after about two seconds", () => {
    mount("/a");
    scrolled(1500);
    act(() => go("/b"));
    docHeight = 300;
    scrollY = 0;
    act(() => go(-1));
    frames(2500);
    docHeight = 5000;
    frames(500);
    expect(scrollY).toBe(0);
  });
});
