import { useCallback, useEffect, useRef } from "react";
import { ease, moveFrom, restAt, type Stop } from "../../lib/coverStops";

const IDS = ["cover", "what", "list"];
const TRAVEL_MS = 900;
/** The push that brought us here is over when the wheel has been quiet this long, when it speeds up
 * (the inertia of a trackpad only slows down) or, at the latest, this long after arriving. */
const QUIET_MS = 140;
const TAIL_MS = 900;

const KEYS: Record<string, number> = { ArrowDown: 1, PageDown: 1, " ": 1, ArrowUp: -1, PageUp: -1 };

/** One gesture, one stop: the wheel and the keys take the page from the cover to what the app does
 * and to the list of runs, each filling the screen. On a touch screen the browser does it (scroll
 * snap, index.css). Returns the way to go to a stop from a link. */
export function useStops(still: () => boolean): (id: string) => void {
  const travel = useRef<(to: number) => void>(() => undefined);

  useEffect(() => {
    const root = document.documentElement;
    root.dataset.stops = "";
    let frame = 0;
    let moving = false;
    let arrived = 0;
    let lastWheel = 0;
    let lastDelta = 0;
    let holding = false; // the rest of the gesture that brought us here does nothing

    const stops = (): Stop[] =>
      IDS.flatMap((id) => {
        const el = document.getElementById(id);
        if (!el) return [];
        const r = el.getBoundingClientRect();
        return [{ top: Math.round(r.top + window.scrollY), height: r.height }];
      });
    const jump = (top: number) => window.scrollTo({ top, behavior: "instant" });
    const stop = () => {
      cancelAnimationFrame(frame);
      moving = false;
      delete root.dataset.travelling;
      arrived = performance.now();
    };
    const go = (to: number) => {
      stop();
      const from = window.scrollY;
      if (Math.abs(to - from) < 1) return;
      if (still()) {
        jump(to);
        return;
      }
      moving = true;
      root.dataset.travelling = "";
      const start = performance.now();
      const time = TRAVEL_MS * Math.min(1, 0.45 + Math.abs(to - from) / window.innerHeight);
      const step = (now: number) => {
        const t = Math.min(Math.max((now - start) / time, 0), 1);
        jump(from + (to - from) * ease(t));
        if (t < 1) frame = requestAnimationFrame(step);
        else stop();
      };
      frame = requestAnimationFrame(step);
    };
    travel.current = go;

    const elsewhere = (e: Event) => e.defaultPrevented || (e.target instanceof Element && !!e.target.closest("[role=dialog], input, select, textarea"));
    const onWheel = (e: WheelEvent) => {
      if (e.ctrlKey || Math.abs(e.deltaX) > Math.abs(e.deltaY) || elsewhere(e)) return;
      const now = performance.now();
      const quiet = now - lastWheel > QUIET_MS;
      const pushed = Math.abs(e.deltaY) > lastDelta * 1.6 + 4;
      lastWheel = now;
      lastDelta = Math.abs(e.deltaY);
      if (moving) {
        e.preventDefault();
        return;
      }
      if (holding && !quiet && !pushed && now - arrived < TAIL_MS) {
        e.preventDefault();
        return;
      }
      holding = false;
      const px = e.deltaMode === 1 ? e.deltaY * 32 : e.deltaMode === 2 ? e.deltaY * window.innerHeight : e.deltaY;
      const to = moveFrom(stops(), window.scrollY, window.innerHeight, px);
      if (to === "free") return;
      e.preventDefault();
      holding = true;
      go(to);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.altKey || e.ctrlKey || e.metaKey || elsewhere(e)) return;
      let dir = KEYS[e.key];
      if (!dir) return;
      if (e.key === " ") {
        if (e.target instanceof Element && e.target.closest("button, a, summary")) return;
        if (e.shiftKey) dir = -1;
      }
      const px = dir * (e.key.startsWith("Arrow") ? 40 : window.innerHeight * 0.9);
      if (moving) {
        e.preventDefault();
        return;
      }
      const to = moveFrom(stops(), window.scrollY, window.innerHeight, px);
      if (to === "free") return;
      e.preventDefault();
      go(to);
    };
    const focused = (): Stop | null => {
      const el = document.activeElement;
      const box = el && el !== document.body ? el.getBoundingClientRect() : null;
      return box && box.height > 0 && box.top >= 0 && box.bottom <= window.innerHeight ? { top: box.top + window.scrollY, height: box.height } : null;
    };
    // Left halfway by other means (the scroll bar, the focus): it settles on the nearest.
    const onEnd = () => {
      if (moving) return;
      const to = restAt(stops(), window.scrollY, window.innerHeight, focused());
      if (to !== null) go(to);
    };
    window.addEventListener("wheel", onWheel, { passive: false });
    window.addEventListener("keydown", onKey);
    window.addEventListener("touchstart", stop, { passive: true });
    document.addEventListener("scrollend", onEnd);
    return () => {
      stop();
      delete root.dataset.stops;
      travel.current = () => undefined;
      window.removeEventListener("wheel", onWheel);
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("touchstart", stop);
      document.removeEventListener("scrollend", onEnd);
    };
  }, [still]);

  return useCallback((id: string) => {
    const el = document.getElementById(id);
    if (!el) return;
    travel.current(Math.round(el.getBoundingClientRect().top + window.scrollY));
    el.focus({ preventScroll: true });
  }, []);
}
