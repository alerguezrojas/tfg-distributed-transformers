// Hooks of the scroll policy (the decisions are in scroll.ts): restoring the position on back and
// forward, and going to the top on a new route.
import { useEffect, useLayoutEffect, useRef } from "react";
import { useLocation, useNavigationType } from "react-router-dom";
import {
  decideScroll,
  readPositions,
  restoreStep,
  withPosition,
  writePositions,
  type Place,
} from "./scroll";

const session = (): Storage | null => {
  try {
    return typeof sessionStorage === "object" ? sessionStorage : null;
  } catch {
    return null;
  }
};

const toTop = () => window.scrollTo({ top: 0, left: 0, behavior: "instant" as ScrollBehavior });

/** The element an ``#anchor`` points to (the id is URL-encoded in the hash). */
function anchorOf(hash: string): HTMLElement | null {
  if (!hash) return null;
  let id = hash.slice(1);
  try {
    id = decodeURIComponent(id);
  } catch {
    // keep the raw id
  }
  return document.getElementById(id);
}

/** Scroll policy of the app, mounted once in the layout:
 * a new route starts at the top (or at its ``#anchor``), back and forward return to where the page
 * was (waiting for it to grow while its data arrives), and a change of the query that is state of
 * the view leaves the scroll alone. The browser's own restoration is switched off. */
export function useScrollRestoration(): void {
  const location = useLocation();
  const nav = useNavigationType();
  const positions = useRef<Record<string, number>>(readPositions(session()));
  const last = useRef<{ key: string; place: Place } | null>(null);
  const y = useRef({ at: 0, busy: false });
  const stop = useRef<() => void>(() => undefined);

  useEffect(() => {
    const prev = history.scrollRestoration;
    history.scrollRestoration = "manual";
    const onScroll = () => {
      // While a restore runs the page is still growing: its scroll events are not the reader's.
      if (!y.current.busy) y.current.at = window.scrollY;
    };
    const save = () => {
      if (last.current) positions.current = withPosition(positions.current, last.current.key, y.current.at);
      writePositions(session(), positions.current);
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("pagehide", save);
    return () => {
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("pagehide", save);
      history.scrollRestoration = prev;
    };
  }, []);

  useLayoutEffect(() => {
    const place: Place = { pathname: location.pathname, search: location.search, hash: location.hash };
    const before = last.current;
    // The position the page we leave was at: ``y`` only changes on a scroll event of the user, not
    // on the layout that the new page triggers.
    if (before && before.key !== location.key) {
      positions.current = withPosition(positions.current, before.key, y.current.at);
      writePositions(session(), positions.current);
    }
    last.current = { key: location.key, place };
    stop.current();
    stop.current = () => undefined;
    const action = decideScroll(nav, before?.place ?? null, place);
    if (action === "top") {
      toTop();
      y.current.at = 0;
    } else if (action === "restore") {
      const saved = positions.current[location.key];
      if (saved !== undefined) stop.current = follow(() => saved, y.current);
      else if (location.hash) stop.current = follow(() => anchorTop(location.hash), y.current);
    } else if (action === "hash") {
      stop.current = follow(() => anchorTop(location.hash), y.current);
    }
  }, [location.key, location.pathname, location.search, location.hash, nav]);

  useEffect(() => () => stop.current(), []);
}

function anchorTop(hash: string): number | null {
  const el = anchorOf(hash);
  if (!el) return null;
  const margin = parseFloat(getComputedStyle(el).scrollMarginTop) || 0;
  return Math.max(0, el.getBoundingClientRect().top + window.scrollY - margin);
}

/** Scroll to ``target()`` (null while it does not exist yet) and keep trying while the page grows,
 * until it is stable, ~2 s pass or the reader scrolls by themselves. Returns the way to cancel. */
function follow(target: () => number | null, pos: { at: number; busy: boolean }): () => void {
  const start = performance.now();
  let reachedAt: number | null = null;
  let id = 0;
  let ended = false;
  pos.busy = true;
  const end = () => {
    ended = true;
    pos.busy = false;
    pos.at = window.scrollY;
    cancelAnimationFrame(id);
    for (const ev of ["wheel", "touchstart", "keydown", "pointerdown"] as const) window.removeEventListener(ev, end);
  };
  for (const ev of ["wheel", "touchstart", "keydown", "pointerdown"] as const) window.addEventListener(ev, end, { passive: true });
  const tick = () => {
    if (ended) return;
    const to = target();
    const now = performance.now();
    if (to === null) {
      if (now - start >= 2000) return end();
      id = requestAnimationFrame(tick);
      return;
    }
    const current = window.scrollY;
    const step = restoreStep({
      target: to,
      current,
      docHeight: document.documentElement.scrollHeight,
      viewport: window.innerHeight,
      settledMs: reachedAt === null ? 0 : now - reachedAt,
      elapsedMs: now - start,
    });
    if (step === "done") return end();
    if (step === "scroll") {
      window.scrollTo({ top: to, left: 0, behavior: "instant" as ScrollBehavior });
      pos.at = to;
      reachedAt = null;
    } else if (Math.abs(current - to) <= 1 && reachedAt === null) reachedAt = now;
    id = requestAnimationFrame(tick);
  };
  tick();
  return end;
}
