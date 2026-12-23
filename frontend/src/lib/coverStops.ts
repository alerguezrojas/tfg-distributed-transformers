// The three stops of the root page: the cover, what the app does and the list of runs. Pure; the
// hook that moves the page is in components/landing/useStops.ts.

export interface Stop {
  top: number;
  height: number;
}

/** What a scroll of ``delta`` px does at ``y``: the browser's own scroll ("free"), or going to a
 * place of the page. ``stops`` are in order and the last one is the list, which scrolls freely. */
export function moveFrom(stops: Stop[], y: number, view: number, delta: number): number | "free" {
  const last = stops.at(-1);
  if (!last || !delta) return "free";
  // In the list: free, but the way up stops at its head before leaving it.
  if (y > last.top + 1) return delta < 0 && y + delta < last.top ? last.top : "free";
  if (y >= last.top - 1 && delta > 0) return "free";
  let i = 0;
  while (i + 1 < stops.length && stops[i + 1]!.top <= y + 1) i++;
  const here = stops[i]!;
  // A stop taller than the screen is read to its end (or its head) before leaving it.
  const end = here.top + here.height - view;
  if (delta > 0) {
    if (end > y + 1) return y + delta < end ? "free" : end;
    return stops[i + 1]!.top;
  }
  if (y > here.top + 1) return end > here.top + 1 && y + delta > here.top ? "free" : here.top;
  if (i === 0) return "free";
  const before = stops[i - 1]!;
  return Math.max(before.top, before.top + before.height - view);
}

/** Where to rest when the page was left between two stops (the scroll bar, a jump of the focus), or
 * null where it is fine. ``focus`` is what has the focus, if it is on screen: it stays on it (coming
 * back with Shift+Tab, the browser may scroll only a little). */
export function restAt(stops: Stop[], y: number, view: number, focus: Stop | null = null): number | null {
  const last = stops.at(-1);
  if (!last || y >= last.top - 1) return null;
  const fits = stops.some((s) => y >= s.top - 1 && y <= Math.max(s.top, s.top + s.height - view) + 1);
  if (fits) return null;
  const places = stops.flatMap((s, i) => (i === stops.length - 1 ? [s.top] : [s.top, Math.max(s.top, s.top + s.height - view)]));
  const kept = focus ? places.filter((p) => focus.top >= p && focus.top + focus.height <= p + view) : [];
  return (kept.length ? kept : places).reduce((a, b) => (Math.abs(b - y) < Math.abs(a - y) ? b : a));
}

/** Slow at both ends. */
export const ease = (t: number) => (t < 0.5 ? 4 * t ** 3 : 1 - (2 - 2 * t) ** 3 / 2);
