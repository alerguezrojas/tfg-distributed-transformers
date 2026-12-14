// Logic of the scroll policy of the whole app (docs/web_v2.md, "Navegación"). Pure: the hooks that
// apply it are in scrollHooks.ts.

export interface Place {
  pathname: string;
  search: string;
  hash: string;
}

export type NavType = "PUSH" | "REPLACE" | "POP";

/** What the page does with the scroll after a navigation. */
export type ScrollAction = "top" | "keep" | "restore" | "hash";

/** Query parameters whose change is a different view of the same page: the scroll goes back up
 * (the mode of "Inside the model"). Any other parameter (``epoch``, ``sample``, ``block``,
 * filters...) is state of the view and the scroll stays where it is. */
export const MODE_PARAMS = ["mode"] as const;

/** What to do with the scroll when going from ``from`` to ``to`` (``from`` is null on the first
 * render). Back and forward restore the saved position; another route goes to the top (or to its
 * ``#anchor``); on the same route only a change of mode goes to the top. */
export function decideScroll(nav: NavType, from: Place | null, to: Place): ScrollAction {
  if (nav === "POP") return "restore";
  if (from === null) return to.hash ? "hash" : "keep";
  if (from.pathname !== to.pathname) return to.hash ? "hash" : "top";
  if (from.search !== to.search) {
    const a = new URLSearchParams(from.search);
    const b = new URLSearchParams(to.search);
    if (MODE_PARAMS.some((k) => a.get(k) !== b.get(k))) return "top";
  }
  return from.hash !== to.hash && to.hash ? "hash" : "keep";
}

/** The document is tall enough to scroll to ``y`` (the data of a page arrives after the page). */
export function canReach(y: number, docHeight: number, viewport: number): boolean {
  return docHeight - viewport >= y - 1;
}

export const RESTORE_TIMEOUT_MS = 2000;
export const RESTORE_SETTLE_MS = 350;

export interface RestoreInput {
  target: number;
  current: number;
  docHeight: number;
  viewport: number;
  /** For how long (ms) the page has been at the target. */
  settledMs: number;
  /** Time (ms) since the restore started. */
  elapsedMs: number;
}

export type RestoreStep = "scroll" | "wait" | "done";

/** One tick of a restore: scroll when the page already reaches the position and is not there, wait
 * while it is not tall enough (the data is still coming), stop when it has stayed at the target for
 * a while or the time is up. */
export function restoreStep(i: RestoreInput): RestoreStep {
  if (i.elapsedMs >= RESTORE_TIMEOUT_MS) return "done";
  if (!canReach(i.target, i.docHeight, i.viewport)) return "wait";
  if (Math.abs(i.current - i.target) > 1) return "scroll";
  return i.settledMs >= RESTORE_SETTLE_MS ? "done" : "wait";
}

const STORE = "paravit.scroll";
const KEPT = 60;

/** The saved positions (by ``location.key``); they survive a reload in sessionStorage. */
export function readPositions(storage: Pick<Storage, "getItem"> | null): Record<string, number> {
  try {
    const raw = storage?.getItem(STORE);
    const parsed: unknown = raw ? JSON.parse(raw) : {};
    if (!parsed || typeof parsed !== "object") return {};
    return Object.fromEntries(Object.entries(parsed).filter(([, v]) => typeof v === "number" && Number.isFinite(v)));
  } catch {
    return {};
  }
}

/** ``positions`` with ``key`` at ``y`` and only the latest ``KEPT`` entries. */
export function withPosition(positions: Record<string, number>, key: string, y: number): Record<string, number> {
  const next = { ...positions };
  delete next[key];
  next[key] = Math.max(0, Math.round(y));
  const keys = Object.keys(next);
  for (const k of keys.slice(0, Math.max(0, keys.length - KEPT))) delete next[k];
  return next;
}

export function writePositions(storage: Pick<Storage, "setItem"> | null, positions: Record<string, number>): void {
  try {
    storage?.setItem(STORE, JSON.stringify(positions));
  } catch {
    // Storage full or blocked: back still works within the session, from memory.
  }
}

/** The section of ``tops`` (distance of each one to the top of the screen, in page order) that is
 * being read: the last one whose top has passed ``offset``; the first one before any has. */
export function activeSection(tops: number[], offset: number): number {
  let active = 0;
  tops.forEach((top, i) => {
    if (top <= offset) active = i;
  });
  return active;
}
