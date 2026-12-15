// Logic of the command palette (Ctrl+K) that needs no React: the fuzzy match and the ordering of
// the results. The items themselves are built by components/CommandPalette.tsx.

export type PaletteGroup = "run" | "pages" | "datasets" | "models" | "actions" | "runs";

/** Order in which the groups are listed. */
export const GROUP_ORDER: readonly PaletteGroup[] = ["run", "pages", "datasets", "models", "actions", "runs"];

export interface PaletteItem {
  id: string;
  group: PaletteGroup;
  label: string;
  /** Short grey text after the label (date, state, the id of a run). */
  hint?: string;
  /** More words the query can match (ids, model and dataset ids, dates). */
  keywords?: string;
  perform: () => void;
}

const WORD_START = /[\s/_\-.,:()]/;

/** Score of one word against ``text`` (both lower-case), or null when it does not match. A
 * substring beats a subsequence; starting a word or the text beats the middle of one; for a
 * subsequence (``vtb`` in ``vit base``) the fewer the gaps the better. Higher is better. */
function wordScore(word: string, text: string): number | null {
  const at = text.indexOf(word);
  if (at >= 0) {
    const boundary = at === 0 || WORD_START.test(text.charAt(at - 1));
    return 1000 - at + (boundary ? 200 : 0) + (at === 0 ? 100 : 0);
  }
  // Letters that are only in order are a weak match: short words must be found whole, and the
  // letters may not be spread far apart ('17 oct' must not find a run that has those letters
  // scattered over its id).
  if (word.length < 3) return null;
  let i = 0;
  let gaps = 0;
  let last = -1;
  for (const ch of word) {
    i = text.indexOf(ch, i);
    if (i < 0) return null;
    if (last >= 0) gaps += i - last - 1;
    last = i;
    i += 1;
  }
  return gaps > word.length * 2 ? null : Math.max(1, 400 - gaps * 8 - last);
}

/** How well ``query`` matches ``text``: every word of the query must match (in any order), and the
 * score is the sum. An empty query matches everything with 0. Case and accents are ignored. */
export function fuzzyScore(query: string, text: string): number | null {
  const words = fold(query).split(/\s+/).filter(Boolean);
  if (!words.length) return 0;
  const hay = fold(text);
  let total = 0;
  for (const w of words) {
    const s = wordScore(w, hay);
    if (s === null) return null;
    total += s;
  }
  return total;
}

function fold(s: string): string {
  return s.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();
}

/** The items that match ``query``, grouped in ``GROUP_ORDER`` and best first within each group
 * (the order of ``items`` breaks ties, so the newest run stays first). ``perGroup`` caps each
 * group; the empty query uses the cap of ``emptyCap`` for the runs, which would be too many. */
export function search(
  items: readonly PaletteItem[],
  query: string,
  caps: { perGroup?: number; emptyRuns?: number } = {},
): PaletteItem[] {
  const perGroup = caps.perGroup ?? 8;
  const empty = !query.trim();
  const out: PaletteItem[] = [];
  for (const group of GROUP_ORDER) {
    const scored = items
      .filter((i) => i.group === group)
      .map((item, order) => ({ item, order, score: fuzzyScore(query, `${item.label} ${item.hint ?? ""} ${item.keywords ?? ""}`) }))
      .filter((s): s is { item: PaletteItem; order: number; score: number } => s.score !== null)
      .sort((a, b) => b.score - a.score || a.order - b.order);
    // Without a query the runs are capped and the datasets and models stay out (their pages are in Pages).
    const cap = empty ? (group === "runs" ? (caps.emptyRuns ?? 5) : group === "datasets" || group === "models" ? 0 : perGroup) : perGroup;
    out.push(...scored.slice(0, cap).map((s) => s.item));
  }
  return out;
}

/** Next index when moving by ``step`` in a list of ``n`` items, wrapping at the ends. */
export function moveIndex(index: number, step: number, n: number): number {
  if (n <= 0) return 0;
  return (((index + step) % n) + n) % n;
}

/** Whether the shortcut of the palette was pressed: Ctrl+K, or Cmd+K on a Mac. */
export function isPaletteKey(e: Pick<KeyboardEvent, "key" | "ctrlKey" | "metaKey" | "altKey" | "shiftKey">): boolean {
  return (e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === "k";
}

/** True on Apple platforms, where the shortcut is written Cmd+K. */
export function isMac(): boolean {
  return typeof navigator === "object" && /mac|iphone|ipad/i.test(navigator.platform || navigator.userAgent || "");
}
