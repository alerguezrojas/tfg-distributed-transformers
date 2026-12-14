// Long tables are not put in a box with its own scroll (it traps the wheel): they show the first
// rows and a button for the rest. Pure.

/** The rows to draw: all of them when ``expanded`` or when folding would hide only a few
 * (``slack``), the first ``limit`` otherwise. */
export function visibleRows<T>(rows: readonly T[], expanded: boolean, limit: number, slack = 3): readonly T[] {
  return expanded || rows.length <= limit + slack ? rows : rows.slice(0, limit);
}

/** Whether the rows are folded at all (there is something to show with the button). */
export function isFolded(total: number, limit: number, slack = 3): boolean {
  return total > limit + slack;
}
