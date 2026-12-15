// Cells of the HTML heatmaps (confusion matrix, blocks, modules): one hue, from the quiet surface to
// the accent, and the ink that reads on each step in both themes.

/** Background of a cell at ``u`` (0-1) of its scale. */
export const heatBackground = (u: number): string =>
  `color-mix(in srgb, var(--accent) ${Math.round(100 * Math.min(Math.max(u, 0), 1))}%, var(--surface-2))`;

/** From this share on the accent is dark (or, in the dark theme, light) enough for its own ink. */
const DEEP = 0.72;
export const heatInk = (u: number): string => (u >= DEEP ? "text-on-accent" : "text-ink");
