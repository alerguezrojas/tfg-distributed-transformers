// Sizes of the sticky bars (docs/web_v2.md, "Navegación"). Pure.

/** Whether a sticky block of height ``h`` fits in what the sticky bars leave of the screen
 * (``top`` is the space they take, ``gap`` the air above and below it). */
export function fitsSticky(h: number, viewport: number, top: number, gap = 16): boolean {
  return h <= viewport - top - 2 * gap;
}
