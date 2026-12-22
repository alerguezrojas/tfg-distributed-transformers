const BLANK = 250; // a JPEG white is rarely exactly 255

/** How many times a picture can be enlarged from its top left corner before its content is cut at
 * the bottom, from its RGBA pixels (``side`` x ``side``). 1 when the content passes the middle. */
export function blankZoom(rgba: ArrayLike<number>, side: number): number {
  let last = side - 1;
  const blankRow = (y: number) => {
    for (let x = 0; x < side; x++) {
      const i = (y * side + x) * 4;
      if (rgba[i]! < BLANK || rgba[i + 1]! < BLANK || rgba[i + 2]! < BLANK) return false;
    }
    return true;
  };
  while (last > 0 && blankRow(last)) last--;
  const filled = (last + 1) / side;
  return filled < 0.5 && !(last === 0 && blankRow(0)) ? 1 / filled : 1;
}
