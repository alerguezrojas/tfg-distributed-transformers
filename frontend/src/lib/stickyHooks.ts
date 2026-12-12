// Hooks of the sticky bars: publish the height they take as CSS (--sticky-top, index.css) and
// know whether a sticky block still fits under them.
import { useEffect, useLayoutEffect, useState } from "react";
import { fitsSticky } from "./sticky";

/** Publishes the height of the element as ``--<name>-measured`` on the root, for the CSS that
 * places everything that is sticky under it (see ``--sticky-top`` in index.css). Returns the ref. */
export function useStickyHeight<T extends HTMLElement>(name: string): (node: T | null) => void {
  // The element is state, not a ref: the page may draw it after its first render (data loading).
  const [node, setNode] = useState<T | null>(null);
  useLayoutEffect(() => {
    const root = document.documentElement;
    if (!node || typeof ResizeObserver === "undefined") return;
    const apply = () => root.style.setProperty(`--${name}-measured`, `${Math.round(node.getBoundingClientRect().height)}px`);
    apply();
    const ro = new ResizeObserver(apply);
    ro.observe(node);
    return () => {
      ro.disconnect();
      root.style.removeProperty(`--${name}-measured`);
    };
  }, [node, name]);
  return setNode;
}

/** The space (px) the sticky bars take now, as the bars measured it. */
function stickyTop(): number {
  const style = document.documentElement.style;
  return ["--nav-h-measured", "--run-bar-h-measured", "--section-bar-h-measured"].reduce((sum, v) => sum + (parseFloat(style.getPropertyValue(v)) || 0), 0);
}

/** Whether a sticky block fits in the screen under the bars: a block taller than that cannot be
 * sticky, because its end would be out of reach until the end of the page. Returns the ref for the
 * block and the answer (true while it is not known, as in a test without layout). */
export function useFitsSticky<T extends HTMLElement>(): [(node: T | null) => void, boolean] {
  const [node, setNode] = useState<T | null>(null);
  const [fits, setFits] = useState(true);
  useEffect(() => {
    if (!node || typeof ResizeObserver === "undefined") return;
    const check = () => {
      const h = node.getBoundingClientRect().height;
      if (h > 0) setFits(fitsSticky(h, window.innerHeight, stickyTop()));
    };
    check();
    const ro = new ResizeObserver(check);
    ro.observe(node);
    window.addEventListener("resize", check);
    return () => {
      ro.disconnect();
      window.removeEventListener("resize", check);
    };
  }, [node]);
  return [setNode, fits];
}
