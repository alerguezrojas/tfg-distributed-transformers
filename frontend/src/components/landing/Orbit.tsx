import { useEffect, useRef, type RefObject } from "react";
import { LAP_S, PATCHES, places, track, type Track } from "../../lib/cover";

const SOURCE = "/landing/pictures.webp";
const ENTER_MS = 1400;

/** The pictures around the name, on a canvas behind it. They fade in once, turn while ``moving`` and
 * make way as the reader scrolls; standing still, only a change of size draws again. */
export function Orbit({ name, moving }: { name: RefObject<HTMLElement | null>; moving: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const turn = useRef(0.03);
  const shown = useRef(0); // how far the entrance has got, kept when it stops and starts again

  useEffect(() => {
    const el = canvas.current;
    const ctx = el?.getContext("2d");
    const title = name.current;
    if (!el || !ctx || !title) return;
    const img = new Image();
    let ready = false;
    let id = 0;
    let last = 0;
    let visible = true;
    let fit: { key: string; track: Track } | null = null; // worked out again only when a size changes

    const draw = () => {
      const w = el.clientWidth;
      const h = el.clientHeight;
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      if (el.width !== Math.round(w * ratio) || el.height !== Math.round(h * ratio)) {
        el.width = Math.round(w * ratio);
        el.height = Math.round(h * ratio);
      }
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const box = title.getBoundingClientRect();
      const own = el.getBoundingClientRect();
      const cx = box.left - own.left + box.width / 2;
      const cy = box.top - own.top + box.height / 2;
      const key = [w, h, box.width, box.height].map(Math.round).join(" ");
      if (fit?.key !== key) fit = { key, track: track({ width: w, height: h, halfW: box.width / 2, halfH: box.height / 2 }) };
      const tr = fit.track;
      const enter = 1 - (1 - shown.current) ** 3;
      const away = moving ? Math.min(Math.max(-own.top / h, 0), 1) : 0;
      const grow = 1 + 0.12 * (1 - enter) + 0.5 * away;
      ctx.globalAlpha = enter;
      const side = img.naturalHeight;
      const cut = side / PATCHES;
      for (const p of places({ ...tr, rx: tr.rx * grow, ry: tr.ry * grow }, turn.current)) {
        if (p.gap === 0) {
          ctx.drawImage(img, p.picture * side, 0, side, side, cx + p.x - p.size / 2, cy + p.y - p.size / 2, p.size, p.size);
          continue;
        }
        const patch = p.size / PATCHES;
        const step = patch * (1 + p.gap);
        const start = -(step * (PATCHES - 1) + patch) / 2;
        for (let r = 0; r < PATCHES; r++)
          for (let c = 0; c < PATCHES; c++)
            ctx.drawImage(img, p.picture * side + c * cut, r * cut, cut, cut, cx + p.x + start + c * step, cy + p.y + start + r * step, patch, patch);
      }
    };

    const tick = (now: number) => {
      const dt = last ? Math.min(now - last, 100) : 0;
      last = now;
      turn.current = (turn.current + dt / 1000 / LAP_S) % 1;
      shown.current = Math.min(shown.current + dt / ENTER_MS, 1);
      draw();
      id = requestAnimationFrame(tick);
    };
    const run = () => {
      cancelAnimationFrame(id);
      last = 0;
      if (!ready) return;
      if (moving && visible) id = requestAnimationFrame(tick);
      else if (!moving) {
        shown.current = 1;
        draw();
      }
    };

    img.onload = () => {
      ready = true;
      run();
    };
    img.src = SOURCE;
    const size = new ResizeObserver(() => ready && draw());
    size.observe(el);
    size.observe(title);
    // Out of sight it costs nothing.
    const seen = new IntersectionObserver(([e]) => {
      visible = !!e?.isIntersecting;
      run();
    });
    seen.observe(el);
    return () => {
      cancelAnimationFrame(id);
      img.onload = null;
      size.disconnect();
      seen.disconnect();
    };
  }, [name, moving]);

  return <canvas ref={canvas} aria-hidden className="pointer-events-none absolute inset-0 size-full" />;
}
