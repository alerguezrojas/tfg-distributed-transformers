import { useEffect, useRef, type RefObject } from "react";
import { LAP_S } from "../../lib/cover";
import type { CoverScene } from "../../lib/coverScene";
import { useTheme } from "../../lib/theme";

const SOURCE = "/landing/pictures.webp";

/** The ring of pictures around the name, in 3D on a canvas behind it. It arrives turning fast and
 * settles; it leans a little with the pointer and opens up as the reader scrolls. Without WebGL there
 * is only the name. */
export function Orbit({ name, moving }: { name: RefObject<HTMLElement | null>; moving: boolean }) {
  const host = useRef<HTMLDivElement>(null);
  const { dark } = useTheme();
  const turn = useRef(0.02);
  const age = useRef(0); // seconds in motion: the entrance is not repeated after a stop
  const wake = useRef<() => void>(() => undefined);
  const going = useRef(moving);

  useEffect(() => {
    going.current = moving;
    wake.current();
  }, [moving]);

  useEffect(() => {
    const box = host.current;
    const title = name.current;
    if (!box || !title || typeof WebGL2RenderingContext === "undefined") return;
    // A canvas of its own for every scene: a context that was let go cannot be used again.
    const canvas = document.createElement("canvas");
    canvas.className = "absolute inset-0 size-full opacity-0 transition-opacity duration-700";
    box.append(canvas);
    let scene: CoverScene | null = null;
    let gone = false;
    let ready = false;
    let visible = true;
    let id = 0;
    let last = 0;
    const pointer = { x: 0, y: 0 };
    const lean = { x: 0, y: 0 };

    const fit = () => {
      const own = box.getBoundingClientRect();
      const t = title.getBoundingClientRect();
      if (!own.width || !own.height) return;
      scene?.fit(
        { width: own.width, height: own.height, centre: t.left - own.left + t.width / 2, middle: t.top - own.top + t.height / 2, halfW: t.width / 2, halfH: t.height / 2 },
        getComputedStyle(box.parentElement!).backgroundColor,
      );
    };
    const draw = () => scene?.draw(turn.current, lean, going.current ? Math.min(Math.max(window.scrollY / box.clientHeight, 0), 1) : 0);
    const tick = (now: number) => {
      const dt = last ? Math.min(now - last, 100) / 1000 : 0;
      last = now;
      age.current += dt;
      turn.current = (turn.current + (dt / LAP_S) * (1 + 16 * Math.exp(-age.current / 0.7))) % 1;
      const ease = 1 - Math.exp(-dt * 3);
      lean.x += (pointer.x - lean.x) * ease;
      lean.y += (pointer.y - lean.y) * ease;
      draw();
      id = requestAnimationFrame(tick);
    };
    const run = () => {
      cancelAnimationFrame(id);
      last = 0;
      if (!ready) return;
      if (!going.current) draw();
      else if (visible) id = requestAnimationFrame(tick);
    };
    wake.current = run;

    const onPointer = (e: PointerEvent) => {
      if (e.pointerType !== "mouse") return;
      pointer.x = (e.clientX / window.innerWidth) * 2 - 1;
      pointer.y = (e.clientY / window.innerHeight) * 2 - 1;
    };
    window.addEventListener("pointermove", onPointer, { passive: true });
    const size = new ResizeObserver(() => {
      if (!ready) return;
      fit();
      draw();
    });
    size.observe(box);
    size.observe(title);
    // Out of sight it costs nothing.
    const seen = new IntersectionObserver(([e]) => {
      visible = !!e?.isIntersecting;
      run();
    });
    seen.observe(box);

    void import("../../lib/coverScene").then((m) => {
      if (gone) return;
      try {
        scene = new m.CoverScene(canvas, SOURCE, () => {
          if (gone) return;
          ready = true;
          fit();
          draw();
          canvas.style.opacity = "1";
          run();
        });
      } catch {
        // No WebGL on this machine: the name alone is a cover too.
      }
    });
    return () => {
      gone = true;
      cancelAnimationFrame(id);
      wake.current = () => undefined;
      window.removeEventListener("pointermove", onPointer);
      size.disconnect();
      seen.disconnect();
      scene?.dispose();
      canvas.remove();
    };
  }, [name, dark]);

  return <div ref={host} aria-hidden className="pointer-events-none absolute inset-0" />;
}
