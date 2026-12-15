import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { ReplayClock } from "./replay";

function reducedMotion(): boolean {
  return typeof matchMedia === "function" && !!matchMedia("(prefers-reduced-motion: reduce)")?.matches;
}

/** The clock of a replay of ``count`` epochs. It only runs after someone presses play; with
 * reduced motion it goes from epoch to epoch without drawing what lies between. */
export function useReplayClock(count: number): ReplayClock {
  const [clock] = useState(() => new ReplayClock(count, !reducedMotion()));
  useEffect(() => clock.resize(count), [clock, count]);
  const playing = useSyncExternalStore(clock.subscribe, () => clock.playing);
  useEffect(() => {
    if (!playing) return;
    let last: number | null = null;
    let frame = requestAnimationFrame(function step(now) {
      // A tab that was in the background comes back where it was, not many epochs later.
      if (last !== null) clock.tick(Math.min(100, now - last));
      last = now;
      if (clock.playing) frame = requestAnimationFrame(step);
    });
    return () => cancelAnimationFrame(frame);
  }, [clock, playing]);
  return clock;
}

/** The last epoch reached; the component renders again only when it changes. */
export const useEpochIndex = (clock: ReplayClock): number => useSyncExternalStore(clock.subscribe, () => clock.index);
export const usePlaying = (clock: ReplayClock): boolean => useSyncExternalStore(clock.subscribe, () => clock.playing);
export const useSpeed = (clock: ReplayClock) => useSyncExternalStore(clock.subscribe, () => clock.speed);

/** Calls ``draw`` at every move of the clock and whenever ``draw`` itself changes: the figures
 * write to the DOM from it, without going through React sixty times a second. */
export function useFrame(clock: ReplayClock, draw: () => void): void {
  useEffect(() => {
    draw();
    return clock.subscribe(draw);
  }, [clock, draw]);
}

/** Width and height of an element, kept up to date. */
export function useSize<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver !== "function") return;
    const watch = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }));
    watch.observe(el);
    return () => watch.disconnect();
  }, []);
  return [ref, size] as const;
}
