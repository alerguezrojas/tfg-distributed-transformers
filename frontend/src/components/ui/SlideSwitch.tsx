import type { ReactNode } from "react";
import { cn } from "../../lib/utils";

interface SlideSwitchProps<T extends string> {
  label: string;
  /** ``label`` is the accessible name and the tooltip; ``face`` is what is seen (an icon, two letters). */
  options: readonly { value: T; label: string; face: ReactNode }[];
  value: T;
  onChange: (value: T) => void;
}

/** A switch of two or three positions: a round knob that slides over the chosen one. */
export function SlideSwitch<T extends string>({ label, options, value, onChange }: SlideSwitchProps<T>) {
  const at = Math.max(options.findIndex((o) => o.value === value), 0);
  return (
    <div role="group" aria-label={label} className="relative inline-flex shrink-0 rounded-full bg-rule-soft p-0.5">
      <span
        aria-hidden
        className="absolute top-0.5 left-0.5 h-6 w-8 rounded-full bg-raised max-sm:w-7 shadow-[0_1px_3px_rgb(0_0_0/0.2)] transition-transform duration-300 ease-[cubic-bezier(0.3,1.3,0.5,1)] motion-reduce:transition-none"
        style={{ transform: `translateX(${at * 100}%)` }}
      />
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          aria-label={o.label}
          aria-pressed={o.value === value}
          title={o.label}
          onClick={() => onChange(o.value)}
          className={cn(
            "relative inline-flex h-6 w-8 max-sm:w-7 cursor-pointer items-center justify-center rounded-full text-xs transition-colors",
            o.value === value ? "font-medium text-ink" : "text-ink-2 hover:text-ink",
          )}
        >
          {o.face}
        </button>
      ))}
    </div>
  );
}
