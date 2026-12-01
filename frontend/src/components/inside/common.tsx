import { useEffect, useState, type ReactNode } from "react";
import type { SamplePoint } from "../../lib/api";

export function HowToRead({ children }: { children: ReactNode }) {
  return (
    <p className="text-sm text-muted-foreground">
      <span className="font-medium text-foreground">How to read it. </span>
      {children}
    </p>
  );
}

export function Notice({ children }: { children: ReactNode }) {
  return <p className="text-muted-foreground">{children}</p>;
}

/** Loading and error lines shared by every view; ``null`` when the data is there. */
export function queryStatus(q: { isPending: boolean; error: Error | null }, what: string): ReactNode {
  if (q.isPending) return <Notice>Loading {what}...</Notice>;
  if (q.error) return <p className="text-error">Could not load {what}: {q.error.message}</p>;
  return null;
}

interface SliderProps {
  label: string;
  max: number;
  value: number;
  text: (i: number) => string;
  onCommit: (i: number) => void;
}

/** Range input that tells its parent only once the hand stops (each value is a request). */
export function Slider({ label, max, value, text, onCommit }: SliderProps) {
  const [draft, setDraft] = useState<number | null>(null);
  useEffect(() => {
    if (draft === null) return;
    const t = setTimeout(() => {
      onCommit(draft);
      setDraft(null);
    }, 150);
    return () => clearTimeout(t);
  }, [draft, onCommit]);
  const shown = draft ?? value;
  return (
    <label className="flex min-w-56 flex-1 flex-col gap-1 text-sm">
      <span className="text-muted-foreground">
        {label}: <span className="text-foreground tabular-nums">{text(shown)}</span>
      </span>
      <input
        type="range"
        min={0}
        max={max}
        step={1}
        value={shown}
        onChange={(e) => setDraft(Number(e.target.value))}
        className="accent-primary"
      />
    </label>
  );
}

export function sampleText(samples: SamplePoint[]): (i: number) => string {
  return (i) => {
    const s = samples[i];
    return s ? `epoch ${s.epoch}, batch ${s.batch}` : "-";
  };
}
