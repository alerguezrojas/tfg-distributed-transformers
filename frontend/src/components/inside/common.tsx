import { useEffect, useState, type ReactNode } from "react";
import { t, useT } from "../../i18n";
import type { SamplePoint } from "../../lib/api";
import { EmptyState, Fold } from "../ui/primitives";

/** How to read the chart above: closed until somebody asks for it. */
export function HowToRead({ children }: { children: ReactNode }) {
  const t = useT();
  return (
    <Fold summary={t("howto.prefix")}>
      <p className="m-0 max-w-4xl text-ui text-ink-2">{children}</p>
    </Fold>
  );
}

/** A sober empty or explanatory block: icon, one sentence and, if useful, the command. */
export function Notice({ children, command }: { children: ReactNode; command?: string }) {
  return <EmptyState command={command}>{children}</EmptyState>;
}

/** Loading and error lines shared by every view; ``null`` when the data is there. */
export function queryStatus(q: { isPending: boolean; error: Error | null }, what: string): ReactNode {
  if (q.isPending) return <p className="text-ink-2">{t("status.loading", { what })}</p>;
  if (q.error) return <Notice>{t("status.error", { what, message: q.error.message })}</Notice>;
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
    <label className="flex min-w-56 flex-1 flex-col gap-1 text-ui">
      <span className="text-ink-2">
        {label}: <span className="text-ink">{text(shown)}</span>
      </span>
      <input
        type="range"
        min={0}
        max={max}
        step={1}
        value={shown}
        onChange={(e) => setDraft(Number(e.target.value))}
        className="accent-accent"
      />
    </label>
  );
}

export function sampleText(samples: SamplePoint[]): (i: number) => string {
  return (i) => {
    const s = samples[i];
    return s ? t("sample.at", { epoch: s.epoch, batch: s.batch }) : "-";
  };
}
