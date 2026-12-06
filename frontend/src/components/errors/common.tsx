import { keepPreviousData, useQuery, type UseQueryResult } from "@tanstack/react-query";
import { useEffect, useState, type ReactNode } from "react";
import { useT } from "../../i18n";
import { fmtCount, sampleAlt, topText } from "../../lib/errors";
import { sampleImageUrl, type DataChoice, type SampleRow } from "../../lib/errorsApi";
import { cn } from "../../lib/utils";
import { Notice } from "../inside/common";
import { Segmented, Select } from "../ui/primitives";
import { useErrors } from "./context";

/** One query of the tab: it keeps the previous answer on screen while a new one loads (changing
 * a threshold or an epoch must not blank the page) and refreshes while the run trains. */
export function useErrorQuery<T extends { available: boolean }>(key: unknown[], fn: () => Promise<T>): UseQueryResult<T> {
  const { id, live } = useErrors();
  return useQuery({ queryKey: ["errors", id, ...key], queryFn: fn, refetchInterval: live, placeholderData: keepPreviousData });
}

/** Loading, error and "no data" lines of a view; ``children`` gets the data when there is some. */
export function Result<T extends { available: boolean; reason?: string | null }>({
  q,
  what,
  children,
}: {
  q: UseQueryResult<T>;
  what: string;
  children: (data: T) => ReactNode;
}) {
  const t = useT();
  if (q.isPending) return <p className="text-ink-2">{t("status.loading", { what })}</p>;
  if (q.error) return <Notice>{t("status.error", { what, message: q.error.message })}</Notice>;
  const d = q.data;
  if (!d.available) return <Notice>{d.reason ?? t("err.noDataFor", { what })}</Notice>;
  return (
    <div className={cn("flex flex-col gap-6", q.isPlaceholderData && "opacity-60 transition-opacity")} aria-busy={q.isFetching}>
      {children(d)}
    </div>
  );
}

/** One sentence that says which samples the numbers on screen were computed on. */
export function ScopeNote({ children }: { children: ReactNode }) {
  return <p className="max-w-3xl text-ui text-ink-2">{children}</p>;
}

/** Full validation set or the monitored subset, when the epoch stored both. */
export function DataSwitch({ value }: { value: DataChoice }) {
  const { ov, scope, setData } = useErrors();
  const t = useT();
  if (scope.source !== "val" || ov.n_full == null || ov.n_monitored == null) return null;
  return (
    <Segmented
      label={t("err.data")}
      value={value}
      onChange={setData}
      options={[
        { value: "full", label: t("err.fullSet", { n: fmtCount(ov.n_full) }) },
        { value: "subset", label: t("err.subset", { n: fmtCount(ov.n_monitored) }) },
      ]}
    />
  );
}

/** A range slider that tells its parent once the hand stops (each value is a request). */
export function NumberSlider({
  label,
  min,
  max,
  step,
  value,
  onCommit,
  format = (v) => v.toFixed(2),
  hint,
}: {
  label: string;
  min: number;
  max: number;
  step: number;
  value: number;
  onCommit: (v: number) => void;
  format?: (v: number) => string;
  hint?: string;
}) {
  const [draft, setDraft] = useState<number | null>(null);
  useEffect(() => {
    if (draft === null) return;
    const t = setTimeout(() => {
      onCommit(draft);
      setDraft(null);
    }, 200);
    return () => clearTimeout(t);
  }, [draft, onCommit]);
  const shown = draft ?? value;
  return (
    <label className="flex min-w-56 max-w-sm flex-1 flex-col gap-1 text-ui">
      <span className="text-ink-2">
        {label}: <span className="font-medium text-ink">{format(shown)}</span>
      </span>
      <input type="range" min={min} max={max} step={step} value={shown} onChange={(e) => setDraft(Number(e.target.value))} className="accent-accent" />
      {hint && <span className="text-[13px] text-ink-2">{hint}</span>}
    </label>
  );
}

/** The decision threshold: shared by every view that has one, and kept in the URL. */
export function ThresholdSlider({ value, hint }: { value: number; hint?: string }) {
  const { setThreshold } = useErrors();
  const t = useT();
  return (
    <NumberSlider
      label={t("err.threshold")}
      min={0.05}
      max={0.95}
      step={0.01}
      value={value}
      onCommit={setThreshold}
      hint={hint ?? t("err.thresholdHint")}
    />
  );
}

export function LabelledSelect({
  label,
  value,
  onChange,
  children,
}: {
  label: string;
  value: string | number;
  onChange: (v: string) => void;
  children: ReactNode;
}) {
  return (
    <label className="flex flex-col gap-1 text-ui">
      <span className="text-ink-2">{label}</span>
      <Select value={value} onChange={(e) => onChange(e.target.value)}>
        {children}
      </Select>
    </label>
  );
}

/** Choose any number of classes: pills that toggle. */
export function ClassChips({
  label,
  names,
  value,
  onChange,
  max,
}: {
  label: string;
  names: string[];
  value: string[];
  onChange: (v: string[]) => void;
  max?: number;
}) {
  const toggle = (name: string) => {
    if (value.includes(name)) onChange(value.filter((v) => v !== name));
    else if (max == null || value.length < max) onChange([...value, name]);
  };
  return (
    <div role="group" aria-label={label} className="flex flex-wrap gap-1.5">
      {names.map((name) => {
        const on = value.includes(name);
        return (
          <button
            key={name}
            type="button"
            aria-pressed={on}
            onClick={() => toggle(name)}
            className={cn(
              "min-h-8 max-w-full cursor-pointer rounded-full px-3 text-ui whitespace-nowrap overflow-hidden text-ellipsis",
              on ? "bg-accent-soft font-medium text-accent" : "bg-surface-2 text-ink-2 hover:text-ink",
            )}
          >
            {name}
          </button>
        );
      })}
    </div>
  );
}

// -- Samples -----------------------------------------------------------------------------------

/** One sample: its picture, what it is, what the model said and with what probabilities. The
 * frame says right or wrong in colour and the caption says it in words. */
export function SampleCard({
  row,
  hasThumbs,
  selected,
  onSelect,
}: {
  row: SampleRow;
  hasThumbs: boolean;
  selected?: boolean;
  onSelect?: (pos: number) => void;
}) {
  const { id } = useErrors();
  const t = useT();
  const outcome = t(row.correct ? "err.right" : "err.wrong");
  const body = (
    <>
      {hasThumbs ? (
        <img
          src={sampleImageUrl(id, row.pos, "tissue", null, 192)}
          alt={sampleAlt(row)}
          loading="lazy"
          decoding="async"
          className={cn(
            "block aspect-square w-full rounded-[14px] bg-surface-2 object-cover outline-[3px] -outline-offset-3",
            row.correct ? "outline-good" : "outline-critical",
          )}
        />
      ) : (
        <div className={cn("flex aspect-square w-full items-center justify-center rounded-[14px] bg-surface-2 text-[13px] text-ink-2 outline-[3px] -outline-offset-3", row.correct ? "outline-good" : "outline-critical")}>
          {t("err.noImage")}
        </div>
      )}
      <div className="px-1 pt-2 text-left text-[13px] leading-5">
        <div className="font-medium text-ink [overflow-wrap:anywhere]">
          {t("err.sampleRow", { pos: row.pos, outcome })}
        </div>
        <div className="text-ink-2 [overflow-wrap:anywhere]">{t("err.true", { name: row.true })}</div>
        <div className="text-ink-2 [overflow-wrap:anywhere]">{t("err.pred", { name: row.pred })}</div>
        <div className="text-ink-2 [overflow-wrap:anywhere]">{topText(row.top)}</div>
      </div>
    </>
  );
  const frame = cn("m-0 flex min-w-0 flex-col rounded-[22px] bg-surface p-2", selected && "ring-2 ring-accent");
  return (
    <li className={frame}>
      {onSelect ? (
        <button type="button" onClick={() => onSelect(row.pos)} aria-pressed={selected} className="cursor-pointer text-left">
          {body}
        </button>
      ) : (
        body
      )}
    </li>
  );
}

export function SampleGrid({
  rows,
  hasThumbs,
  selected,
  onSelect,
}: {
  rows: SampleRow[];
  hasThumbs: boolean;
  selected?: number | null;
  onSelect?: (pos: number) => void;
}) {
  const t = useT();
  if (rows.length === 0) return <Notice>{t("err.noSample")}</Notice>;
  return (
    <ul className="m-0 grid list-none grid-cols-[repeat(auto-fill,minmax(min(100%,150px),1fr))] gap-3 p-0">
      {rows.map((r) => (
        <SampleCard key={r.pos} row={r} hasThumbs={hasThumbs} selected={selected === r.pos} onSelect={onSelect} />
      ))}
    </ul>
  );
}
