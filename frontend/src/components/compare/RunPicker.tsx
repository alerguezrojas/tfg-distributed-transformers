import { ChevronDown, Search, X } from "lucide-react";
import { useMemo, useState } from "react";
import type { RunRow } from "../../lib/api";
import { MAX_RUNS, matchesQuery, runChoiceLabel } from "../../lib/compare";
import { useT } from "../../i18n";
import { cn, fmtDate, fmtMetric } from "../../lib/utils";
import { Button, CheckBox, Input, Panel, StatusDot, toneOf } from "../ui/primitives";

interface Props {
  /** The runs of the dataset, newest first. */
  pool: RunRow[];
  selected: string[];
  onChange: (ids: string[]) => void;
}

/** The runs being compared as removable chips, and a searchable list to change them. The list
 * stays open until two runs are chosen; the order of the selection is the order of the series. */
export function RunPicker({ pool, selected, onChange }: Props) {
  const t = useT();
  const [open, setOpen] = useState(selected.length < 2);
  const [query, setQuery] = useState("");
  const byId = useMemo(() => new Map(pool.map((r) => [r.id, r])), [pool]);
  const shown = useMemo(() => pool.filter((r) => matchesQuery(r, query)), [pool, query]);
  const full = selected.length >= MAX_RUNS;

  const toggle = (id: string) => onChange(selected.includes(id) ? selected.filter((x) => x !== id) : [...selected, id]);

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="m-0 mr-2 text-base font-semibold">
          {t("cmp.picker.runs")} <span className="font-normal text-ink-2">{t("cmp.picker.count", { n: selected.length, max: MAX_RUNS })}</span>
        </h2>
        <ul className="m-0 flex list-none flex-wrap gap-2 p-0" aria-label={t("cmp.picker.selected")}>
          {selected.map((id) => {
            const run = byId.get(id);
            const name = run ? runChoiceLabel(run) : id;
            return (
              <li key={id} className="m-0 flex max-w-full items-center gap-1 rounded-control border border-rule py-0.5 pr-0.5 pl-2.5 text-ui">
                <span className="truncate">{name}</span>
                <button
                  type="button"
                  aria-label={t("cmp.picker.remove", { name })}
                  onClick={() => toggle(id)}
                  className="grid size-6 shrink-0 cursor-pointer place-items-center rounded-[2px] text-ink-2 hover:bg-surface-2 hover:text-ink"
                >
                  <X aria-hidden size={13} strokeWidth={1.8} />
                </button>
              </li>
            );
          })}
        </ul>
        <Button
          type="button"
          className="ml-auto"
          aria-expanded={open}
          aria-controls="run-picker"
          onClick={() => setOpen((o) => !o)}
        >
          {open ? t("cmp.picker.hide") : t("cmp.picker.change")}
          <ChevronDown aria-hidden size={14} strokeWidth={1.6} className={cn(open && "rotate-180")} />
        </Button>
      </div>

      {open && (
        <Panel id="run-picker" className="flex flex-col gap-3 p-4 sm:p-5">
          <div className="flex flex-wrap items-center gap-3">
            <div className="relative min-w-52 flex-1 sm:max-w-80">
              <Search
                aria-hidden
                size={14}
                strokeWidth={1.5}
                className="pointer-events-none absolute top-1/2 left-3.5 -translate-y-1/2 text-ink-2"
              />
              <Input
                type="search"
                placeholder={t("cmp.picker.placeholder")}
                aria-label={t("cmp.picker.search")}
                className="w-full pl-9"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
            </div>
            <p className="m-0 text-ui text-ink-2">
              {full ? t("cmp.picker.full", { max: MAX_RUNS }) : t("cmp.picker.hint", { max: MAX_RUNS })}
            </p>
            {selected.length > 0 && (
              <Button type="button" className="ml-auto" onClick={() => onChange([])}>
                {t("cmp.picker.clear")}
              </Button>
            )}
          </div>
          <ul className="m-0 max-h-80 list-none overflow-auto p-0" aria-label={t("cmp.picker.list")}>
            {shown.map((r) => {
              const on = selected.includes(r.id);
              return (
                <li key={r.id} className="m-0 border-b border-rule-soft last:border-b-0">
                  <label
                    className={cn(
                      "flex min-h-11 cursor-pointer items-center gap-3 px-2 py-1.5 hover:bg-surface-2",
                      !on && full && "cursor-not-allowed opacity-50",
                    )}
                  >
                    <CheckBox checked={on} disabled={!on && full} onChange={() => toggle(r.id)} />
                    <StatusDot tone={toneOf(r.tone)} label={r.state_label} />
                    <span className="min-w-0 flex-1 truncate text-ui">{runChoiceLabel(r)}</span>
                    <span className="hidden shrink-0 text-ui text-ink-2 sm:inline">{r.env}</span>
                    <span className="hidden shrink-0 text-ui text-ink-2 md:inline">{fmtDate(r.started_at)}</span>
                    <span className="tnum w-20 shrink-0 text-right text-ui">
                      <span className="mr-1.5 text-ink-2">{r.metric_name}</span>
                      {fmtMetric(r.best_val)}
                    </span>
                  </label>
                </li>
              );
            })}
            {!shown.length && <li className="m-0 px-2 py-6 text-center text-ink-2">{t("cmp.picker.noMatch")}</li>}
          </ul>
        </Panel>
      )}
    </div>
  );
}
