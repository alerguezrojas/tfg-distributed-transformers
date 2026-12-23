import { X } from "lucide-react";
import { useMemo, useState } from "react";
import type { RunRow } from "../../lib/api";
import { MAX_RUNS, matchesQuery, runChoiceLabel } from "../../lib/compare";
import { useT } from "../../i18n";
import { splitTitle } from "../../lib/runs";
import { datasetName, modelName } from "../../lib/names";
import { cn, fmtDate, fmtMetric } from "../../lib/utils";
import { Curve } from "../runs/Curve";
import { Button, CheckBox, Input, Panel } from "../ui/primitives";

interface Props {
  /** The runs of the dataset, newest first. */
  pool: RunRow[];
  selected: string[];
  onChange: (ids: string[]) => void;
  /** The colour of each run in the charts, once they are drawn. */
  colorOf?: Map<string, string>;
}

/** The runs being compared as cards that can be removed, and a searchable list to change them. The list
 * stays open until two runs are chosen; the order of the selection is the order of the series. */
export function RunPicker({ pool, selected, onChange, colorOf }: Props) {
  const t = useT();
  const [open, setOpen] = useState(selected.length < 2);
  const [query, setQuery] = useState("");
  const byId = useMemo(() => new Map(pool.map((r) => [r.id, r])), [pool]);
  const shown = useMemo(() => pool.filter((r) => matchesQuery(r, query)), [pool, query]);
  const full = selected.length >= MAX_RUNS;

  const toggle = (id: string) => onChange(selected.includes(id) ? selected.filter((x) => x !== id) : [...selected, id]);

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-baseline gap-2">
        <h2 className="m-0 text-base font-semibold">
          {t("cmp.picker.runs")} <span className="font-normal text-ink-2">{t("cmp.picker.count", { n: selected.length, max: MAX_RUNS })}</span>
        </h2>
        <Button type="button" className="ml-auto" aria-expanded={open} aria-controls="run-picker" onClick={() => setOpen((o) => !o)}>
          {open ? t("cmp.picker.hide") : t("cmp.picker.change")}
        </Button>
      </div>
      {selected.length > 0 && (
        <ul className="m-0 grid list-none grid-cols-[repeat(auto-fill,minmax(13.5rem,1fr))] gap-3 p-0 max-sm:grid-cols-2" aria-label={t("cmp.picker.selected")}>
          {selected.map((id) => (
            <ChosenRun key={id} id={id} run={byId.get(id)} color={colorOf?.get(id)} onRemove={() => toggle(id)} />
          ))}
        </ul>
      )}

      {open && (
        <Panel id="run-picker" className="flex flex-col gap-3 p-4 sm:p-5">
          <div className="flex flex-wrap items-center gap-3">
            <div className="relative min-w-52 flex-1 sm:max-w-80">
              <Input
                type="search"
                placeholder={t("cmp.picker.placeholder")}
                aria-label={t("cmp.picker.search")}
                className="w-full"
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
                    <span className="min-w-0 flex-1 truncate text-ui">{runChoiceLabel(r)}{r.state !== "completed" && <span className="ml-2 text-ink-2">{r.state_label}</span>}</span>
                    <span className="hidden shrink-0 text-ui text-ink-2 sm:inline">{r.env}</span>
                    <span className="hidden shrink-0 text-ui text-ink-2 md:inline">{fmtDate(r.started_at)}</span>
                    <span className="shrink-0 max-sm:hidden">
                      <Curve values={r.curve ?? []} />
                    </span>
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

/** One of the runs compared: what it is, how it learned (in its colour of the charts) and its best value. */
function ChosenRun({ id, run, color, onRemove }: { id: string; run?: RunRow; color?: string; onRemove: () => void }) {
  const t = useT();
  const details = run ? splitTitle(run.title).details : "";
  return (
    <li className="panel relative m-0 flex min-w-0 flex-col px-3.5 pt-2.5 pb-3">
      <span className="pr-6 text-ui font-medium [overflow-wrap:anywhere]" title={run?.model || undefined}>
        {run ? (run.model ? modelName(run.model) : datasetName(run.dataset)) : id}
      </span>
      {run && (
        <>
          <span className="truncate text-xs text-ink-2" title={details || undefined}>
            {details ? `${details}, ` : ""}
            {fmtDate(run.started_at)}
          </span>
          <span className="mt-auto flex items-end gap-3 pt-2.5">
            <span className="min-w-0 flex-1">
              <Curve values={run.curve ?? []} color={color} fill />
            </span>
            <span className="tnum text-lg leading-6 font-medium">{fmtMetric(run.best_val)}</span>
          </span>
        </>
      )}
      <button
        type="button"
        aria-label={t("cmp.picker.remove", { name: run ? runChoiceLabel(run) : id })}
        onClick={onRemove}
        className="absolute top-1.5 right-1.5 grid size-6 cursor-pointer place-items-center rounded-control text-ink-2 hover:bg-surface-2 hover:text-ink"
      >
        <X aria-hidden size={13} strokeWidth={1.8} />
      </button>
    </li>
  );
}
