import { useQuery } from "@tanstack/react-query";
import { ArrowDown, ArrowUp, Search } from "lucide-react";
import { useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { Page } from "../components/Layout";
import { Button, CheckBox, Input, LevelIcon, PageTitle, Panel, Select, Status, StatusDot, toneOf } from "../components/ui/primitives";
import { api, type RunRow } from "../lib/api";
import { compareHref, MAX_RUNS } from "../lib/compare";
import {
  distinct,
  filterRuns,
  NO_FILTER,
  mixedMetrics,
  sortRuns,
  splitTitle,
  type RunFilter,
  type SortDir,
  type SortKey,
} from "../lib/runs";
import { cn, fmtDate, fmtDuration, fmtMetric } from "../lib/utils";

interface Column {
  key: SortKey | null;
  label: string;
  align?: "right";
  /** Tailwind classes that hide the column on narrow screens. */
  hide?: string;
}

const COLUMNS: Column[] = [
  { key: "state", label: "Status", hide: "max-sm:hidden" },
  { key: null, label: "Run" },
  { key: "dataset", label: "Dataset", hide: "max-lg:hidden" },
  { key: "env", label: "Env", hide: "max-xl:hidden" },
  { key: "started_at", label: "Started", align: "right", hide: "max-md:hidden" },
  { key: "best_val", label: "Best val", align: "right" },
  { key: "test", label: "Test", align: "right", hide: "max-sm:hidden" },
  { key: "duration_s", label: "Duration", align: "right", hide: "max-lg:hidden" },
  { key: null, label: "Notes", hide: "max-xl:hidden" },
];

export function RunsPage() {
  const { data, error, isPending } = useQuery({ queryKey: ["runs"], queryFn: api.runs });
  const [filter, setFilter] = useState<RunFilter>(NO_FILTER);
  const [sort, setSort] = useState<{ key: SortKey; dir: SortDir }>({ key: "started_at", dir: "desc" });
  const [picked, setPicked] = useState<string[]>([]);
  const navigate = useNavigate();

  const rows = useMemo(
    () => sortRuns(filterRuns(data ?? [], filter), sort.key, sort.dir),
    [data, filter, sort],
  );

  const mixed = useMemo(() => mixedMetrics(rows, sort.key), [rows, sort.key]);

  if (isPending) {
    return (
      <Page>
        <p className="text-ink-2">Loading runs...</p>
      </Page>
    );
  }
  if (error) {
    return (
      <Page>
        <p>Could not load the runs: {error.message}</p>
      </Page>
    );
  }

  // Runs are compared within one dataset (each has its own main metric): the first tick fixes it.
  const pickedDataset = data.find((r) => r.id === picked[0])?.dataset ?? null;
  const toggleRun = (id: string) => setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p, id]));

  const toggleSort = (key: SortKey) =>
    setSort((s) => ({ key, dir: s.key === key && s.dir === "desc" ? "asc" : "desc" }));

  return (
    <Page className="flex flex-col gap-5">
      <div className="flex flex-wrap items-baseline gap-x-4">
        <PageTitle>Runs</PageTitle>
        <p className="tnum text-base text-ink-2">
          {rows.length === data.length ? `${data.length} runs` : `${rows.length} of ${data.length} runs`}
        </p>
      </div>

      <div className="flex flex-wrap gap-2">
        <div className="relative min-w-48 flex-1 sm:max-w-72">
          <Search
            aria-hidden
            size={14}
            strokeWidth={1.5}
            className="pointer-events-none absolute top-1/2 left-3.5 -translate-y-1/2 text-ink-2"
          />
          <Input
            type="search"
            placeholder="Filter runs"
            aria-label="Filter runs"
            className="w-full pl-9"
            value={filter.text}
            onChange={(e) => setFilter({ ...filter, text: e.target.value })}
          />
        </div>
        <Select
          aria-label="Dataset"
          value={filter.dataset}
          onChange={(e) => setFilter({ ...filter, dataset: e.target.value })}
        >
          <option value="">All datasets</option>
          {distinct(data, (r) => r.dataset).map((d) => (
            <option key={d}>{d}</option>
          ))}
        </Select>
        <Select
          aria-label="Status"
          value={filter.state}
          onChange={(e) => setFilter({ ...filter, state: e.target.value })}
        >
          <option value="">All states</option>
          {distinct(data, (r) => r.state).map((s) => (
            <option key={s} value={s}>
              {data.find((r) => r.state === s)?.state_label ?? s}
            </option>
          ))}
        </Select>
        <div className="ml-auto flex flex-wrap items-center gap-2">
          <p className="m-0 text-ui text-ink-2" aria-live="polite">
            {picked.length ? `${picked.length} selected` : "Tick runs of one dataset to compare them"}
          </p>
          {picked.length > 0 && (
            <Button type="button" onClick={() => setPicked([])}>
              Clear
            </Button>
          )}
          <Button type="button" primary disabled={picked.length < 2} onClick={() => navigate(compareHref(picked))} className="disabled:cursor-not-allowed disabled:opacity-50">
            Compare
          </Button>
        </div>
      </div>

      {mixed.length > 0 && (
        <p className="text-ui text-ink-2">
          Sorted by {COLUMNS.find((c) => c.key === sort.key)?.label} within each metric ({mixed.join(", ")}): a QWK, an
          AUC and an F1 are not comparable. Filter by dataset to rank runs of one metric.
        </p>
      )}
      <Panel className="max-h-[calc(100vh-16rem)] min-h-40 overflow-auto">
        <table className="w-full border-separate border-spacing-0 text-ui">
          <thead>
            <tr>
              <th scope="col" className="sticky top-0 z-10 h-10 w-10 border-b border-rule-soft bg-surface-2 pr-0 pl-6 text-left">
                <span className="sr-only">Select to compare</span>
              </th>
              {COLUMNS.map((c) => (
                <th
                  key={c.label}
                  scope="col"
                  className={cn(
                    "sticky top-0 z-10 h-10 border-b border-rule-soft bg-surface-2 px-3 text-left text-ui font-medium whitespace-nowrap text-ink-2 first:pl-6 last:pr-6",
                    c.align === "right" && "text-right",
                    c.hide,
                  )}
                  aria-sort={
                    c.key && sort.key === c.key ? (sort.dir === "asc" ? "ascending" : "descending") : undefined
                  }
                >
                  {c.key ? (
                    <button
                      type="button"
                      onClick={() => toggleSort(c.key!)}
                      className="inline-flex cursor-pointer items-center gap-1 hover:text-ink"
                    >
                      {c.label}
                      {sort.key === c.key &&
                        (sort.dir === "asc" ? (
                          <ArrowUp aria-hidden size={12} strokeWidth={1.5} />
                        ) : (
                          <ArrowDown aria-hidden size={12} strokeWidth={1.5} />
                        ))}
                    </button>
                  ) : (
                    c.label
                  )}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <RunTableRow
                key={r.id}
                run={r}
                picked={picked.includes(r.id)}
                // At most MAX_RUNS, of one dataset
                disabled={!picked.includes(r.id) && (picked.length >= MAX_RUNS || (pickedDataset !== null && r.dataset !== pickedDataset))}
                onPick={() => toggleRun(r.id)}
              />
            ))}
            {!rows.length && (
              <tr>
                <td colSpan={COLUMNS.length + 1} className="px-3 py-6 text-center text-ink-2">
                  No run matches the filter.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </Panel>
    </Page>
  );
}

const HIDE = Object.fromEntries(COLUMNS.map((c) => [c.label, c.hide]));
const CELL = "h-12 border-b border-rule-soft px-3 first:pl-6 last:pr-6 group-last:border-b-0 whitespace-nowrap";

function RunTableRow({ run, picked, disabled, onPick }: { run: RunRow; picked: boolean; disabled: boolean; onPick: () => void }) {
  const { name, details } = splitTitle(run.title);
  return (
    <tr className={cn("group hover:bg-surface-2", picked && "bg-accent-soft hover:bg-accent-soft")}>
      <td className={cn(CELL, "w-10 pr-0 pl-6")}>
        <CheckBox
          checked={picked}
          disabled={disabled}
          onChange={onPick}
          aria-label={`Select ${name} to compare`}
          title={disabled ? "Runs are compared within one dataset, at most 12" : undefined}
        />
      </td>
      <td className={cn(CELL, HIDE["Status"])}>
        <Status tone={toneOf(run.tone)}>{run.state_label}</Status>
      </td>
      <td className={cn(CELL, "max-w-60 min-w-40 truncate")}>
        {/* Narrow screens: the status column is hidden and only its dot stays, before the name. */}
        <StatusDot tone={toneOf(run.tone)} label={run.state_label} className="mr-2 sm:hidden" />
        <Link to={`/runs/${run.id}`} className="font-medium text-ink hover:text-accent hover:underline">
          {name}
        </Link>
        {details && <span className="ml-2 text-ink-2">{details}</span>}
      </td>
      <td className={cn(CELL, HIDE["Dataset"])}>{run.dataset}</td>
      <td className={cn(CELL, HIDE["Env"], "text-ink-2")}>{run.env}</td>
      <td className={cn(CELL, HIDE["Started"], "text-right")}>{fmtDate(run.started_at)}</td>
      <td className={cn(CELL, HIDE["Best val"], "text-right")}>
        <span className="mr-1.5 text-ink-2">{run.metric_name}</span>
        {fmtMetric(run.best_val)}
      </td>
      <td className={cn(CELL, HIDE["Test"], "text-right")}>{fmtMetric(run.test)}</td>
      <td className={cn(CELL, HIDE["Duration"], "text-right")}>{fmtDuration(run.duration_s)}</td>
      <td className={cn(CELL, HIDE["Notes"], "w-full max-w-0 min-w-44 text-ink-2")} title={run.note || undefined}>
        {run.note && (
          <span className="flex items-center gap-2">
            <LevelIcon level={run.note_level === "serious" ? (run.tone === "error" ? "error" : "warn") : "info"} />
            <span className="truncate">{run.note}</span>
          </span>
        )}
      </td>
    </tr>
  );
}
