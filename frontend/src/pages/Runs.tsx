import { useQuery } from "@tanstack/react-query";
import { ArrowDown, ArrowUp } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { Page } from "../components/Layout";
import { Curve } from "../components/runs/Curve";
import { DatasetCards } from "../components/runs/DatasetCards";
import { ImportRuns } from "../components/runs/ImportRuns";
import { RunningNow } from "../components/runs/RunningNow";
import { NotesNotice } from "../components/runs/NotesNotice";
import { TagList } from "../components/runs/TagList";
import { useT } from "../i18n";
import type { MessageKey } from "../i18n/en";
import { Button, CheckBox, Input, PageHead, Select, StateText, toneOf } from "../components/ui/primitives";
import { api, type RunRow } from "../lib/api";
import { compareHref, MAX_RUNS } from "../lib/compare";
import { LIVE_MS } from "../lib/live";
import { fmtLongDay, fmtTime } from "../lib/format";
import { datasetName, modelName } from "../lib/names";
import {
  byDay,
  distinct,
  filterRuns,
  filterFrom,
  filterParams,
  mixedMetrics,
  noteHead,
  runningRuns,
  sortRuns,
  splitTitle,
  type RunFilter,
  type SortDir,
  type SortKey,
} from "../lib/runs";
import { useStickyHeight } from "../lib/stickyHooks";
import { cn, fmtDate, fmtDuration, fmtMetric } from "../lib/utils";

interface Column {
  key: SortKey | null;
  /** Message key of the heading; ``id`` is stable across languages (it picks the hidden columns). */
  id: string;
  label: MessageKey;
  align?: "right";
  /** Tailwind classes that hide the column on narrow screens. */
  hide?: string;
}

const COLUMNS: Column[] = [
  { key: null, id: "run", label: "runs.col.run" },
  { key: "dataset", id: "dataset", label: "runs.col.dataset", hide: "max-lg:hidden" },
  { key: "env", id: "env", label: "runs.col.env", hide: "max-xl:hidden" },
  { key: "started_at", id: "started", label: "runs.col.started", align: "right", hide: "max-md:hidden" },
  { key: null, id: "curve", label: "runs.col.curve", hide: "max-md:hidden" },
  { key: "best_val", id: "best", label: "runs.col.best", align: "right" },
  { key: "test", id: "test", label: "runs.col.test", align: "right", hide: "max-sm:hidden" },
  { key: "duration_s", id: "duration", label: "runs.col.duration", align: "right", hide: "max-xl:hidden" },
  { key: null, id: "notes", label: "runs.col.notes", hide: "max-xl:hidden" },
];

/** The free text. The address follows a moment later (the router updates it in a transition), so what
 * is being typed is kept here, until the field is left or the browser goes back. */
function SearchBox({ value, onChange }: { value: string; onChange: (text: string) => void }) {
  const t = useT();
  const [typed, setTyped] = useState<string | null>(null);
  useEffect(() => {
    const forget = () => setTyped(null);
    window.addEventListener("popstate", forget);
    return () => window.removeEventListener("popstate", forget);
  }, []);
  return (
    <Input
      type="search"
      placeholder={t("runs.filter")}
      aria-label={t("runs.filter")}
      className="w-full"
      value={typed ?? value}
      onChange={(e) => {
        setTyped(e.target.value);
        onChange(e.target.value);
      }}
      onBlur={() => setTyped(null)}
    />
  );
}

export function RunsPage() {
  const t = useT();
  const { data, error, isPending } = useQuery({
    queryKey: ["runs"],
    queryFn: api.runs,
    // Ask again every few seconds while some run trains (the "Running now" block and the table follow it).
    refetchInterval: (q) => (q.state.data && runningRuns(q.state.data).length ? LIVE_MS : false),
  });
  // The filter is in the address: other pages link to it, and it is still there on the way back from a run.
  const [search, setSearch] = useSearchParams();
  const filter = useMemo(() => filterFrom(search), [search]);
  const setFilter = useCallback((f: RunFilter) => setSearch(filterParams(f), { replace: true }), [setSearch]);
  const [sort, setSort] = useState<{ key: SortKey; dir: SortDir }>({ key: "started_at", dir: "desc" });
  const [picked, setPicked] = useState<string[]>([]);
  const navigate = useNavigate();
  const filterBar = useStickyHeight<HTMLDivElement>("filter-bar-h");

  const rows = useMemo(
    () => sortRuns(filterRuns(data ?? [], filter), sort.key, sort.dir),
    [data, filter, sort],
  );

  // By date the list is told day by day, and each row only says the hour.
  const daily = sort.key === "started_at";
  const groups = useMemo(() => (daily ? byDay(rows) : [{ day: "", runs: rows }]), [rows, daily]);
  const mixed = useMemo(() => mixedMetrics(rows, sort.key), [rows, sort.key]);

  if (isPending) {
    return (
      <Page>
        <p className="text-ink-2">{t("runs.loading")}</p>
      </Page>
    );
  }
  if (error) {
    return (
      <Page>
        <p>{t("runs.loadError", { message: error.message })}</p>
      </Page>
    );
  }

  const running = runningRuns(data);
  // The chosen one stays in the list even if no run has it any more, so that it can be undone.
  const tags = [...new Set([...data.flatMap((r) => r.tags ?? []), ...(filter.tag ? [filter.tag] : [])])].sort();
  // Runs are compared within one dataset (each has its own main metric): the first tick fixes it.
  const pickedDataset = data.find((r) => r.id === picked[0])?.dataset ?? null;
  const toggleRun = (id: string) => setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p, id]));

  const toggleSort = (key: SortKey) =>
    setSort((s) => ({ key, dir: s.key === key && s.dir === "desc" ? "asc" : "desc" }));

  return (
    <Page className="flex flex-col gap-4">
      <PageHead
        title={t("runs.title")}
        note={rows.length === data.length ? t("runs.count", { n: data.length }) : t("runs.countOf", { n: rows.length, total: data.length })}
      >
        <ImportRuns />
      </PageHead>

      <NotesNotice />
      {running.length > 0 && <RunningNow runs={running} />}
      <DatasetCards runs={data} live={running.length > 0} chosen={filter.dataset} onChoose={(dataset) => setFilter({ ...filter, dataset })} />

      {/* Sticky under the bars, with the head of the table under it (--filter-bar-h in index.css). */}
      <div
        ref={filterBar}
        className="z-20 flex flex-wrap gap-2 bg-page py-2 sm:sticky sm:top-[var(--sticky-top)]"
      >
        <div className="relative min-w-48 flex-1 sm:max-w-72">
          <SearchBox value={filter.text} onChange={(text) => setFilter({ ...filter, text })} />
        </div>
        <Select
          aria-label={t("runs.dataset")}
          value={filter.dataset}
          onChange={(e) => setFilter({ ...filter, dataset: e.target.value })}
        >
          <option value="">{t("runs.allDatasets")}</option>
          {distinct(data, (r) => r.dataset).map((d) => (
            <option key={d} value={d}>
              {datasetName(d)}
            </option>
          ))}
        </Select>
        <Select
          aria-label={t("runs.status")}
          value={filter.state}
          onChange={(e) => setFilter({ ...filter, state: e.target.value })}
        >
          <option value="">{t("runs.allStates")}</option>
          {distinct(data, (r) => r.state).map((s) => (
            <option key={s} value={s}>
              {data.find((r) => r.state === s)?.state_label ?? s}
            </option>
          ))}
        </Select>
        {tags.length > 0 && (
          <Select aria-label={t("runs.tag")} value={filter.tag} onChange={(e) => setFilter({ ...filter, tag: e.target.value })}>
            <option value="">{t("runs.allTags")}</option>
            {tags.map((tag) => (
              <option key={tag} value={tag}>
                {tag}
              </option>
            ))}
          </Select>
        )}
        <div className="ml-auto flex flex-wrap items-center gap-2">
          <p className="m-0 text-ui text-ink-2" aria-live="polite">
            {picked.length ? t("runs.selected", { n: picked.length }) : t("runs.tick")}
          </p>
          {picked.length > 0 && (
            <Button type="button" onClick={() => setPicked([])}>
              {t("runs.clear")}
            </Button>
          )}
          <Button type="button" primary disabled={picked.length < 2} onClick={() => navigate(compareHref(picked))} className="disabled:cursor-not-allowed disabled:opacity-50">
            {t("runs.compare")}
          </Button>
        </div>
      </div>

      {mixed.length > 0 && (
        <p className="text-ui text-ink-2">
          {t("runs.mixed", {
            column: t(COLUMNS.find((c) => c.key === sort.key)?.label ?? "runs.col.started"),
            metrics: mixed.join(", "),
          })}
        </p>
      )}
      {/* In the flow of the page: one scroll, with the head of the table sticky. */}
      <div className="min-h-40">
        <table className="w-full border-separate border-spacing-0 text-ui">
          <thead>
            <tr>
              <th scope="col" className="sticky top-[var(--table-top)] z-10 h-9 w-10 border-b border-rule-strong bg-page pr-0 pl-0 text-left">
                <span className="sr-only">{t("runs.selectToCompare")}</span>
              </th>
              {COLUMNS.map((c) => (
                <th
                  key={c.id}
                  scope="col"
                  className={cn(
                    "narrow sticky top-[var(--table-top)] z-10 h-9 border-b border-rule-strong bg-page px-2 text-left text-xs sm:px-3 font-medium whitespace-nowrap text-ink-2 last:pr-4",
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
                      {t(c.label)}
                      {sort.key === c.key &&
                        (sort.dir === "asc" ? (
                          <ArrowUp aria-hidden size={12} strokeWidth={1.5} />
                        ) : (
                          <ArrowDown aria-hidden size={12} strokeWidth={1.5} />
                        ))}
                    </button>
                  ) : (
                    t(c.label)
                  )}
                </th>
              ))}
            </tr>
          </thead>
          {groups.map((g) => (
            <tbody key={g.day}>
              {daily && (
                <tr>
                  <th scope="rowgroup" colSpan={COLUMNS.length + 1} className="border-b border-rule pt-7 pb-2 text-left font-normal in-[tbody:first-of-type]:pt-5">
                    <span className="display text-lg">{fmtLongDay(g.day)}</span>
                    <span className="tnum ml-3 text-ui text-ink-2">{g.runs.length === 1 ? t("runs.best.one") : t("runs.count", { n: g.runs.length })}</span>
                  </th>
                </tr>
              )}
              {g.runs.map((r) => (
                <RunTableRow
                  key={r.id}
                  run={r}
                  daily={daily}
                  picked={picked.includes(r.id)}
                  // At most MAX_RUNS, of one dataset
                  disabled={!picked.includes(r.id) && (picked.length >= MAX_RUNS || (pickedDataset !== null && r.dataset !== pickedDataset))}
                  onPick={() => toggleRun(r.id)}
                />
              ))}
            </tbody>
          ))}
          {!rows.length && (
            <tbody>
              <tr>
                <td colSpan={COLUMNS.length + 1} className="px-3 py-6 text-center text-ink-2">
                  {t("runs.noMatch")}
                </td>
              </tr>
            </tbody>
          )}
        </table>
      </div>
    </Page>
  );
}

const HIDE = Object.fromEntries(COLUMNS.map((c) => [c.id, c.hide]));
const CELL = "h-11 border-b border-rule-soft px-2 last:pr-4 sm:px-3 whitespace-nowrap";

function RunTableRow({ run, daily, picked, disabled, onPick }: { run: RunRow; daily: boolean; picked: boolean; disabled: boolean; onPick: () => void }) {
  const t = useT();
  const { name: shortName, details } = splitTitle(run.title);
  // The readable model ('ViT-B/16'); the raw id stays in the tooltip. A run without a recorded model keeps its title.
  const name = run.model ? modelName(run.model) : shortName;
  return (
    <tr className={cn("group hover:bg-surface-2", picked && "bg-accent-soft hover:bg-accent-soft")}>
      <td className={cn(CELL, "w-10 px-0 sm:px-0")}>
        <CheckBox
          checked={picked}
          disabled={disabled}
          onChange={onPick}
          aria-label={t("runs.select", { name })}
          title={disabled ? t("runs.pickLimit", { n: MAX_RUNS }) : undefined}
        />
      </td>
      <td className={cn(CELL, "max-w-80 max-sm:whitespace-normal sm:min-w-40 sm:truncate lg:max-[1439px]:max-w-52")}>
        <Link to={`/runs/${run.id}`} className="font-medium text-ink hover:text-ink hover:underline" title={run.model || undefined}>
          {name}
        </Link>
        {details && <span className="ml-2 text-ink-2">{details}</span>}
        {/* A finished run says nothing; the rest say how they ended or where they are. */}
        {run.state !== "completed" && (
          <StateText tone={toneOf(run.tone)} className="ml-2">
            {run.state_label}
          </StateText>
        )}
      </td>
      <td className={cn(CELL, HIDE["dataset"])} title={run.dataset}>
        {datasetName(run.dataset)}
      </td>
      <td className={cn(CELL, HIDE["env"], "text-ink-2")}>{run.env}</td>
      <td className={cn(CELL, HIDE["started"], "text-right text-ink-2")}>{daily ? fmtTime(run.started_at) : fmtDate(run.started_at)}</td>
      <td className={cn(CELL, HIDE["curve"], "w-px")}>
        <Curve values={run.curve ?? []} />
      </td>
      <td className={cn(CELL, HIDE["best"], "text-right")}>
        <span className="mr-1.5 text-ink-2">{run.metric_name}</span>
        <span className="font-medium">{fmtMetric(run.best_val)}</span>
      </td>
      <td className={cn(CELL, HIDE["test"], "text-right")}>{fmtMetric(run.test)}</td>
      <td className={cn(CELL, HIDE["duration"], "text-right")}>{fmtDuration(run.duration_s)}</td>
      <td className={cn(CELL, HIDE["notes"], "w-full max-w-0 min-w-36 text-ink-2 min-[1440px]:min-w-44")} title={[run.user_note, run.note].filter(Boolean).join("\n") || undefined}>
        {/* What the user wrote goes first: the web's own note is on the page of the run. */}
        {run.user_note || run.tags?.length ? (
          <span className="block truncate text-ink">
            <TagList tags={run.tags ?? []} className="mr-2 flex-nowrap" />
            {run.user_note}
          </span>
        ) : run.note && (
          <span className={cn("block truncate", run.note_level === "serious" && "text-ink")}>
            <span className="sr-only">{t(run.note_level === "serious" ? "level.warning" : "level.note")}: </span>
            {noteHead(run.note)}
          </span>
        )}
      </td>
    </tr>
  );
}
