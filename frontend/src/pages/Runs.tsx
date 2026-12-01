import { useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { Badge, Card, Input, Select, toneOf } from "../components/ui/primitives";
import { api, type RunRow } from "../lib/api";
import { distinct, filterRuns, NO_FILTER, sortRuns, type RunFilter, type SortDir, type SortKey } from "../lib/runs";
import { cn, fmtDate, fmtDuration, fmtMetric } from "../lib/utils";

const COLUMNS: { key: SortKey | null; label: string; align?: "right" }[] = [
  { key: null, label: "Run" },
  { key: "dataset", label: "Dataset" },
  { key: "env", label: "Env" },
  { key: "started_at", label: "Started" },
  { key: "state", label: "Status" },
  { key: "best_val", label: "Best val", align: "right" },
  { key: "test", label: "Test", align: "right" },
  { key: "duration_s", label: "Duration", align: "right" },
  { key: null, label: "Verdict" },
];

export function RunsPage() {
  const { data, error, isPending } = useQuery({ queryKey: ["runs"], queryFn: api.runs });
  const [filter, setFilter] = useState<RunFilter>(NO_FILTER);
  const [sort, setSort] = useState<{ key: SortKey; dir: SortDir }>({ key: "started_at", dir: "desc" });

  const rows = useMemo(
    () => sortRuns(filterRuns(data ?? [], filter), sort.key, sort.dir),
    [data, filter, sort],
  );

  if (isPending) return <p className="text-muted-foreground">Loading runs...</p>;
  if (error) return <p className="text-error">Could not load the runs: {error.message}</p>;

  const toggleSort = (key: SortKey) =>
    setSort((s) => ({ key, dir: s.key === key && s.dir === "desc" ? "asc" : "desc" }));

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold">Runs</h1>
          <p className="text-sm text-muted-foreground">
            {rows.length} of {data.length} runs found under logs/
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <Input
            type="search"
            placeholder="Filter runs"
            aria-label="Filter runs"
            value={filter.text}
            onChange={(e) => setFilter({ ...filter, text: e.target.value })}
          />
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
        </div>
      </div>

      <Card className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-border text-left text-muted-foreground">
              {COLUMNS.map((c) => (
                <th
                  key={c.label}
                  scope="col"
                  className={cn("px-3 py-2 font-medium whitespace-nowrap", c.align === "right" && "text-right")}
                  aria-sort={
                    c.key && sort.key === c.key ? (sort.dir === "asc" ? "ascending" : "descending") : undefined
                  }
                >
                  {c.key ? (
                    <button type="button" onClick={() => toggleSort(c.key!)} className="hover:text-foreground">
                      {c.label}
                      {sort.key === c.key ? (sort.dir === "asc" ? " ↑" : " ↓") : ""}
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
              <RunTableRow key={r.id} run={r} />
            ))}
            {!rows.length && (
              <tr>
                <td colSpan={COLUMNS.length} className="px-3 py-6 text-center text-muted-foreground">
                  No run matches the filter.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </Card>
    </div>
  );
}

function RunTableRow({ run }: { run: RunRow }) {
  return (
    <tr className="border-b border-border last:border-0 hover:bg-muted/60">
      <td className="px-3 py-2">
        <Link to={`/runs/${run.id}`} className="font-medium text-primary hover:underline">
          {run.title}
        </Link>
      </td>
      <td className="px-3 py-2">{run.dataset}</td>
      <td className="px-3 py-2">{run.env}</td>
      <td className="px-3 py-2 whitespace-nowrap">{fmtDate(run.started_at)}</td>
      <td className="px-3 py-2">
        <Badge tone={toneOf(run.tone)}>{run.state_label}</Badge>
      </td>
      <td className="px-3 py-2 text-right tabular-nums">
        <span className="mr-1 text-xs text-muted-foreground">{run.metric_name}</span>
        {fmtMetric(run.best_val)}
      </td>
      <td className="px-3 py-2 text-right tabular-nums">{fmtMetric(run.test)}</td>
      <td className="px-3 py-2 text-right whitespace-nowrap tabular-nums">{fmtDuration(run.duration_s)}</td>
      <td className="px-3 py-2 text-muted-foreground">{run.verdict}</td>
    </tr>
  );
}
