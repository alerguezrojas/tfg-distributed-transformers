import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { api } from "../../lib/api";
import { Badge, Button, Select } from "../ui/primitives";
import { HowToRead, Notice, queryStatus } from "./common";

const fmtNum = (v: number | null | undefined) => (v == null ? "-" : Number(v.toPrecision(4)).toString());

export function AlertsPanel({ runId }: { runId: string }) {
  const [level, setLevel] = useState<"all" | "critical" | "warning">("all");
  const [code, setCode] = useState("all");
  const q = useQuery({ queryKey: ["alerts", runId], queryFn: () => api.alerts(runId) });
  const status = queryStatus(q, "the alerts");
  if (status || !q.data) return status;
  const d = q.data;
  const codes = [...new Set(d.alerts.map((a) => a.code))].sort();
  const rows = d.alerts.filter((a) => (level === "all" || a.level === level) && (code === "all" || a.code === code));

  return (
    <div className="flex flex-col gap-4">
      {d.alerts.length === 0 ? (
        <Notice>No alerts in this run.</Notice>
      ) : (
        <>
          <div>
            <h3 className="mb-1 text-sm font-semibold">Summary</h3>
            {d.summary.length ? (
              <ul className="list-disc pl-5 text-sm">
                {d.summary.map((s) => (
                  <li key={s}>{s}</li>
                ))}
              </ul>
            ) : (
              <p className="text-sm text-muted-foreground">The verdict has nothing to add.</p>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
            <p className="text-sm tabular-nums">
              {d.alerts.length} alerts: {d.n_critical} critical, {d.n_warning} warnings
            </p>
            <div role="group" aria-label="Alert level" className="flex gap-2">
              {(["all", "critical", "warning"] as const).map((l) => (
                <Button key={l} active={level === l} onClick={() => setLevel(l)}>
                  {l === "all" ? "All" : l[0]?.toUpperCase() + l.slice(1)}
                </Button>
              ))}
            </div>
            <Select aria-label="Alert code" value={code} onChange={(e) => setCode(e.target.value)}>
              <option value="all">All codes</option>
              {codes.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </Select>
          </div>
          <div className="max-h-96 overflow-auto">
            <table className="w-full text-left text-sm">
              <thead className="sticky top-0 bg-card text-muted-foreground">
                <tr>
                  {["Time (UTC)", "Level", "Code", "Group", "Epoch", "Batch", "Value", "Threshold", "Message"].map((h) => (
                    <th key={h} className="border-b border-border px-2 py-1 font-medium whitespace-nowrap">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((a, i) => (
                  <tr key={i} className="border-b border-border last:border-0 align-top">
                    <td className="px-2 py-1 whitespace-nowrap tabular-nums">{a.time?.replace("T", " ").replace("+00:00", "") ?? "-"}</td>
                    <td className="px-2 py-1">
                      <Badge tone={a.level === "critical" ? "error" : "warn"}>{a.level}</Badge>
                    </td>
                    <td className="px-2 py-1 whitespace-nowrap">{a.code}</td>
                    <td className="px-2 py-1 whitespace-nowrap">{a.group || "-"}</td>
                    <td className="px-2 py-1 tabular-nums">{a.epoch ?? "-"}</td>
                    <td className="px-2 py-1 tabular-nums">{a.batch ?? "-"}</td>
                    <td className="px-2 py-1 tabular-nums">{fmtNum(a.value)}</td>
                    <td className="px-2 py-1 tabular-nums">{fmtNum(a.threshold)}</td>
                    <td className="px-2 py-1">{a.message}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-xs text-muted-foreground">
            {rows.length} of {d.alerts.length} shown, oldest first. The most recent {d.kept} alerts are kept.
          </p>
        </>
      )}
      <HowToRead>
        The trainer raises an alert when a health rule fires: a NaN or diverging loss, overfitting, exploding gradients,
        an update ratio out of range, a starved data loader or a hot or full GPU. The summary groups repeats into one
        phrase per kind, as the run&apos;s verdict does. Critical alerts are the ones that usually need action.
      </HowToRead>
    </div>
  );
}
