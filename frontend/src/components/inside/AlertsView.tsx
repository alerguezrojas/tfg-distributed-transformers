import { useQuery } from "@tanstack/react-query";
import { useLiveMs } from "../../lib/live";
import { useState } from "react";
import { api } from "../../lib/api";
import { Panel, Segmented, Select, Status, TD, TH } from "../ui/primitives";
import { HowToRead, Notice, queryStatus } from "./common";

const fmtNum = (v: number | null | undefined) => (v == null ? "-" : Number(v.toPrecision(4)).toString());

export function AlertsPanel({ runId }: { runId: string }) {
  const [level, setLevel] = useState<"all" | "critical" | "warning">("all");
  const [code, setCode] = useState("all");
  const live = useLiveMs(runId);
  const q = useQuery({ queryKey: ["alerts", runId], queryFn: () => api.alerts(runId), refetchInterval: live });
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
              <ul className="list-disc pl-5">
                {d.summary.map((s) => (
                  <li key={s}>{s}</li>
                ))}
              </ul>
            ) : (
              <p className="text-ui text-ink-2">The verdict has nothing to add.</p>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
            <p className="tnum">
              {d.alerts.length} alerts: {d.n_critical} critical, {d.n_warning} warnings
            </p>
            <Segmented
              label="Alert level"
              value={level}
              onChange={setLevel}
              options={[
                { value: "all", label: "All" },
                { value: "critical", label: "Critical" },
                { value: "warning", label: "Warning" },
              ]}
            />
            <Select aria-label="Alert code" value={code} onChange={(e) => setCode(e.target.value)}>
              <option value="all">All codes</option>
              {codes.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </Select>
          </div>
          <Panel className="max-h-96 overflow-auto">
            <table className="w-full border-separate border-spacing-0 text-ui">
              <thead>
                <tr>
                  {["Time (UTC)", "Level", "Code", "Group", "Epoch", "Batch", "Value", "Threshold", "Message"].map((h) => (
                    <th key={h} scope="col" className={TH}>
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((a, i) => (
                  <tr key={i} className="group hover:bg-surface-2">
                    <td className={`${TD} whitespace-nowrap`}>{a.time?.replace("T", " ").replace("+00:00", "") ?? "-"}</td>
                    <td className={TD}>
                      <Status tone={a.level === "critical" ? "error" : "warn"}>
                        {a.level === "critical" ? "Critical" : "Warning"}
                      </Status>
                    </td>
                    <td className={`${TD} whitespace-nowrap text-ui`}>{a.code}</td>
                    <td className={`${TD} whitespace-nowrap`}>{a.group || "-"}</td>
                    <td className={TD}>{a.epoch ?? "-"}</td>
                    <td className={TD}>{a.batch ?? "-"}</td>
                    <td className={TD}>{fmtNum(a.value)}</td>
                    <td className={TD}>{fmtNum(a.threshold)}</td>
                    <td className={`${TD} min-w-72`}>{a.message}</td>
                  </tr>
                ))}
                {!rows.length && (
                  <tr>
                    <td colSpan={9} className="px-3 py-6 text-center text-ink-2">
                      No alert matches the filter.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </Panel>
          <p className="text-ui text-ink-2">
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
